# Anima 段別分割学習・生成の再設計

作成 2026年11月7日。

**対象構成**
- topology: 6F16C6F+CNN256。fine 6 blocks → coarse 16 blocks（2×2縮小）→ fine 6 blocks で、coarse区間に fine 解像度の compact CNN を持つ。
- codec: native codec
- 精度: FP32 owner / BF16 compute
- checkpoint: 全28 block の gradient checkpointing

本書は設計であり、未実装・未測定である。数値のうち「計算」と書いたものは token 数からの理論値で、実測ではない。

## 1. 条件

1. **時間（絶対条件）:** 分割学習の更新時間は、分割か全画面かだけを切り替えた同条件（重み・batch・CFG行数・checkpoint・activation dispatch/offload設定を同一）の非分割学習より短いこと。
2. **VRAM:** 同じ切り替え条件で、非分割より良いこと。分割の主目的は、全画面では載らない4K級の canvas を学習できることにある。そのため、canvas が大きくなるにつれてピークの増え方が非分割より小さいことを重視する。小さい canvas での1 GiB前後の差は、activation dispatch がVRAMを使い切る運用では判断材料にしない。
3. **品質:** 分割学習が非分割生成の構図を損なわない（見切れを生まない）こと。分割生成で構図が tile 間で分断しないこと。

## 2. 現行方式の問題

### 2.1 資源

[同条件GPU A/B](../audits/ANIMA_PARTITION_SPEC_AUDIT_20261104.md#後続検証-分割だけを切り替えたgpu-ab)（halo 0、2分割）の結果は次のとおり。

| 条件 | 更新時間 | ピークVRAM |
|---|---|---|
| CFGペア0 | 約10%短縮 | +0.57〜1.29 GiB |
| CFGペア1 | ほぼ同等（1%未満の差） | −0.41〜2.07 GiB |

時間短縮の源泉は self-attention の二次項だけである。Linear・MLP・cross-attention は token 数に比例して残る。CFGペア時は、全画面 RMS を確定するための no-grad survey forward が加わり、短縮がなくなる。

### 2.2 品質

2026-11-04 の halo 修正（`9ee145c53`）以降、4096 tokens を超える画像は半分程度の tile として学習された。各 tile は、モデルから見て画像全体と区別できない。

- RoPE は相対位置だけを表す。
- global adapter と位置分岐の寄与は、ゼロ初期化と本体と同じ学習率のため、patch embedding の約0.05%にとどまる。

その結果、高解像度データが実質的に見切れた切り抜き画像として学習された。本番 run では step 約251594以降、分割しない学習中サンプルで体の一部が切れた構図が頻発し、オーナーの判断で学習を停止した。

分割生成では、構図が決まる高ノイズの序盤に各 tile が独立して構図を決め、上下に別の人物を描く失敗が記録されている（[仕様監査](../audits/ANIMA_PARTITION_SPEC_AUDIT_20261104.md#後続確認-分割生成での構図の分断)）。global adapter は noisy latent の線形要約を入力層に一度加えるだけで、深い層の構図情報を tile 間で共有できない。

## 3. 設計

### 3.1 段別分割: fine段だけを分割し、coarse段は全画面で計算する

- **fine入口（blocks 0–5）と fine出口（blocks 22–27）:** tile ごとに計算する。
- **coarse区間（blocks 6–21）:** compact CNN を含め、全画面で1回計算する。
- **段の境目:** 各 tile の core の fine 特徴を全画面に組み立てて縮小する。coarse の出力は拡大して各 tile に配る。

coarse の16 blocks が全画面を見るので、構図と遠方の関係は近似なしに全 tile で共有される。coarse の tokens は全画面の1/4で、4K（4096×4096、65,536 tokens）の4分割では tile 1枚と同じ16,384 tokens になる。

skip の扱いは次のとおり。

- fine入口→fine出口の skip: tile 内で閉じる。
- coarse区間内の skip: 全画面で閉じる。
- 段をまたぐ skip の有無: 保存 topology で確認し、G1 に含める。CPU 試験用の CNN28 構成では、上の2種類だけである。

### 3.2 段の境目で勾配を受け渡す backward（tile ごとに graph を閉じる）

全 tile を1つの graph にすると、保持テンソルが全画面と同じ規模になり、4Kで載らないという全画面と同じ問題に戻る。そこで、fine段は tile ごとに graph を閉じたまま、段の境目でだけ勾配を受け渡す。

1. **fine入口 forward:** 各 tile の fine 入口を計算し、core の出力から全画面の fine 特徴 `X` を組み立てる。
2. **coarse forward:** `X` から coarse 区間を全画面で計算し、出力 `C` の graph を保持する。
3. **fine出口（tile ごと）:** `C` の該当部分と skip 値を葉テンソルとして fine出口を forward し、core の損失で backward して graph を閉じる。`C` と skip への勾配だけを蓄積する。
4. **coarse backward:** 蓄積した勾配で coarse を1回 backward し、`X` への勾配を得る。
5. **fine入口 backward（tile ごと）:** `X` と skip の勾配の該当部分で、fine入口を backward する。

連鎖律により、勾配は全 tile を1つの graph にした場合と完全に一致する（G1で検証）。演算の追加はない。

fine入口の graph は、手順5まで保持する必要がある。保持の仕方は次の2つから選ぶ。

| 方式 | 保持テンソル（計算、1行あたり） | 演算 |
|---|---|---|
| A. 保持 | 1280×2048: 0.51 GiB、4096×4096: 2.88 GiB | 追加なし |
| B. 再計算（手順5で fine入口を再forward） | 1280×2048: 0.31 GiB、4096×4096: 1.62 GiB | 約+9.4%（Linear項、計算） |

参考に、全画面は 0.62 / 4.00 GiB、現行の全block分割は 0.31 / 1.00 GiB である。いずれも checkpoint 境界テンソルだけの計算で、block 内の一時メモリは含まない。

**既定は A とする。** 方式Bの演算増は、attention 削減による時間短縮（現行で約10%）をほぼ打ち消し、時間の絶対条件を満たせない見込みである。

方式A でVRAMが不足する場合は、既存の checkpoint offload（`cpu_offload` / `async_cpu_offload`）と activation dispatch で、canvas に比例する境界テンソルをホストへ逃がす。方式B は、それでも載らない場合の最終手段とする。

block 内の一時メモリ（MLP中間・attention）は、fine block では tile、coarse block では全画面の1/4に比例する。4分割の4Kでは、両者が同じ大きさになる。

### 3.3 CFG ペアの全画面 RMS

手順3で tile ごとに graph を閉じるので、ある tile の損失を出す時点では、他の tile の予測がまだない。全画面 RMS の取り方は、次から選ぶ（オーナー判断）。

| 方式 | 内容 | 費用 |
|---|---|---|
| a | fine出口だけの no-grad survey。coarse の出力は共有済みなので、survey は fine出口の6 blocks、選択された pair 行だけで済む | 現行の全block survey より小さい |
| b | 全 tile の fine出口 graph を保持してから損失を計算する | 保持テンソルが fine出口ぶん（6N）増える |
| c | 前の更新の RMS を使う | 追加費用なし。学習の意味が変わる |

### 3.4 固定の位置embedding

全画面座標を基準にした固定の2次元 sin/cos 位置 embedding（学習パラメータなし）を patch embedding に加算する。

- **適用範囲:** 全画面と tile の両方、学習と生成の両方に、同じ規則で与える。全画面は座標の全範囲、tile はその一部を受け取る。
- **大きさ:** 固定係数 `s` を掛ける。BF16 の丸めで消えず、既存の挙動を乱しすぎない値を、実重みでの出力変化の測定から決める（G0）。
- **既存の位置分岐:** 学習する位置分岐（`absolute_fourier_v1`）は、新方式では使わない。

固定値を加えるので、導入時に既存の予測は変わる。ゼロ初期化による関数保存は意図的に放棄する。

### 3.5 halo

fine段の halo の既定は0とする。継ぎ目の文脈は、全画面 coarse の結果と、生成時に毎 step 全画面 latent から切り出す仕組みが与える。

halo は Linear の演算量を直接増やし、attention の削減を打ち消す（計算、1280×2048、2分割）。

| halo | Linear | attention |
|---:|---:|---:|
| 0 | +0.0% | −46.2% |
| 4 | +4.7% | −40.2% |
| 8 | +9.4% | −33.9% |
| 16 | +18.8% | −20.2% |

1824×1248 では、halo 16 で attention 削減はほぼ0、Linear は+31%になる（計算）。halo は、G2 の時間条件を満たす範囲でのみ使う。

### 3.6 global adapter

段別分割では coarse 段が全画面を直接見るので、global adapter の要約経路は役割を失う。

- **新方式の扱い:** adapter を適用しない。
- **既存 checkpoint:** 宣言された adapter weight の読み込みと保存は互換のため維持する。

新方式は checkpoint metadata の新しい分割宣言（例: `stagewise_v1`）で識別する。宣言のない旧 checkpoint の生成は現行どおりとする。

### 3.7 生成

生成でも同じ段別分割を使う。no-grad なので graph の保持は不要で、fine block の一時メモリは tile 規模、coarse は全画面の1/4規模になる。coarse 段が全画面で構図を決めるので、2.2 の上下分断は構造的に起きない。全画面生成には 3.4 の位置 embedding だけが加わる。

## 4. 計算量と資源の理論見積もり

全画面に対する比（計算、halo 0）。

| 項目 | 現行方式（全block分割） | 段別分割（3.2 A） |
|---|---|---|
| Linear・MLP | ±0% | ±0% |
| self-attention（1280×2048、2分割） | −50.0% | −46.2% |
| 境界テンソル（4096×4096、4分割、1行） | 1.00 GiB | 2.88 GiB（全画面 4.00 GiB） |
| block 内一時メモリ | tile 規模 | fine: tile、coarse: 全画面の1/4 |
| CFG survey | 全 block | fine出口のみ（3.3 a） |
| tile 間の構図共有 | なし | coarse 段で完全 |

現行方式は attention −50%（計算）で、実測の更新時間は約10%短縮だった。段別分割の時間改善は、現行のペア0の場合に近いと見込む。ペア1の場合は、survey が小さくなる分、現行より改善すると見込む。いずれも実測ではない。

VRAM は全画面より小さく、4K で現行方式より大きい（計算）。この差は、構図を共有するために coarse 段を全画面で計算する費用である。

## 5. 合格条件

| ゲート | 内容 |
|---|---|
| G0 位置 embedding の大きさ | 実重みで係数 `s` を数段階変え、全画面の予測の変化量と、BF16加算後に残る割合を測る。採用する `s` をオーナーが決める。 |
| G1 CPU等価性 | 段別分割の coarse 出力が全画面 coarse 出力と一致すること。halo 0 の fine 段の core 出力が、tile 単独の参照計算と一致すること。3.2 の受け渡し backward の勾配が、全 tile を1つの graph にした参照と一致すること。保存 topology の skip が段をまたがないこと。 |
| G2 資源 | 分割か全画面かだけを切り替え、その他の設定を同一にする。[既存A/B](../audits/ANIMA_PARTITION_SPEC_AUDIT_20261104.md#比較条件)と同じ手順で、1728×1248、1280×2048、全画面が載る最大級の canvas で測る。CFGペア0/1。更新時間が非分割より短いこと（絶対条件）。ピーク allocated が非分割より小さいこと。canvas を大きくしたときのピークの増え方が非分割より小さいこと。全画面が載らない canvas（4K級）で、分割が載ること。 |
| G3 品質 | 本番とは別の短い run で、同じ prompt・seed の非分割生成を比べ、見切れが増えないこと。分割生成で構図が分断しないこと。判定はオーナーが行う。 |

本番の学習は G0–G3 の後に開始する。

## 6. 実装順

各段階を独立にコミットする。新しい学習パラメータは、`param_defaults.py` → OpenAPI → Pydantic → frontend の順で追加する。

1. **段別の forward 実行器:** `run_rewired_anima` の hybrid 経路に、fine 段だけ tile ごと、coarse 段は全画面で回す実行器を追加する（G1）。
2. **勾配受け渡しの backward:** `_backward_regions` に 3.2 の手順を実装する。方式A を既定とし、方式B は明示的な選択肢とする（G1）。
3. **CFG RMS:** 3.3 でオーナーが選んだ方式を実装する（G1）。
4. **固定位置 embedding:** パラメータを持たない。全画面・tile・生成に同一規則で入れる（G0）。
5. **宣言と生成側:** checkpoint 宣言 `stagewise_v1` と、生成側の実行器を追加する（G1）。
6. **測定:** G2 の資源測定と、G3 の品質確認を行う。

## 7. 起点の重み

step 約251594以降の更新には、見切れの傾向が含まれる。起点の候補は次のとおり。

- **step 218514 の backup 重み:** `<PRIVATE_PATH>` にある。halo 修正前の重みで、見切れの傾向を含まない。optimizer state は保存されていないので、新しい run として optimizer を初期化し、warmup を行う必要がある。
- **現在の重み:** 新方式の学習で回復するかを、G3 と同じ方法で確かめる必要がある。

固定位置 embedding の導入は、どちらの場合も既存の予測を変える。パラメータの追加はないので、現在の重みから続ける場合は named optimizer state を全件そのまま復元できる。

## 8. オーナーの判断が必要な事項

1. G0 の結果を見て、固定位置 embedding の係数 `s` を決める。
2. CFG ペアの全画面 RMS の取り方（3.3 の a / b / c）。
3. 起点を step 218514 の backup にするか、現在の重みにするか。
4. G2 で時間の絶対条件を満たさなかった場合に、この構成で分割学習を使わないこと。

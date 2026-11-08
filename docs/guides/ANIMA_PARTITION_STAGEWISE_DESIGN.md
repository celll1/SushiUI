# Anima 段別分割学習・生成の再設計

作成 2026年11月7日。

**対象構成**
- topology: 6F16C6F+CNN256。fine 6 blocks → coarse 16 blocks（2×2縮小）→ fine 6 blocks で、coarse区間に fine 解像度の compact CNN を持つ。
- codec: native codec
- 精度: FP32 owner / BF16 compute
- checkpoint: 全28 block の gradient checkpointing

本書は設計を記す。実装と測定結果は [G1監査](../audits/ANIMA_STAGEWISE_G1_20261107.md)・[G2監査](../audits/ANIMA_STAGEWISE_G2_20261108.md)を参照する。数値のうち「計算」と書いたものは token 数からの理論値で、実測ではない。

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

coarse の16 blocks が全画面を見るので、全 tile の間で中間特徴を共有する経路ができる。coarse の tokens は全画面の1/4で、4K（4096×4096、65,536 tokens）の4分割では tile 1枚と同じ16,384 tokens になる。

fine 段の attention は tile 内に限られるので、段別分割は元の全画面モデルとは別の演算である。

skip の扱いは次のとおり。

- fine入口→fine出口の skip: tile 内で閉じる。
- coarse区間内の skip: 全画面で閉じる。
- 段をまたぐ skip の有無: 保存 topology で確認し、G1 に含める。CPU 試験用の CNN28 構成では、上の2種類だけである。

### 3.2 段の境目で勾配を受け渡す backward（tile ごとに graph を閉じる）

全 tile を1つの graph にすると、保持テンソルが全画面と同じ規模になり、4Kで載らないという全画面と同じ問題に戻る。そこで、fine段は tile ごとに graph を閉じたまま、段の境目でだけ勾配を受け渡す。

1. **fine入口 forward:** 各 tile の fine 入口を計算し、core の出力から全画面の fine 特徴 `X` を組み立てる。
2. **coarse forward:** `X` から coarse 区間を全画面で計算し、出力 `C` の graph を保持する。
3. **fine出口（tile ごと）:** `C` の該当部分と skip 値を葉テンソルとして fine出口を forward し、core の損失で backward して graph を閉じる。`C` と skip への勾配を蓄積する。
4. **coarse backward:** 蓄積した勾配で coarse を1回 backward し、`X` への勾配を得る。
5. **fine入口 backward（tile ごと）:** `X` と skip の勾配の該当部分で、fine入口を backward する。

**勾配の一致の範囲:** 勾配は、同じ段別演算を1つの graph にした参照と一致する（連鎖律、G1で検証）。fine attention を局所化しているので、元の全画面モデルの勾配とは一致しない。

**全 tile で共有する入力:** text 条件（LLM adapter の出力を含む）、timestep・adaLN 条件、固定位置 embedding の入力は全 tile で共有される。これらへの勾配も、tile 間で漏れなく集約する。共有 graph を最後まで保持するか、共有の出力を葉にして勾配を蓄積し最後に1回 backward する。

**更新は全段の後に1回だけ:** gradient clip、optimizer 更新、MLP 投影、zero_grad は、手順5の後に1回だけ行う。

**費用:** 受け渡しで増える FLOP はない。ただし次の費用が別にかかる。

- 境界勾配の蓄積バッファ: `C` 分（全画面の1/4 × D）、`X` 分（全画面 × D）、skip 分
- 共有条件の勾配集約
- 3.3 の survey

fine入口の graph は、手順5まで保持する必要がある。保持の仕方は次の2つから選ぶ。

| 方式 | 境界テンソル（計算、batch 1行あたり） | 演算 |
|---|---|---|
| A. 保持 | 1280×2048: 0.51 GiB、4096×4096: 2.88 GiB | 追加なし |
| B. 再計算（手順5で fine入口を再forward） | 1280×2048: 0.31 GiB、4096×4096: 1.62 GiB | 約+9.4%（Linear項、計算） |

参考に、全画面は 0.62 / 4.00 GiB、現行の全block分割は 0.31 / 1.00 GiB である。

**これらはピーク VRAM ではない。** checkpoint 境界テンソルだけの、1行あたりの計算値である。

- **行数で倍になる:** batch 4 に CFG 追加1行の計5行なら、4096×4096 の方式A の境界テンソルだけで約14.4 GiB、全画面は約20.0 GiB になる。
- **別に必要なもの:** 重み・optimizer state・parameter gradients、境界勾配バッファ、全解像度の CNN256 と skip の保持、block 内の一時メモリ（MLP中間・attention）が加わる。

block 内の一時メモリは、fine block では tile、coarse block では全画面の1/4に比例する。

**既定は A とする。** 方式B の演算増は、attention 削減による時間短縮（現行で約10%）をほぼ打ち消し、時間の絶対条件を満たせない見込みである。

方式A でVRAMが不足する場合は、既存の checkpoint offload（`cpu_offload` / `async_cpu_offload`）と activation dispatch で、canvas に比例する境界テンソルをホストへ逃がす。offload を使う構成では、転送量・ホストメモリ・転送込みの更新時間も G2 の測定対象とする。方式B は、それでも載らない場合の最終手段とする。

### 3.3 CFG ペアの全画面 RMS

手順3で tile ごとに graph を閉じるので、ある tile の損失を出す時点では、他の tile の予測がまだない。

**方式a を採用する（第一候補）。** 現在の全画面 RMS の意味を保ったまま、追加 forward を fine 出口と出力 head に限定できる。

| 方式 | 内容 | 費用 |
|---|---|---|
| a（採用） | 選択された pair 行だけで、fine出口と出力 head の no-grad survey を行う。coarse の出力は共有済みなので再計算しない | 追加 forward がある（全 block の現行 survey より小さい）。G2 で別記して測る |
| b | 全 tile の fine出口 graph を保持してから損失を計算する | 保持テンソルが fine出口ぶん（6N）増え、メモリの目的と衝突する |
| c | 前の更新の RMS を使う | 学習の目的が変わる |

### 3.4 固定の位置embedding

全画面座標を基準にした固定の2次元 sin/cos 位置 embedding（学習パラメータなし）を patch embedding に加算する。

実装の新規宣言は `fixed_normalized_fourier_v2` を用いる。最大周波数は各軸につき
canvas 全体で16周期を上限とし、小さい格子では `(軸のpatch数−1)/2` までさらに抑える。
全画面の格子から周波数を決めるため、tile と全画面の重なる位置は同じ値になる。
旧 `v1` の1〜256周期は小さい格子でNyquist限界を超えるため、新規のG0評価には使わない。
旧宣言を持つ保存物の意味は読み込み時に維持し、暗黙に新encodingへ変換しない。

- **適用範囲:** 全画面と tile の両方、学習と生成の両方に、同じ規則で与える。全画面は座標の全範囲、tile はその一部を受け取る。
- **既存の位置分岐:** 学習する位置分岐（`absolute_fourier_v1`）は、新方式では使わない。
- **関数保存の放棄:** 固定値を加えるので、導入時に既存の予測は変わる。ゼロ初期化による関数保存は意図的に放棄する。

**段別分割とは分けて評価する。** 係数 `s` の既定は0とし、非ゼロ係数の採用はオーナーが判断する。BF16 加算後に残る割合や予測の変化量だけでは適切な値は決まらず、学習前や短期学習後の画質から長期適応の成否を決めない。

### 3.5 halo

fine段の halo の既定は0とする。継ぎ目の文脈は、全画面 coarse の結果と、生成時に毎 step 全画面 latent から切り出す仕組みが与える。継ぎ目の品質は G3 で判定する。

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

生成でも同じ段別分割を使う。no-grad なので graph の保持は不要で、fine block の一時メモリは tile 規模、coarse は全画面の1/4規模になる。

coarse 段により、構図を決める中間特徴を全 tile で共有する経路ができる。これは現行方式より有利な構造である。ただし fine 段は局所処理なので、人物の重複・見切れ・継ぎ目が解消するかは G3 で判定する。

全画面生成には、3.4 の位置 embedding だけが加わる。

### 3.8 既存機能との組み合わせ

LoRA、ControlNet（LLLite を含む）、reference guide、style transfer は、新しい段別実行経路でも動作と条件の合成を検証する（G1）。

## 4. 計算量と資源の理論見積もり

全画面に対する比（計算、halo 0）。

| 項目 | 現行方式（全block分割） | 段別分割（3.2 A） |
|---|---|---|
| Linear・MLP | ±0% | ±0% |
| self-attention（1280×2048、2分割） | −50.0% | −46.2% |
| 境界テンソル（4096×4096、4分割、1行） | 1.00 GiB | 2.88 GiB（全画面 4.00 GiB） |
| block 内一時メモリ | tile 規模 | fine: tile、coarse: 全画面の1/4 |
| CFG survey | 全 block | fine出口＋head、pair 行のみ |
| tile 間で中間特徴を共有する経路 | なし | coarse 段 |

現行方式は attention −50%（計算）で、実測の更新時間は約10%短縮だった。段別分割の時間改善は、現行のペア0の場合に近いと見込む。ただし、survey と勾配集約の費用を差し引く必要があり、実測ではない。

境界テンソルは全画面より小さく、4K で現行方式より大きい（計算）。この差は、中間特徴を共有するために coarse 段を全画面で計算する費用である。

## 5. 合格条件と順序

実装・勾配・資源・継続状態を検証して本番再開する。オーナーの追加指示により、227更新程度の画質は再開のゲートにしない。長期間の学習による画質評価はオーナーが行う。

| ゲート | 内容 |
|---|---|
| G1 CPU等価性・合成 | 段別分割の coarse 出力が、同じ入力の全画面 coarse 出力と一致すること。halo 0 の fine 段の core 出力が、tile 単独の参照計算と一致すること。3.2 の受け渡し backward の勾配が、同じ段別演算を1 graph にした参照と、共有条件（text・LLM adapter・timestep）を含めて一致すること。clip・optimizer・MLP 投影が1回だけ行われること。保存 topology の skip が段をまたがないこと。LoRA、ControlNet/LLLite、reference guide、style transfer が段別経路で動き、条件が合成されること。 |
| G0 位置 embedding | 段別分割とは別に評価する。既定の `s=0` を維持し、非ゼロ係数の採用はオーナーが判断する。 |
| G2 資源 | 分割か全画面かだけを切り替える。位置 embedding と adapter の扱いを両側で統一し、その他の設定も同一にする。[既存A/B](../audits/ANIMA_PARTITION_SPEC_AUDIT_20261104.md#比較条件)と同じ手順で、1728×1248、1280×2048、全画面が載る最大級の canvas で、CFGペア0/1 を測る。更新時間が非分割より短いこと（絶対条件、survey と勾配集約を含む）。ピーク allocated が非分割より小さいこと。canvas を大きくしたときのピークの増え方が非分割より小さいこと。全画面が載らない canvas（4K級）で分割が載ること。offload を使う構成では、転送量・ホストメモリ・転送込み時間も記録すること。 |
| G3 継続・観察 | 短い run で有限更新・named optimizer state・保存と再読み込みを確認する。生成結果はオーナーの長期評価用の参考であり、エージェントが画質で本番再開を拒む条件にしない。 |

## 6. 実装順

各段階を独立にコミットする。新しい学習パラメータは、`param_defaults.py` → OpenAPI → Pydantic → frontend の順で追加する。

1. **段別の forward 実行器:** `run_rewired_anima` の hybrid 経路に、fine 段だけ tile ごと、coarse 段は全画面で回す実行器を追加する。
2. **勾配受け渡しの backward:** `_backward_regions` に 3.2 の手順を実装する。共有条件の勾配集約と、全段の後に1回だけ更新を行う規則を含める。方式A を既定とし、方式B は明示的な選択肢とする。
3. **CFG RMS:** 3.3 の方式a を実装する。
4. **宣言と生成側:** checkpoint 宣言 `stagewise_v1` と、生成側の実行器を追加する。
5. **既存機能の段別経路:** LoRA・ControlNet/LLLite・reference guide・style transfer の段別経路を検証する。ここまでで G1 を判定する。
6. **固定位置 embedding:** パラメータを持たない。全画面・tile・生成に同一規則で入れる（G0）。
7. **測定:** G2 の資源測定と、G3 の品質確認を行う。

## 7. 起点の重み

step 約251594以降の更新には、見切れの傾向が含まれる。

step 242174 から 251594 の間には、MLP 半径制約・CFG ペア変位ペナルティ・入力 jitter の3実験（`012a1d367`、[Full FT experiments](ANIMA_FULLFT_EXPERIMENTS.md)）による約9,400更新がある。オーナーによれば、この区間で改善していた。この区間の checkpoint は残っていない。

- ローカルの保存は、`save_every: 5000` のローテーションで消えた。
- HuggingFace 側は `hf_upload_keep_last: 1`、`hf_upload_squash_history: true` で、過去の版を持たない。

起点の候補は次のとおり。

- **step 242174（新 run の第一候補）:** `local/anima-resume-20261103/reference/` に、重み・optimizer state・training state sidecar が読み取り専用で残っている。同じ3ファイルを本番 run の `backup/` にも複製し、SHA256 の一致を確認した。これは3実験の不変開始基準（`anima_experiment_reference_path`）そのものである。同じ3実験の設定で新しい実験を始めれば、開始 SHA256 の契約を満たし、optimizer moments も復元できる。halo 修正前なので見切れの学習は受けていないが、3実験による改善も含まない。改善区間の約9,400更新は再学習になる。採用前に基準画像を確保する。
- **step 218514 の backup 重み:** 本番 run の出力ディレクトリの `backup/` にある。halo 修正前の重みだが、見切れの傾向を含まないとは確認していない。[RUN185 character response 監査](../audits/RUN185_CHARACTER_RESPONSE_2026_11_02.md)では、初期 CFG 制限なし・20 steps・CFG 7・shift 1 の条件で、画面の大部分が暗い平面になり、人物が上端に小さく出る破綻が記録されている。同じ破綻は公式 Anima Base v1.0 にもある。採用前に、変更前の状態で基準画像を確保する。採用する場合は、optimizer を新規に初期化し、warmup を行う別 run とする。
- **現在の重み:** 新方式の学習で回復するかを、G3 と同じ方法で確かめる必要がある。

固定位置 embedding の導入は、どちらの場合も既存の予測を変える。パラメータの追加はないので、現在の重みから続ける場合は named optimizer state を全件そのまま復元できる。

## 8. オーナーの判断が必要な事項

1. 固定位置 embedding は既定 `s=0` を維持する。非ゼロ係数の採用と長期学習の画質評価はオーナーが判断する。
2. 起点はオーナー指定の step 242174（optimizer 込み）とする。重み・moment・露出履歴を保持した新データepochからの継続は承認済み。
3. G2 で時間の絶対条件を満たさなかった場合に、この構成で分割学習を使わないこと。

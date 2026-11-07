# Anima 段別分割学習・生成の再設計

作成 2026年11月7日。対象構成は 6F16C6F+CNN256（fine 6 blocks → coarse 16 blocks（2×2縮小）→ fine 6 blocks、coarse区間にfine解像度のcompact CNN）、native codec、FP32 owner / BF16 compute、全28 blockのgradient checkpointing。

本書は設計であり、未実装・未測定である。数値のうち「計算」と書いたものは token 数からの理論値で、実測ではない。

## 1. 絶対条件

**分割学習は、同じ重み・batch・CFG行数・checkpoint設定の非分割学習より、ピークVRAMと更新時間の両方が小さいこと。** 片方だけの改善は不合格とする。

あわせて、分割学習が非分割の生成品質（構図・見切れ）を損なわないこと。

## 2. 現行方式の問題

### 2.1 資源

[同条件GPU A/B](../audits/ANIMA_PARTITION_SPEC_AUDIT_20261104.md#後続検証-分割だけを切り替えたgpu-ab)（halo 0、2分割）で、現行方式は絶対条件を満たしていない。

| 条件 | 更新時間 | ピークVRAM |
|---|---|---|
| CFGペア0 | 約10%短縮 | 0.57–1.29 GiB増加 |
| CFGペア1 | ほぼ同等 | 0.41–2.07 GiB減少 |

原因は次のとおり。

1. 領域ごとにbackwardするため、後の領域のforward/backwardが、前の領域で作られた全パラメータ勾配を保持したまま動く。
2. CFGペアがある場合、全画面RMSを確定するno-grad survey forwardが各入力で追加される。
3. Linear・MLP・cross-attentionの演算は token 数に比例し、分割では減らない。減るのはself-attentionの二次項だけである。

### 2.2 品質

2026-11-04 の halo 修正（`9ee145c53`）以降、4096 tokens を超える画像は半分程度の tile として学習された。各 tile はモデルから見て画像全体と区別できない。

- RoPE は相対位置だけを表す。
- global adapter と位置分岐の寄与は、ゼロ初期化と本体と同じ学習率のため、patch embedding の約0.05%にとどまる。

その結果、高解像度データが実質的に見切れた切り抜き画像として学習された。本番 run では step 約251594以降、分割しない学習中サンプルで体の一部が切れた構図が頻発した。オーナーの判断で学習は停止した。

分割生成では、構図が決まる高ノイズの序盤に各 tile が独立して構図を決め、上下に別の人物を描く失敗が記録されている（[仕様監査](../audits/ANIMA_PARTITION_SPEC_AUDIT_20261104.md#後続確認-分割生成での構図の分断)）。global adapter は noisy latent の線形要約を入力層に一度加えるだけなので、深い層の構図情報を tile 間で共有できない。

## 3. 設計

### 3.1 段別分割: fine段だけを分割し、coarse段は全画面で計算する

1. **fine入口（blocks 0–5）:** tile ごとに計算する。
2. **段の境目:** 各 tile の core の出力を全画面の fine 特徴に組み立て、境界モジュールで縮小する。
3. **coarse区間（blocks 6–21）:** compact CNN を含め、全画面で1回計算する。coarse grid の tokens は全画面の1/4である。
4. **拡大後:** fine出口（blocks 22–27）を tile ごとに計算する。

skip の扱いは次のとおり。

- fine入口→fine出口の skip: tile 内で閉じる。
- coarse区間内の skip: 全画面で閉じる。
- 段をまたぐ skip の有無: 保存 topology で確認し、G1 に含める。CPU 試験用の CNN28 構成では、skip は上の2種類だけである。

coarse の16 blocks が全画面を見るので、構図と遠方の関係は近似なしに全 tile で共有される。tile が自分を画像全体と取り違える経路は fine の12 blocks に限られ、その入力には全画面 coarse の結果が含まれる。

1280×2048 での規模の比較は次のとおり（計算）。

| 項目 | tokens |
|---|---:|
| 全画面 fine | 10,240 |
| coarse | 2,560 |
| 2分割 tile（halo 0） | 5,120 |

coarse段の activation は tile より小さい。

### 3.2 全tileを1つのgraphにして1回でbackwardする

全 tile の forward を1つの計算 graph にまとめ、損失を合算して1回 backward する。3.1 の段の境目で tile 間に依存が生じるため、領域ごとに graph を閉じる現行方式は使えない。

- **保持する activation:** 全 block の checkpoint 境界テンソルだけで、合計は全画面とほぼ同じ規模である。recompute 中の一時メモリは、fine block では tile の大きさになる。
- **パラメータ勾配:** backward 中に一度だけ蓄積される。前の領域の勾配を抱えたまま次の領域を処理しないので、2.1 の原因1がなくなる。
- **CFGペアの survey:** 全領域の予測が backward 前に揃うので、全画面 RMS を同じ forward の出力から計算できる。追加の survey forward（原因2）は不要になる。

### 3.3 固定の位置embedding

全画面座標を基準にした固定の2次元 sin/cos 位置 embedding（学習パラメータなし）を patch embedding に加算する。

- **適用範囲:** 全画面と tile の両方、学習と生成の両方に、同じ規則で与える。全画面は座標の全範囲、tile はその一部を受け取る。
- **大きさ:** 固定の係数 `s` を掛ける。BF16 の丸めで消えない大きさで、かつ既存の挙動を乱しすぎない値を、実重みでの出力変化の測定から決める（5章 G0）。
- **既存の位置分岐:** 学習する位置分岐（`absolute_fourier_v1`）は新方式では使わない。

固定値を加えるので、導入時に既存の予測は変わる。ゼロ初期化による関数保存は意図的に放棄する。

### 3.4 halo

fine段の halo の既定は0とする。継ぎ目の文脈は、全画面 coarse の結果と、生成時に毎 step 全画面 latent から切り出す仕組みが与える。

halo は Linear の演算量を直接増やし、attention の削減を打ち消す（計算、1280×2048、2分割）。

| halo | 段別分割 Linear | 段別分割 attention | 現行（全block分割） attention |
|---:|---:|---:|---:|
| 0 | +0.0% | −46.2% | −50.0% |
| 4 | +4.7% | −40.2% | −43.6% |
| 8 | +9.4% | −33.9% | −36.7% |
| 16 | +18.8% | −20.2% | −21.9% |

1824×1248 では、halo 16 で attention の削減はほぼ0になり、Linear は+31%になる（計算）。halo を使う場合は、G2 の時間条件を満たす範囲に限る。

### 3.5 global adapter

段別分割では、coarse段が全画面を直接見るので、global adapter の要約経路は役割を失う。

- **新方式の扱い:** adapter を適用しない。
- **既存 checkpoint:** 宣言された adapter weight の読み込みと保存は互換のため維持する。

新方式は、checkpoint metadata の新しい分割宣言（例: `stagewise_v1`）で識別する。宣言のない旧 checkpoint の生成は現行どおりとする。

### 3.6 生成

生成でも同じ段別分割を使う。no-grad なので、fine block の一時メモリだけが tile 規模になる。coarse段が全画面で構図を決めるので、2.2 の上下分断は構造的に起きない。全画面生成には 3.3 の位置 embedding だけが加わる。

## 4. 計算量と資源の理論見積もり

全画面に対する比（計算、halo 0、2分割、1280×2048）。

| 項目 | 現行方式 | 段別分割 |
|---|---:|---:|
| Linear・MLP | ±0% | ±0% |
| self-attention | −50.0% | −46.2% |
| 保持 activation（checkpoint 境界） | 領域ごとに解放 | 全画面とほぼ同じ |
| 前領域の勾配を保持したまま次領域を処理 | あり | なし |
| CFG survey forward | あり（ペア時） | なし |

現行方式の実測では、attention −50%（計算）で更新時間約10%短縮だった。段別分割の attention 削減は −46.2% なので、時間の改善幅は現行のペア0の場合に近いと見込む。ただしこれは実測ではない。

VRAM が非分割より小さくなるかは、fine block の recompute 一時メモリの差で決まる。その差は測定するまで分からない。G2 で非分割より小さくならなければ、この構成では分割学習自体を採用しない。

## 5. 合格条件

| ゲート | 内容 |
|---|---|
| G0 位置 embedding の大きさ | 実重みで係数 `s` を数段階変え、全画面の予測の変化量と、BF16加算後に残る割合を測る。採用する `s` をオーナーが決める。 |
| G1 CPU等価性 | 同じ入力で、段別分割の coarse 出力が全画面 coarse 出力と一致すること。halo 0 の fine段の core 出力が、tile 単独計算の参照と一致すること。合算 backward の勾配が、同じ graph を手で組んだ参照と一致すること。 |
| G2 資源（絶対条件） | 実重み・合成入力で、[既存A/B](../audits/ANIMA_PARTITION_SPEC_AUDIT_20261104.md#比較条件)と同じ測定手順で行う。1728×1248 と 1280×2048、CFGペア0/1、可能なら4分割で、非分割に対してピーク allocated と更新時間の**両方**が小さいこと。 |
| G3 品質 | 本番とは別の短い run で、同じ prompt・seed の非分割生成を比べ、見切れが増えないこと。分割生成で構図が分断しないこと。判定はオーナーが行う。 |

本番の学習再開は G0–G3 の後とする。

## 6. 実装順

1. 段別の実行器: `run_rewired_anima` の hybrid 経路に、fine段だけ tile ごと・coarse段は全画面で回す実行器を追加する（G1）。
2. 合算 backward: `_backward_regions` を1 graph・1 backward に置き換え、CFG RMS を同じ forward から求める（G1）。
3. 固定位置 embedding: パラメータを持たない。全画面・tile・生成に同一規則で入れる（G0）。
4. checkpoint宣言 `stagewise_v1` と生成側の実行器（G1）。
5. G2 の資源測定。G3 の品質確認。

各段階をそれぞれ独立にコミットする。新しい学習パラメータは、`param_defaults.py` → OpenAPI → Pydantic → frontend の順で追加する。

## 7. 既存の重みと継続

step 約251594以降の更新には、見切れの傾向が含まれる。

- **251594より前の checkpoint から再開する:** 傾向を除けるが、それ以降の他の学習成果も失う。
- **現在の重みから再開する:** 新方式の学習で回復するかを G3 と同じ方法で確かめる必要がある。

どちらを選ぶかはオーナーが決める。

固定の位置 embedding の導入は、どちらの場合も既存の予測を変える。named optimizer state は、パラメータの追加がないため全件そのまま復元できる。

## 8. オーナーの判断が必要な事項

1. G0 の結果を見て、固定位置 embedding の係数 `s` を決める。
2. 再開元を、251594以前の checkpoint と現在の重みのどちらにするか。
3. G2 が不合格だった場合に、この構成で分割学習を使わないこと。

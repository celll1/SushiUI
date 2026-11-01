# Animaの低計算量更新方式の比較 — 2026-11-01

## 結論

同じモデル評価数のsolver変更・格子再配分・CFG補正を実重みで比較したが、
画質を保ちながら背景重複を安定して抑える常用方式は確認できなかった。
単一seedではCFG warmupやwarmup+APGで背景人物が見られなくなる一方、
別seed・promptでは重複が残り、描写の軟化もある。既定値の変更は勧めない。

後続の[初期軌道・上限付き更新の比較](ANIMA_BOUNDED_UPDATE_EVALUATION_2026_11_01.md)で、
少数区間の実Heun/midpoint補正、空間guidance、確率的更新、層を省いた構造補正も
実装・検証した。これらにも反例があり、本番へ自動適用する方式は採用していない。

## 問いと比較条件

shiftを上げると背景に小さい人物が現れる例について、人物の大きさだけでなく、
背景重複・色・描写を合わせて評価した。これは独立processでの方式検討であり、
公開API、既定値、常駐backendのsamplerを変更する実装ではない。

基準はprivate gallery case、768×1344、36step、CFG7.5、shift3、seed1654876082。
checkpoint SHA256は
`35635385c60185233cb6218dc809d96af370a234613656a2a5876dda22a86592`。
前の[中央構図・背景重複の追跡](ANIMA_CENTRAL_COMPOSITION_STEP_TRACE_2026_11_01.md)と
同じ実重み・portable TE・embedded VAE・native attention・pointwise fusionを使った。
positive/negativeは保存された全文を保持した。

全候補をguided velocity評価36回、cond/negativeのDiT forward合計72回に揃えた。
midpoint RK2だけは18区間×区間内2評価で36評価となる。通常のHeunを36区間で
実行するほぼ倍の予算とは区別する。新しいEuler対照は元画像と全pixel一致した。

## 更新幅の仮説

shift3の写像は`σ=3t/(1+2t)`。時間刻みの大きさと実際のlatent更新量は別であり、
後者は`Δx=Δσ*v_cfg`である。CFGによる速度の大きさ・方向も影響する。

| shift3のstep | 更新前σ | 次の区間の幅\|Δσ\| |
|---|---:|---:|
| 1 | 1.000000 | 0.009434 |
| 12 | 0.872093 | 0.014950 |
| 18 | 0.770270 | 0.020270 |
| 24 | 0.629032 | 0.029032 |
| 30 | 0.420000 | 0.045000 |
| 36 | 0.078947 | 0.078947 |

shift1の36区間は幅約0.027778。前の追跡で頭部様の塊が現れた12〜18stepでは、
shift3の幅はshift1より小さい。後半の幅拡大が無関係とは言えないが、
「粗い中間更新だけが一貫性を壊す」という説明は確定しない。
高精度な積分が、学習済みの望ましくない軌道を忠実に辿る可能性もある。

## 同じ36評価での候補

| 候補 | 方式 | 元のseedでの観測 |
|---|---|---|
| Euler shift3 | 元画像の対照 | 背景に複数の小さい人物 |
| Euler front3 | 最初の1/36を3分割、残りを33等分 | 背景人物が残る |
| AB2 front3 | 可変刻みの2段履歴、最初と最後はEuler | 背景人物は見られないが強い黄緑・水色の色崩れ |
| AB2 front3 restart | 幅比が1.5超なら履歴を再開始 | 色崩れは軽減、背景人物が残る |
| UniPC2 front3 | flow用の予測x0による履歴補正 | 背景人物と強い青色偏り |
| UniPC2 shift3 | 同じshift3の格子で履歴補正 | 背景人物が残る |
| Midpoint RK2 shift3 | 18区間×2評価 | 背景のカード状人物が残る |
| CFG-Zero* scale | negative速度の最小二乗スカラー補正 | 背景人物が残る |
| CFG-Zero* scale + zero1、shift3 | 上記＋最初の更新を0にする | 背景人物が残る |
| CFG-Zero* scale + zero1、shift1 | 同じ補正を一様格子で実行 | 背景のカード状人物が残る |
| 初期CFG3.5、shift3 | σ>0.75のみ3.5、以後7.5 | 薄い背景人物が残る |
| interval CFG、shift3 | 0.1<σ≤0.75のみ7.5、他は1 | 背景人物と色・形の変化が残る |
| CFG warmup、shift3 | σ1→0.75で1→7.5、以後7.5 | 背景人物が見られない。描画は柔らかくなる |

front3は36区間を保ったまま最初の幅を約0.009259にし、残りの幅を約0.029461に
配分した対照である。AB2は可変幅比を使い、一定幅用の係数を流用していない。
急な幅変更で外挿が強くなるため、履歴再開始も別対照にした。

UniPCはinstalled diffusers0.38.0のflow predictionを使用。σ1でのlog(alpha=0)を
避けるため、最初の区間は正確なσ1からEuler更新し、残りにUniPCを適用した。
DiTには従来通り0〜1のσを渡し、library内部の1000倍の時刻を渡していない。
dynamic thresholdingは使用していない。CFG-Zero*のnegative非空条件への適用は
論文のnull conditionからの適用拡張であり、その理論保証を転用していない。

## CFG warmupの更新則と反例

モデルのconditional速度を残し、negativeとの差を強調する量だけを初期に抑える。
基準のtxt2imgでは次の式を使った。

```text
p = 1 - sigma                  # sigma starts at 1
w = 1 + (CFG - 1) * min(p / 0.25, 1)
v = v_cond + (w - 1) * (v_cond - v_negative)
x_next = x + (sigma_next - sigma) * v
```

σ≥0.75の初期に構図を作る際の強い外挿を抑え、それ以降のCFGを元の7.5に保つ。
latent全体を縮小したり、人物領域をマスクしたり、描画後に背景を消す方法ではない。
shift3・36評価の格子そのものは変更しない。追加のモデル評価やVAE decodeはない。

同seedで全体の構図・色調も変わるため、元画像を保った背景除去という保証はない。
追加対照では、余白が問題だったprivate gallery caseはshift1/3とも大きい人物構図になるが、
小さい人物が残る。11753と同じpromptのseed1654876083も重複が残り、
seed1654876084では元のshift3に見られなかったバッグ内の複数人物が生じた。
単発の成功を一般化できないため、warmup単独を背景重複の解決策には採用しない。
img2img/inpaint/loop、低CFG、adapter、reference、partition、cacheとの組合せは未検証。

## x0に対するAPG補正の追加対照

同じwarmupに対し、予測x0のCFG差分をconditional x0へ投影し、平行成分を除いた。
さらにreverse momentum=-0.5、差分のL2 norm上限15を加える条件も分けて実行した。
上限15はこのprobeの比較値であり、Animaの推奨値・既定値ではない。

```text
c = x - sigma * v_cond
n = x - sigma * v_negative
d = c - n
# full APG only: d <- d - 0.5 * previous_momentum; norm limit 15
d_parallel = dot(d, c) / max(dot(c, c), eps) * c
d_corrected = d - d_parallel
x0_guided = c + (w - 1) * d_corrected
v_guided = (x - x0_guided) / sigma
```

投影はvelocityへ直接適用せず、実際のFP32 x_tから求めた予測x0に適用した。
全latentの各batch要素で内積を取り、momentumは生成ごとに初期化した。
モデルの実評価は全てσ>0で行う。追加のモデル呼び出しはない。

| 条件 | private gallery caseのseed | private gallery caseのseed・prompt、shift3 |
|---|---|---|
| warmup＋投影のみ | 背景人物は見られない | カード状の複数人物が残る |
| warmup＋APG | 背景人物は見られない、描写が柔らかい | 左下の複数人物が残り、描写も柔らかい |

したがって、APGのこの設定も汎用解としては採用しない。最新条件での成功だけを
示して、以前の失敗が解決したと判断しない。

## 評価回数を制限した実correctorの設計

履歴による補正に加え、現在の予測点を実際に評価して曲がりを確かめる方式を考える。
Eulerと同じ始点評価を使い、選択した区間だけ次を行う。

```text
h = sigma_next - sigma
x_predict = x + h * v_current
v_next = model_cfg(x_predict, sigma_next)       # one extra guided evaluation
x_next = x + h / 2 * (v_current + v_next)
```

追加のguided評価1回は、このCFG条件ではcond/negative合計2 forwardを要する。
36区間全てをHeunに替えず、最大2〜4区間に制限する。初期の細かい刻みを保ち、
前のtraceで頭部様の塊が形成されるσ約0.9〜0.75、その後に顔が明瞭になるまでの
σ約0.75〜0.4を候補区間にする。終端で既に完成した重複を消す目的には使わない。

固定区間から試し、必要なら隣接速度差と幅から局所誤差を推定して配分する。
一例は`|h| * |h/h_previous| * RMS(v_current-v_previous) / 2`。
これは重複人物の検出器ではなく、数値的な曲がりの代理指標にすぎない。
履歴solverを併用するなら、実correctorで軌道を変えた直後の履歴は再開始する。

この設計は後続比較で実行した。最大2回の実評価でも背景人物が残り、初回補正で
重複が消える条件には色崩れがある。詳細・前兆より前のprefix交換対照・実装・費用は
[後続監査](ANIMA_BOUNDED_UPDATE_EVALUATION_2026_11_01.md)を参照。

## 既存コードとの接点と判断

Anima txt2imgは`backend/core/pipeline_backends/anima.py`の
`_generate_txt2img_anima`から`anima_pipeline_ops.sample_txt2img`へ入り、
`anima_scheduler.AnimaFlowMatchScheduler.step`でEuler更新する。
この経路は汎用の`sampler`/`schedule_type`を新しい数値解法へ切り替える配線を持たない。
したがって、UIのsamplerを変えるだけで今回のUniPC比較と同じ挙動にはならない。

CFG warmupの接点は`anima_pipeline_ops._apply_advanced_cfg`と
`core/inference/custom_sampling.calculate_dynamic_cfg`。既存のlinear/quadratic等は
全過程を通した補間であり、今回の初期25%で到達して以後一定という式とは異なる。
製品化するなら既存方式の意味を変えず、無効を既定にした明示的な選択として扱う。
追加設定の既定値は`backend/api/param_defaults.py`に置き、OpenAPI、frontendの型・
保存metadata・復元、img2imgでのσ基準を合わせる必要がある。

UniPC・AB2・midpointへの単独切替、warmupの自動適用、step増加を、背景重複の
解決策としては推奨しない。数値精度と生成物の意味的一貫性は別の受入条件にする。

## 参照した一次資料と転用の限界

- [UniPC](https://arxiv.org/html/2302.04867): 履歴を使うcorrectorは追加のモデル評価を
  要しない。ただし本件のAnima U-netの背景重複を測定した論文ではない。
- [CFG-Zero*](https://arxiv.org/html/2503.18886): scale補正と初期zero更新を分けて検証した。
  十分収束したモデルではzero更新が悪化しうるという論文内の対照も採用判断に含めた。
- [Guidance interval](https://arxiv.org/html/2404.07724v2): 高ノイズ区間でのguidanceを
  抑える動機を参考にした。今回のlinear warmupは論文の二値区間方式と同一ではなく、
  EDM/SDXLの最適区間やFID改善値をAnimaへ転用していない。
- [APG](https://arxiv.org/html/2410.02416): denoised predictionでの投影、norm制限、
  reverse momentumを参照。論文のSDXL用の値をAnimaの受入値とは扱わない。

## 証跡

ignored evidenceは`local/anima-lowcost-sampler-20261101/`、生成画像・latentは
`outputs/anima-lowcost-sampler-20261101/`。`receipt.json`、`followup-receipt.json`、
`validation-receipt.json`、`apg-receipt.json`、`analysis.json`、`costs.csv`に設定・
モデル評価数・時間・torch memoryを保存した。`all-candidates.png`が全比較、
`warmup-success-and-counterexample.png`が成功例と失敗例の対照である。

正常終了を記録した23生成は全て最終latentが有限、guided評価36回/DiT forward72回。
同じseed・サイズ・positive/negativeの組では初期noiseとTE出力がbitwise一致した。
denoise実測は約10.38〜13.22秒、process内torch peak allocatedは約8.35〜8.71GiB。
サイズ768/896、初回のwarmup・stage移動も混じるため、この範囲を方式間の速度改善率に
換算しない。常駐backend・画面表示・CUDA context等を含むGPU全使用量でもない。

constant velocityの解析解、線形ODEの18/36/72/144区間比較、格子の単調性と端点、
APGの無効時CFG一致と投影直交性をCPUで確認した。UniPCの線形ODE誤差は全区間数で
単調減少せず、36区間で約8.9e-5、72で約1.58e-4、144で約6.64e-5だった。
これは全方式の厳密な収束次数を実証した試験ではない。

幅の違う画像を比較する診断用pixel MAEで1回shape不一致が起きた。生成済み出力を
保全して比較元を修正し、別名で再実行した。この最初の出力は23生成の集計に含めない。
backend/frontendのsource変更はなく、frontend buildは対象外。常駐backendの再起動・
モデル切替・学習開始/停止・gallery追加・保存設定の変更は行っていない。
6本のlocal scriptはcompile成功し、実重みprobeでproduction moduleの実importも通った。
終了時のserver/model/component identityは開始時と一致し、学習非稼働・生成idleを
確認した。所有者の`frontend/.package_hash`も開始時のhashを保持した。

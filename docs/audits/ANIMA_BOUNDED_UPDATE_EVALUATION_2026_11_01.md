# Animaの更新則・初期軌道・構造補正の実重み比較 — 2026-11-01

## 採用判断

元のpositive/negativeを保持した54生成（対照を含む）で、刻みの再配分、
評価回数を制限した実corrector、既存の動的CFG、空間・時間・normに基づく
guidance補正、確率的更新、層を省いた予測による構造補正を比較した。
背景人物を安定して抑え、色・描写・構図を同時に保つ方式は確認できなかった。
本番の既定値・API・frontendへ自動補正を導入しない。

初期guidanceの低周波成分だけを抑える新方式は、元の失敗seedでは改善したが、
別seedで重複が残り、元は正常だったseedにも人物群を生じた。単発の成功では
採用できない。これは[前の36評価比較](ANIMA_LOWCOST_UPDATE_STUDY_2026_11_01.md)を
拡張した検討であり、未実行だった少数区間の実correctorも今回検証した。

negative追記を許容する指示の間に実施した2生成は、システム改善の判定から除外した。
追加語を自動挿入する実装・推奨はしない。最終版のprobe driverは、保存元画像からの
positive/negative変更を拒否する。

## 条件と証拠の範囲

checkpoint SHA256は
`35635385c60185233cb6218dc809d96af370a234613656a2a5876dda22a86592`。
Anima U-net 6F/16C/6F・middle CNN256、native 16ch VAE、portable TE、native attention、
pointwise fusionを使った。adapter、partition、cache、compile、block swapは無効。
同じproduction loader/pipelineを独立processから実行した。

| 対照群 | サイズ | seed | 元画像・症状 |
|---|---|---|---|
| private gallery case | 768×1344 | 1654876082 | shift3・36step・CFG7.5、背景に小さい人物 |
| 同じprompt | 同上 | 1654876083 | 複数人物・カード状の背景 |
| 同じprompt | 同上 | 1654876084 | 元のshift3は背景人物なし。回帰検出用 |
| private gallery case | 896×1344 | 3945557795 | 元のshift1は中央に小さい人物。shift3では背景重複 |

2つの近いpositiveと3つの隣接seedを含む4群であり、広いprompt分布の統計評価ではない。
各群の初期noise・両側のTE出力は、採用判定に使う全54生成でbitwise一致した。
最終latentは全て有限。重複、色崩れ、構図・描写の判定は生成画像の目視であり、
finite検査やpixel差を品質スコアへ読み替えていない。

通常Eulerの対照は元画像と全pixel一致。構造補正batchの前後でも一致し、
一時的な層の省略が次の生成へ漏れないことを確認した。

## 前兆より前の軌道を変える対照

「頭部の前兆が見えた区間の刻みが細かいから、その前の更新は無関係」とは言えない。
同じnoise・encoded promptで、前兆が見える12〜18stepより前の
**σ=0.9489794969558716**までの格子だけを変え、その後を同じshift3格子に揃えた。

| σ≈0.949まで | 以後 | 全guided評価 | 最終画像 |
|---|---|---:|---|
| shift3の5更新 | 元のshift3 | 36 | 正常な色、背景人物あり |
| 一様格子を基にした2更新 | 同じshift3 | 33 | 背景人物は見られないが、強い暗いmagenta偏り |
| shift3の5更新 | 一様格子 | 40 | 背景人物が残る |

境界での初期2更新側と5更新側のx_tのRMS差は0.0552125。
5更新側は元のtraceとbitwise一致し、33評価側のsuffixは元のshift3と完全一致する。
この対照は、前兆より前の軌道が結果に寄与する証拠である。
特定の層・CFG・学習分布のどれが根本原因かまでは特定していない。

σ=0.75でもprefix/suffixを交換した。一様prefix9更新＋shift3 tail18更新は27評価で
背景人物が見られないが色崩れが強く、shift3 prefix18更新＋一様tail27更新は45評価で
背景人物が残った。後者および40評価の対照は原因切分け用であり、36評価と同予算の
採用候補には数えない。σ=0.75でのprefix状態もそれぞれ元traceとbitwise一致した。

## 実装して比較した更新

`tools/anima_sampling_experiments.py`が独立した実験engine、
`tools/probe_anima_bounded_sampling.py`が実重みdriverである。
本番samplerを置き換えるmoduleではない。`--execute`なしではplan表示だけを行う。
実行には登録済みの出力台帳、idle、source hash/model identityの一致が必要。

### 実評価の回数を制限した補正

HeunはEuler予測点、midpointは中点でconditional/negativeを再評価する。
最大1〜2回の追加guided評価に制限し、実correctorの直後は履歴を再開始する。
Eulerとの補正差を空間平均・lowpassへ制限する条件も分けた。

| 比較 | guided評価 / DiT forward | 観測 |
|---|---:|---|
| 一様格子の初回Heun | 37 / 74 | 背景人物なし、強い色崩れ |
| 一様格子の初回midpoint | 37 / 74 | 色は改善、背景人物が戻る |
| shift3の初期2区間Heun | 38 / 76 | 背景人物が残る |
| shift3の12・18step Heun | 38 / 76 | 背景人物が残る |
| 隣接速度差によるadaptive Heun、上限2 | 38 / 76 | 背景人物が残る |
| 初回midpointの平均・lowpass補正 | 37 / 74、または35区間＋1評価=36 / 72 | 背景人物が残る |
| 上限付き可変刻みAB2、一様格子 | 36 / 72 | 色崩れと背景の顔状描画 |

adaptive指標は`RMS(h*h/(2*h_previous)*(v-v_previous))/RMS(x_t)`。
数値的な曲がりの代理であり、人物検出・意味的一貫性の検査ではない。
高精度な積分が重複を減らすという結果は得ていない。

### 追加モデル評価のないguidance・更新

全て36区間・36 guided評価・72 DiT forward。
conditional速度を残して、CFGの外挿分だけを変更する条件を主に比較した。

| 方式 | 設定・変更対象 | 観測 |
|---|---|---|
| 既存linear/quadratic CFG | 1→7.5、quadratic power=0.5 | 元seedは改善。6083・11747で重複が残り、6084は人物入りバッグへ回帰 |
| 初期bandlimit | 外挿の高周波を抑え、σ=0.8で解除 | 重複が残り、描写も軟化 |
| 初期highpass | 外挿の低周波を抑え、σ=0.8で解除 | 元seedは良好。他の3群で重複、6084も回帰 |
| 初期DC抑制 | 外挿のchannel空間平均を抑制 | 重複が残る |
| 時間EMA | sigma距離で外挿を平滑化、τ=0.04 | 重複が残る |
| norm圧力制限 | 外挿norm/conditional norm上限1、global/local | 重複が残る |
| 中盤CFG notch | 0.4<σ≤0.9はCFG1、他7.5 | 重複が残る |
| 全過程CFG 1.01 / 3 / 5 | 1.01でも負側を評価して比較 | 1.01は著しい品質低下。3・5でも背景人物 |
| velocity投影 | 外挿をconditional速度へ直交化、global/channel別 | 重複が残る |
| velocity std rescale | conditional stdへの補正強度0.7 | 重複が残る |
| 予測x0のchannel moments | conditional x0の平均/stdへ強度0.7で補正 | 重複が残り、描写も変化 |
| RF ancestral型更新 | η=0.25/0.5、0.25<σ≤1 | 重複が残る |

最初のnorm上限2の条件は、元traceの最大比約1.34に対して実質的に制限が弱い。
これだけを強い制御の反証とは扱わず、上限1とlocal制限を追加した。

highpassの具体式は次の通り。9×9平均poolは外挿にだけ使い、最終画像はぼかさない。
σ≤0.8ではpoolも省略し、同seedの最適化前後は全pixel一致した。

```text
d = v_cond - v_negative
a = clamp((1 - sigma) / 0.2, 0, 1)
d_modified = d - (1 - a) * lowpass9(d)
v = v_cond + (CFG - 1) * d_modified
```

ancestral型は独立Generatorを用い、通常Eulerへ次の差分を加えた。
初期noise用の乱数列や他の生成の乱数状態を消費しない。

```text
up = eta * sigma_next * sqrt(1 - (sigma_next/sigma)^2)
down = sqrt(sigma_next^2 - up^2)
epsilon_hat = x_t + (1 - sigma) * v
x_next = x_euler + (down - sigma_next) * epsilon_hat + up * fresh_noise
```

η=0は分岐を完全に省略し、通常Eulerとbitwise一致する。
oracle場のGaussian分布保持はCPUで検証したが、実モデルのguided場で正しい分布を
保証するものではない。追加乱数による軽い処理時間増もある。

### 4回だけの構造補正

[Stability AIのSkip Layer Guidance](https://github.com/Stability-AI/sd3.5)と
[diffusersの実装](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/stable_diffusion_3/pipeline_stable_diffusion_3.py)
を参照し、同じpositiveで一部blockを省いた弱い予測を追加した。
SD3.5の推奨layer番号や改善値はAnimaへ転用していない。

```text
v = v_cfg + scale * (v_cond - v_cond_skip)
```

36回の通常CFGを保ち、weak conditionalのforwardを4回だけ追加する。
raw forwardは72→76回（+5.56%）。4回を「追加guided評価2回」と混同しない。
追加weight・TE encodeはない。層の省略はweak forward中だけで、例外時も復元する。

Animaのblock [6,10,14]または[10,11,12]、scale2/4、初期の2・4・6・8stepと
中盤の9・12・15・18stepを比較した。元seedは全条件で重複が残った。
初期[6,10,14]・scale2を他の3群にも適用し、6084は正常背景を保ったが、
6083・11747では重複が残った。これも汎用解として採用しない。

このhookは独立processの`Anima.blocks[*].forward`に限定した。
U-netの解像度変更や境界moduleを省略しておらず、native codec/全canvas/通常CFGの
限定構成だけを検証した。adapter、cache、compile、block swap、partitionとの合成は
probeが拒否する。gradient checkpointingを使う学習経路への実装ではない。

## 検証・費用・保存場所

合計56生成のうち、上記54生成がprompt固定。除外した文面変更2生成と、
CPU/GPU格子の丸め差によって対照不一致を検出した最初の未保存生成は別扱いにした。
丸め差は最大5.96e-8。保存済みGPU格子に固定して別名で再実行し、対照が一致した。

全batchでdenoise実測約8.10〜13.85秒、process内torch peak allocated約8.35〜8.61GiB。
27〜45評価、768/896幅、初回warmupが混在するため、一括の速度比較には使えない。
768幅の構造補正4追加forwardは約11.33〜11.87秒、同batch末尾の通常Eulerは約10.99秒。
各1測定であり、厳密な速度増加率やGPU全使用量の測定ではない。

CPU30 testsが成功。constant field、線形ODEの2次精度、補正回数上限、
FP32更新、無効時のEuler一致、oracle Gaussianの平均/分散・再現性、guidance投影と
x0 moments、一時patchの正常時/例外時の復元を含む。
変更Python3ファイルのcompileと実importが成功し、単独module importではCUDA未初期化。
実重みdriverもproduction moduleを実importして全batchを完走した。

ignored evidenceは`local/anima-bounded-updates-20261101/`。
`pilot`/`filter`/`cross`/`acceptance`/`hard-v2`/`structural`の各
`sources.json`・`results.json`・`final-state.json`にplan・実装hash・raw呼出数・状態を保存した。
`costs.csv`、`fixed-prompt-check.json`、`early-prefix-check.json`、
`causal-prefix-check.json`を併せて読む。画像・latentは同名の`outputs/`配下に保持し、
`highpass-counterexamples.png`と`causal-prefix-comparison.png`に主要対照をまとめた。
台帳は共有`local/probe_inventory.json`。ownerの目視確認のため保管し、削除していない。

再実行は元のgallery metadata・weightsと登録済み出力先を用意し、prompt変更を含まない
planだけを選ぶ。ラベルは新しいものにし、既存出力を上書きしない。

```powershell
venv/Scripts/python.exe tools/probe_anima_bounded_sampling.py --plan <plan.json> --evidence <evidence-dir> --output <registered-output-dir> --execute
venv/Scripts/python.exe -m pytest backend/tests/anima_sampling_experiments_test.py -q
```

API・frontendの変更はなく、frontend type-check/buildは対象外。
常駐backendの再起動、live model切替、学習の開始/停止、gallery追加、保存設定変更は
行っていない。server/model/component identityとownerの`frontend/.package_hash`は保持した。
今回の結果は、全checkpointでsampler改善が不可能という証明でも、学習側の欠陥の
特定でもない。少数の成功画像だけを根拠に本番へ自動適用しないという受入判断である。

std rescaleは[Common Diffusion Noise Schedules and Sample Steps are Flawed](https://arxiv.org/html/2305.08891)
の手順を参考にした。今回のvelocity/x0適用はAnimaでの実験であり、論文のSD2.1における
複数変更を束ねた品質改善値を継承しない。APG等の先行比較と一次資料は前の監査を参照。

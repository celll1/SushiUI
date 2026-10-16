# 局所latent精緻化枝: 実装・数値検証

2026-10-16。[共通契約](../decisions/LOCAL_LATENT_REFINER_DESIGN.md)と
[Anima適用](../decisions/ANIMA_LOCAL_LATENT_REFINER_DESIGN.md)の初回experimental実装を対象とする。
この記録は長期学習による鮮明さ・汎化の改善を証明しない。

## 実装範囲

- [共通component](../../backend/core/models/components/local_refiner.py): grid/prediction/clock/profile宣言、
  1D/2D/3D局所演算、phase展開、因果padding、mask、FP32重み、strict manifest。
- [Anima port](../../backend/core/models/anima/local_refiner.py): 外部x_tと外部velocity、最後のhidden、
  現在のsigmaだけを受け取る。旧latent座標へ戻す補正経路や教師入力は追加しない。
- profileは`image_p2_k128_l4` / `image_p2_k256_l4`。native、単一画像、v2 full passthroughに限定する。
  枝幅k>=target Cを検証する。分割学習、rewiring、予測cache、外部adapter等は拒否する。
  source/target codec identityの欠損をchannel形状で代用せず、REPA併用も初回profileでは拒否する。
- [学習lifecycle](../../backend/core/training/local_refiner.py): refiner_only/joint/base_only、
  named optimizer継続、非active momentsのCPU sidecar保存、shape/class/group照合、EMA保持、pending勾配の遷移拒否。
- API/default/OpenAPI/YAML、served capability、frontendの型・設定・復元・送信を接続する。
  inheritは保存済み構造に従い、新規attachは明示profileを要する。

共通coreの一般性と実architectureの有効化を区別する。
動画・音声・他画像architectureの実forwardへは、この変更でportを接続していない。
既存SenseNova固有refinerを自動変換しない。

## CPU確認

主回帰153件が通過。追加のEMA/fused optimizerを含む集中回帰65件も通過した（一部重複）。
変更backendのpy_compileと実importを、CUDAを初期化しないstub下で確認した。

- zero-attachの完全一致、低精度への全体変換後も枝のFP32重みを保持。
- 非対称phase配置、1D/2D/3D、batch分離、mask、因果性、初回out/次更新context勾配。
- 本物のAnima forward、FP32/BF16、3 mode、Gaussian bridgeの両側、教師noise変更への不変性。
- single/sharded保存と公開DiT loaderでの復元、欠損・shape・dtype・宣言不一致の拒否。
- 凍結momentsの保存→枝のみ更新→jointへの復帰、optimizer種別変更拒否、凍結EMAの保持。
- 公開txt2img/img2img/inpaintで各solver評価のCFG両側を精緻化。
- `9efd19ab`の全体canvas noise推定の切出しと、既存partition/guidance/Qwen/空間境界の回帰。
- SSOT/API/OpenAPIのdefault一致、YAMLへの伝播、modeの明示指定と省略の区別。

## GPU確認

GPUはRTX 6000 Ada、run 184の停止保存87901 stepを読み取り専用で使用した。
本体BF16、枝FP32、target入力`[1,64,1,56,92]`、text長512、幅128/depth4。
入力とtextは数値試験用の合成値で、教師画像や実生成品質の試験ではない。

1. zero-attachで既存出力が完全一致し、CPU/CUDA RNGが進まないことを確認。
2. 枝のみ3更新。LR=7.5e-7で出力weight 8,192要素が毎回変わり、contextにも勾配が到達。
   per-parameter clipとglobal clipの両方を通過。
3. 枝とoptimizerを保存・復元し、出力の完全一致と次の更新counterを確認。
4. 標準gradient checkpointingのforward/backwardを枝なし/ありで比較。

独立した小型native Animaでも、standard/CPU activation offload/async activation offloadと、
Block Swapのjoint/refiner_onlyを各2回forward/backwardした。
Block Swapではfused更新hookとtransfer conductorを通し、枝のFP32保持、次forward、flushを確認した。
公式weight全体でのoffload費用や全組合せの長時間安定性を測ったものではない。

| forward/backwardのみ | 枝なし | joint枝あり |
|---|---:|---:|
| warmup後3回の中央値 | 0.37736秒 | 0.38535秒 |
| GPU allocated peak | 16,342,684,672 bytes | 16,363,283,968 bytes |

この条件で時間は約2.1%、peakは20,599,296 bytes（約19.6 MiB）増えた。
少数反復の数値smokeであり、production optimizer、buffer/TE/VAE、保存時間を含むstep費用ではない。
従ってP4のstep時間10%/1 GiB予算の合格判定へ代用しない。

## 運用と残る受入

run 184を正常停止し、検証後は設定を変えず87901 stepから再開した。
start APIがresume選択を旧明示checkpointから`latest`へ正規化した。
この選択以外のYAML内容（dataset/LR/optimizer等）は一致する。
GPU試験の枝や重みはrun 184へ導入していない。
backendは指定のrestart APIで更新し、新しいdefaults/capabilityの配信を確認した。

frontendは型、送信対象key、保存/編集復元、非同期defaultの保持、capability表示、cancel経路を静的確認した。
ownerによるbuild/type-checkは未実施。
P4のmatched品質・production費用評価は別途受入を要する。
この段階の画質改善や全execution modeのGPU受入を主張しない。

## 追加監査: 非velocity・分割生成

初回実装の不足は、共通prediction宣言に対するloss/sampler試験の浅さと、Animaで実partitionを
全面拒否していた点だった。共通`predict`を追加し、q補正後のidentity/affine合成を一箇所に集めた。
affineは係数の有限性を検証し、gain=0のendpointで除算や残差加算を作らない。

| 対象 | 確認・対応範囲 |
|---|---|
| epsilon / VP-v / flow両符号 / x0 | 共通枝を更新後、既存`x0_recovery.predict_x0`と独立した解析式の一致を確認 |
| t=1 clean、noise scale付きx0 | 明示clockを渡し、native x0補正と既存の分母付きvelocity loss/sampler変換を分離して確認 |
| affine residual | 非ゼロ補正、zero-gain endpoint、非有限係数の拒否 |
| 共通枝の分割 | 固定されたq/Hに対し、1D/2D/3D、非対称patch、因果軸、mask、FP32/BF16で全体実行と数値一致 |
| Anima生成 | 新規`anima_partition`でtxt2img/img2img/inpaint。outpaintにも同設定を伝播。CFG各側のtile q/Hを組立後に共通枝を一度適用 |
| Qwen/Ming生成 | 既存native分割生成を回帰確認。共通refinerの実portは未実装 |
| その他のarchitecture | 共通refinerの実port・同一canvasのDiT分割生成は本変更の対応範囲に含めない。宣言だけで対応済みとは判定しない |
| diffusion tile upscale | 既存のpixel cropごとの`generate_img2img`委譲を静的確認。各tileが独立したcanvasで、Animaでは通常のrefiner付きimg2imgへ到達する。全体attentionとの同値性はない |

主回帰184件、GPU staging前の拒否を追加した集中回帰35件が通過（重複を除いて185件）。
Animaでは非ゼロ枝、oddなpatch canvas、true noise変更への不変性、
full-canvas noise推定の両bridgeへの切出し、条件側hidden分離、cancel、API/default/OpenAPIを確認した。
変更backendの構文検証と実importはCUDA未初期化のまま通過した。

追加の小型Anima GPU試験でも、BF16本体＋FP32枝でzero-attachが完全一致し、非ゼロ枝で
出力が更新され、公開txt2imgの2 step・CFG両側が通過した。共通6 prediction形式の
全体/halo分割の最大絶対差は2.39e-7。試験processのallocated peakは20,302,336 bytesで、
公式weight全体の費用測定ではない。run 184は停止せず継続した。
frontendの型・4経路のmultipart・queue/loop・gallery復元・target格子previewを静的確認し、
ownerのbuild/type-checkは未実施。稼働backendのrestartは行わず、配信への反映は次回restart時となる。

本体のtile attentionは全体attentionと異なり、分割生成の画質同等性は未受入。
共通枝の分割はfull q/Hを保持するため、全体canvasのmemoryをゼロにする方式ではない。
Animaのrefiner付き分割学習は引き続き拒否し、この追加監査ではrun 184の設定を変更しなかった。

## run 184への導入

2026-10-16、ownerの指示で89045 stepにて正常停止し、optimizer境界かつpending勾配なしを確認して
`image_p2_k128_l4`をattachした。幅128・深さ4、target 64ch、FP32の2,537,792 parameter、modeはjoint。
LR倍率1.0、設定LR 7.5e-7とし、momentのないparameterには既存の200 step warmupを適用する。
既存のLR・clip・dataset等は維持し、YAMLの差分はrefiner設定とmode明示フラグの5 keyだけだった。

AdamW8bitの既存691 tensor分のstateを名前で復元し、48 tensorをfreshとして扱った
（枝の43 tensorと、既存のmoment未生成5 tensor）。復元済みparameterへwarmupをかけ直していない。
16:16 JSTに実学習へ入り、89268 stepまで進行を確認した。取得済み217 stepのDB lossは有限だった。
適用stepのDB metricsでも`lr_latentdetailrefiner`が0から7.5e-7まで上がり、200 step warmupを完了した。
以後の通常checkpoint保存では枝の重み・宣言も保存される。品質受入P4は引き続き未了。
backendも指定のrestart APIで更新し、生成の`anima_partition`配信を確認した。

この再開の初期化は約16分。読み取り専用profilerで、concept batch計画の20 epoch分のpreviewを
新seedで作り、checkpoint seed復元後にもう一度20 epoch分作るCPU処理を確認した。
16:08:47に後半のepoch 2、16:09:17に4、16:13:09に17で、refinerのGPU計算が主因ではなかった。
残りは初回bufferのcaption/latent encode等。保存seedの早期復元、count専用計算、条件付きcache、
preview進捗表示に改善余地がある。今回のrunではこれらのstartup最適化は変更していない。

## 任意幅と途中変更の追加受入（2026-10-16）

`latent_refiner_width`は任意の正整数を受け付け、奇数・target channel数未満も使用できる。
後者は補正の出力rankを幅で制限する。0（既定）は保存幅を継承し、初回attach時だけpreset幅を使う。
古い128/256 presetが設定に残っていても、0指定で保存幅を上書きしない。

停止保存からの幅拡張は、旧channel、RMSの除数、clock embeddingの周波数を保持して初期予測を保存する。
追加channelは初期activationを0とし、非ゼロreadoutを通して初回更新から勾配を受ける。
縮小は`latent_refiner_resize_policy: truncate`の明示が必要で、先頭channelを残す非可逆な変更となる。
既定の`preserve`は縮小を拒否する。

変更はpending勾配のないoptimizer境界で受け付ける。重みとEMAを同じ写像で移し、
refinerの43 parameter tensorだけoptimizer momentsを初期化して既存のfresh-parameter warmupを適用する。
本体moments、global step、scheduler、data/RNGの継続状態は保持する。
保存形式v2に移行履歴と正規化・clock寸法を記録し、旧v1も読み込める。
次回以降の通常resumeは移行済みの重み・momentsをそのまま復元する。

- CPU回帰134件と6 subtestが通過。API/default/OpenAPI/YAML、v1/v2 loader、拡張・縮小、
  1D/2D/3D、複数回移行、EMA、active/parked/frozen optimizer state、破損・pending勾配の拒否を含む。
- 変更backendは`py_compile`と実importが通り、CPU検証中のCUDA未初期化を確認した。
  schema HTTP検証はASGI transportで実行し、稼働serverは変更していない。
- GPUではrun 184の92000 stepの枝を読み取り専用で使い、128→193を検証した。
  拡張直後の出力差はBF16で0、FP32最大絶対差2.39e-7、CPU/CUDA RNGは不変だった。
- 実AdamW8bitで本体の量子化momentsを保持し、枝の43 tensorをfreshとして更新した。
  追加channelの勾配を確認し、保存・再開後の次更新の最大parameter差は2.39e-8だった。
  小格子での試験processのallocated peakは177,244,672 bytes（約169 MiB）。
  公式Anima全体のstep費用や画質改善を測定したものではない。

frontendの型、default配信、保存/編集復元、送信key、旧backend時の拒否、数値入力を静的確認した。
ownerによるbuild/type-checkは未実施。run 184の幅・設定・学習は変更せず、backendもrestartしていない。
新機能の配信には、学習停止後に通常のbackend restartが必要となる。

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
  枝幅k>=target Cを検証する。実partition、rewiring、予測cache、外部adapter等は拒否する。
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

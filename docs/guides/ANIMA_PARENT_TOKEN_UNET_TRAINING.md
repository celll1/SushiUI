# Animaの親token展開とU-net学習

本書はv2 artifact向けの検証済み経路を記録する。新規swapもnative VAE latentのまま
`preserve_nd`でhiddenを調整し、対応するAnimaではこの親token方式を既定に使う。
v3 source-grid既定と汎用teacher replayは撤回した。
[全architecture共通の現行契約](VAE_SWAP_SOURCE_GRID.md)を参照する。
以下の「他architectureのpresetは変更しない」「native Animaの同値性は保証しない」は
親token方式を導入した時点の記録で、現行の新規presetには該当しない。

2026-10-17。対応するVAE swapから**新規U-net変換を選んだ場合**、
親token展開・1段平均縮小・nearest delta復元・親RoPEを使う。
通常の`dit_rewiring_mode`の既定値は`inherit`のままで、既存artifactの構造はその宣言から復元する。
[初期化の比較実験](../audits/VAE_SWAP_LIFT_UNET_20261017.md)を通常のFull FT経路へ移した実装である。

## 対応範囲と操作

現在の構造portはAnima Full FTに対応する。条件は次の通り。

- native image patch2、時間patch1、追加のblock別絶対位置なし。
- leak-free v2 full-passthrough VAE alignment。
- targetの空間圧縮率がsourceの2倍。元のAnima 8xからQwen-Image 2.1 VAE 16xが該当する。
- 通常の28 block layoutでは前後2 blockずつをfine、中央24 blockを親格子で処理する。

トレーニング画面で「Configure a new U-Net」→「Model preset」を選ぶ。
対応するswap artifactをinspectすると、default specに`token_lift: anima_parent_2x2_v1`が含まれる。
中央領域はゼロ基準の`[2,26)`、`down: avg_pool`、`up: nearest`、
`position_policy: parent_average`となる。任意block数には明示的な有効specが必要である。
VAE交換とpreset選択を同じ新規runで行う場合も、presetを交換後のgeometryへ解決する。

```yaml
training_method: full_finetune
dit_rewiring_mode: configure
dit_rewiring_spec: null  # モデルと交換後VAEからpresetを解決
```

旧checkpointからの変換は、新規runのbaseとして読み込む。
通常resumeはcheckpointと同じtopologyを要求する。
`dit_structure_transition: true`ではND変更・U-net化・flat化を明示でき、共通DiTと名前付きoptimizer stateを移行する。
[共通変換の仕様](../decisions/DIT_STRUCTURE_TRANSITIONS.md)を参照。
通常resumeでは追加parameterも復元され、既存のgroup順序とoptimizer stateを引き継ぐ。
LoRA/ControlNet等へこの構造portを適用する学習は拒否する。
既存の他architectureのpreset・保存operatorは変更しない。

新規native Animaのpresetも1段nearest/親RoPEを使うが、互換VAE alignmentがなければtoken展開は付かない。
その場合は異なる親特徴を縮小するため、flat teacherとの初期同値性を保証しない。

## 実際の処理

旧swapのpatch2 embeddingを4子へ展開し、子ごとの入力射影・phase・位置混合をゼロ初期化する。
全blockを新規作成する方式ではなく、元の28 blockとheadのweightを保持する。
位置の初期値は親RoPEの複製で、coarse領域はその**実際の角度**の平均を使う。
headは子ごとに計算し、各子に対応するphaseの行だけを取り出す。

1472×896、Anima＋Qwen-Image 2.1 VAE（64ch/16x）では、
`2 block × N5152 → 24 block × N1288 → 2 block × N5152`、全段D2048となる。
初期の4子は同じ特徴であり、独立な情報量が即座に4倍になるわけではない。
追加の139,265 parameterと前後のfine blockが、学習で子ごとの特徴を持てる。

Eを親の複製、Pを2×2平均、Fを中央block列とすると、復元は
`H_out=H+E(F(PH)-PH)`である。初期の`H=Eh`ではflatと同じ`EF(h)`になる。
学習後の子間差`R=H-E(PH)`はskipで残り、後段fine blockに届く。
中央24 blockが子ごとの相互作用を個別に処理する構成ではない。
位置混合係数を1へ強制するscheduleは追加していない。

入出力のVAE bridge・noise推定・予測形式・lossは従来のtarget-native契約を使う。
入力は現在のtarget noisy latent、clock、text条件だけで、teacher cleanや真のnoiseを追加しない。
既存local refinerには、最後のfine hiddenを4子平均したcontextを渡して元のmanifestを保つ。
refinerのjoint/base_only/refiner_onlyの学習範囲も既存規約に従う。

## 任意のSDXL-like追加枝

Topology editorの **Add SDXL-like modules (keep topology)** で、現在のparent
U-netのblock配置・平均pool・nearest残差復元・親RoPEを保持したまま、学習可能な
down/up補正・局所畳み込み・複数の圧縮skipを追加できる。追加は既定で無効。
最終projectionのゼロ初期化により、追加前のU-net予測から開始する。
Full FTで学習・保存・復元し、teacherの再実行や校正を追加しない。
中間Nをさらに減らす変更は、この初期出力保持には含まない。
[設計・検証](../decisions/SDXL_LIKE_PARENT_UNET.md)を参照する。

## 保存・生成・分割

`token_lift_io.*`は通常のモデルparameterで、Full FTのgroup/EMA/保存に含まれる。
topologyの追加宣言をhash対象として保存し、native config hashを暗黙に変えない。
loaderは宣言に合わせてmoduleを作ってからweightを読み、欠落・余分・非有限の構造weightを拒否する。
古いbilinear/coarse_integer artifactには新しい値を補完せず、従来のhashと動作を保つ。
埋め込みVAEから作る検証artifactもVAEを同梱し、既存のcodec保存検査を通す。

学習中sample、通常生成、復元後の生成は同じnative forwardを使う。
block offloadの対象は従来のblocksで、追加moduleは他の非block moduleと同じdevice配置に従う。
外部latentは依然patch2で切るため、入力解像度は親のpixel alignmentを必要とする。
hiddenのtoken strideはその半分。UI preview、bucket alignment、sample snappingで両者を区別する。

分割学習は親座標で計画し、fine/cumulative factorを換算してtileを揃える。
既存local refinerを学習する場合は従来どおり、全bucketがfull-grid fallbackへ入る設定を必要とする。
tileの親RoPEをglobal座標で作り、fine位置も同じglobal原点から導出する。
入出力のnoise推定は従来どおりfull noisy canvasから切り出す。
1段構成の分割生成も対応し、refinerを使う場合は親contextと外部predictionを全体へ組み立てて一度refineする。
自動分割のtoken上限・実測metadataは展開後のfine token数で数える。
さらに深い構成の分割生成は拒否する。分割生成と全体attentionの生成が同値になる保証はない。

## 検証

通常native forwardのFP32/BF16、既存refiner、checkpointing、Full FT group、
AdamWの保存後の再登録・state復元・次の更新の一致をCPUで確認した。
tileの位置がfull位置のcropと一致すること、実分割生成、API inspect/preview、
破損weightの拒否、旧artifactのoperator保持も検証する。
関連CPUテスト219件を確認し、変更Pythonの構文・実importとOpenAPI YAMLを検証する。

実weightは停止中のrun 184の102624-step checkpointを別processで読み取り、元runには書き込まなかった。
RTX 6000 Adaでの実学習経路の結果は以下の通り。

| 検証 | 結果 |
|---|---|
| 初期予測と旧swap、512px・sigma0.5・FP32 | MSE 3.26e-12 |
| 全parameterのoptimizer登録 | 2,095,080,785 parameter（追加139,265） |
| 追加入力 / phase / 位置係数のgradient norm | 1.452 / 1.398 / 0.148 |
| synthetic 512pxで全体backward＋SGD 1更新 | 有限・完了 |
| Full FT writerでVAE同梱保存→native loader→同じ更新後予測 | MSE 0（同じSplitLinear分解を再適用） |
| 1472×896、Euler40、CFG3.5の初期実生成 | 約10.8秒、blockごとのNが上記配分に一致 |
| 初期人物画像と前回flat基準 | PSNR42.26dB / SSIM0.99549 |

このprocessのpeak allocatedは約15.74GiB。SGDを使ったsynthetic 512pxのsmokeであり、
実runのAdamW等のoptimizer stateや1472×896学習のVRAMを表す値ではない。
初期画像の保持と更新経路を確認したもので、長期学習による細部改善は未測定である。

再現用CLIは`examples/vae_swap_unet_training_smoke.py`。
`--checkpoint <TARGET_NATIVE_CHECKPOINT> --companion-model <NATIVE_BASE_MODEL>`、
`--output <OUTPUT_ROOT> --execute`で実行する。追加のFull FT artifactは出力先だけに保存する。
`--execute`なしでは引数表示のみでGPUを使わない。

frontendは型・既定値の取得・設定変更・validation・エラー表示・保存payloadを静的レビューした。
build/type-checkはrepo ownerの担当で、この検証では実行していない。

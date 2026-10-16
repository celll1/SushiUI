# Token展開後のAnima U-net初期化監査

2026-10-17。旧swapから元のN/Dへ展開したモデルをU-net化した際の破綻を、
up演算・pooling・位置・縮小深さに分けて検証した。
**親ごとのnearest delta復元と親のRoPEで、1段U-netは初期生成を保った。**
bilinear delta復元と、旧swapより小さい格子への2段目の縮小は受け入れなかった。

## 比較対象

teacherはrun 184を102624 stepで停止・保存したtarget-native checkpoint。
[前回のtoken展開](VAE_SWAP_CODEC_REFINEMENT_20261017.md)と同じweightで、今回の追加学習は0 step。
通常の元Animaを新規swapした直後の品質評価ではない。

全armが**Anima、Qwen-Image 2.1 VAE（64ch / scale16）**を使う。
元AnimaのVAEは16ch / scale8だが、今回の生成・decodeには使わない。
bridge、元の28 block、head、学習済みlocal refiner（K=128）は共通。
外部入力は同じtarget latentの現在stateとtext条件だけで、reference画像・真のnoise・教師cleanを渡さない。

1472×896での構造を次のように表記する。全段D=2048。

| 記号 | 実際の格子・処理 | N |
|---|---|---:|
| F | 元のpatch2 embeddingから4子へ展開したpatch1相当のfine格子 | 5152 |
| C | 2×2平均した旧swapと同じpatch2相当の親格子 | 1288 |
| X | さらに2×2平均したpatch4相当の格子 | 322 |

元AnimaのNも同じ画像で5152だが、Fの初期4子は重複している。
通常のpatch1 embeddingを最初から新規学習した状態とは異なる。
各子を個別に元headへ渡し、自分のphaseに対応する出力行を選ぶ。
旧refinerのcontextだけは4子の平均へ戻して既存規約を保つ。

| arm | VAE | Animaのblock構造 | down / delta up / coarse RoPE |
|---|---|---|---|
| A: flat基準 | Qwen-Image 2.1 | 28F | 縮小なし / 親RoPEを複製 |
| B: bilinear | Qwen-Image 2.1 | 2F → 24C → 2F、fine skipあり | 平均 / bilinear / coarse整数座標 |
| RMS control | Qwen-Image 2.1 | 2F → 24C → 2F、fine skipあり | RMS / bilinear / coarse整数座標 |
| C: nearest | Qwen-Image 2.1 | 2F → 24C → 2F、fine skipあり | 平均 / nearest / 親角度を平均 |
| 位置control | Qwen-Image 2.1 | 2F → 24C → 2F、fine skipあり | 平均 / nearest / 意図的にcoarse座標2倍 |
| D: 2段 | Qwen-Image 2.1 | 2F → 10C → 4X → 10C → 2F、2段skipあり | 平均 / nearest / 各親角度を平均 |

RMS・位置controlは単発forward、A/B/C/Dは実生成でも比較した。
coarse整数座標と親角度平均は、今回のゼロ初期値・1段構成では一致する。

## 破綻の原因と復元式

親tokenを4子へ複製する演算をE、2×2平均をP、中央block列をFとする。
初期値は`H=E h`、`P E=I`である。
nearestのdelta復元では次が成り立つ。

```text
H_out = H + E(F(P H) - P H) = E F(h)
```

Animaの画像self-attentionは均一な重複数をsoftmaxで相殺する。
親と同じRoPEであれば、flatで4子を処理する場合と親だけを処理する場合が一致する。
text cross-attentionやtokenごとのMLP/normもこの同値性を保つ。

既存runtimeのbilinear upは、隣り合う親のdeltaを混ぜる。
本来同じ更新を受ける4子にも位置ごとに異なる更新を加え、次のfine blockへの入力を変える。
sigmaによって復元直後の子間分散は88～520となり、nearestの約1e-12以下と明確に異なった。
RMS poolingのgainは、同じ4子を平均する初期状態ではほぼ1なので、この誤差を直さない。

位置controlではnearestのままでも予測が変わった。
token数を合わせるだけでなく、fineとcoarseで同じ親の位置を表す必要がある。
probeはRoPEのcos/sinではなく**角度**をpoolする。

2段目の縮小は、すでに異なる親の特徴を混ぜるため同値性がない。
high-density skipで入力が保存されても、圧縮したblock列の更新自体がteacherと異なる。

## GPU測定

RTX 6000 Ada、SDPA、TF32無効。FP32 master weight、生成はBF16 autocast、
state・CFG・Euler更新はFP32。単発forwardは512×512の同じrandom target state、
sigma=0 / 0.25 / 0.75 / 1を使った。これはtrue-data prediction lossではない。

| 構成（全て上記Anima＋Qwen-Image 2.1 VAE） | FP32 prediction差MSE | FP32相対RMS差 |
|---|---:|---:|
| B: bilinear 1段 | 0.00339～0.198 | 4.60～53.46% |
| RMS down＋bilinear 1段 | 0.00339～0.198 | 4.60～53.46% |
| C: nearest＋親RoPE 1段 | 8.87e-13～5.36e-12 | 7.45e-7～2.61e-6 |
| nearest＋誤った2倍RoPE 1段 | 0.131～0.295 | 20.41～49.67% |
| D: nearest＋親RoPE 2段 | 0.00271～0.0373 | 5.11～14.26% |

CのBF16相対RMS差は0.599～1.494%。attentionのtoken数・還元順序の変更に伴う数値差が残る。
FP32の同値性とBF16のbit一致は区別する。

実生成は同じprompt/seed/初期noise、1472×896、Euler40 step、CFG3.5、shift3、negative空。
各blockの実入力Nが上記の構造と一致することをhookで確認した。
全画像を同じtarget VAEでdecodeし、Aとの差を測った。

| 比較構成 | 人物 PSNR / SSIM | 風景 PSNR / SSIM | 人物 / 風景の最終latent MSE |
|---|---:|---:|---:|
| B: bilinear 1段 | 22.93 dB / 0.86795 | 22.54 dB / 0.87372 | 0.07282 / 0.06207 |
| C: nearest＋親RoPE 1段 | 46.23 dB / 0.99688 | 45.61 dB / 0.99786 | 0.0002654 / 0.0002069 |
| D: nearest＋親RoPE 2段 | 11.33 dB / 0.64974 | 13.09 dB / 0.61462 | 0.7811 / 0.4390 |

Cは人物の顔・髪と風景の橋・建物を保った。Bはぼけ、Dは顔形状や建物の構成が変わった。
このPSNR/SSIMは**teacherからの保持率**であり、絶対的な画質や学習改善の指標ではない。

40 step・2-pass CFGの生成本体時間は、Aが31.32～32.15秒、Bが11.35～11.39秒、
Cが11.40～11.42秒、Dが10.94～10.95秒。TE load/encodeとVAE decodeは除く。
CはAの約36%の時間で、Dによる追加短縮は約4%だった。
以前の旧swap（28C）の別測定は約7.2秒なので、fine前後4 blockを持つCにはその追加費用がある。

## 学習可能性と初期化を外す場合

任意のfine特徴を`H=E(P H)+R, P R=0`と分解すると、nearest復元は
`H_out=E F(P H)+R`となる。子の差Rはskipで保存され、後段fine blockで処理できる。
中央blockはcoarse情報を処理する。全28 blockでfine相互作用を処理するflatとは異なる。

実weightのcheckpointing付きbackwardで、fine入力射影 / phase / 位置混合係数のgradient normは
1.544 / 1.926 / 0.104と有限・非ゼロ。peak allocatedは約8.94 GiB。
既存weightを凍結した512×512のgradient smokeであり、Full FTのVRAM測定ではない。

fine入力・phaseを同じ小さなrandom値へ変えた感度試験では、C対AのFP32 MSEが
標準偏差0で2.72e-12、0.001で4.23e-5、0.01で0.00692となった。
位置だけの混合係数を0.1にすると0.000116、1にすると0.0923だった。
これは学習更新や改善の証拠ではなく、同値な初期状態から離れた場合の感度である。
測定後は全追加parameterをゼロへ戻し、上の実生成はゼロ初期値で行った。

初期化ではfine入力・phase・位置混合をゼロに保ち、親由来のcoarse RoPEを使う。
その後の学習ではtarget lossとteacher predictionを併せて監視し、fine経路を育てる。
位置係数を最初から1へ固定する方法は採用しない。
2段目を使う場合はteacher fitting後の生成受入が必要で、今回の無学習の2段構成は未受入である。

## 実装・再実行・境界

`backend/core/experiments/vae_lift_unet.py`は既存のresidual runtimeを使い、
`up_from_coarse` extensionで`nearest(delta)-bilinear(delta)`を足す。
production specにnearestを追加したわけではない。
保存する実験reportはeffectiveなup/position policyを別に記録し、
bilinear宣言だけの既存artifactとしてはexportしない。

```powershell
<REPO_VENV> examples/vae_swap_unet_probe.py `
  --checkpoint <TARGET_NATIVE_CHECKPOINT> --companion-model <NATIVE_BASE_MODEL> `
  --output <OUTPUT_ROOT>/unet --gradient-smoke --execute
```

`--execute`なしは引数表示のみ。`--sweep-only`は実生成を省く。
matrixには各列のVAE・block構造・down/up・RoPEを表示する。
raw測定JSON、画像、latentは指定したlocal outputに保存する。

変更Pythonのpy_compileと実importが通過し、CUDAを初期化せずにCPU68件が通過した。
うち13件は1段同値性、反例、実block格子、任意の子残差保存、位置の勾配、
checkpointing、旧refiner contextを検証する新規テスト。

単独process・full canvasのAnima実験であり、通常API/artifact、分割学習・生成、block swapへは未接続。
他architectureのjoint attention・mask・prefix・動画境界の対応済みを意味しない。
通常APIとfrontendの変更はない。run 184は停止したままで、checkpoint/optimizerを変更していない。

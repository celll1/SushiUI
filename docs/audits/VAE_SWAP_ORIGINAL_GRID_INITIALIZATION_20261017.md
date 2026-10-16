# 元N/Dを保つVAE swap初期化の検証

日付: 2026-10-17。対象は[初期化実験](../decisions/VAE_SWAP_ORIGINAL_GRID_INITIALIZATION.md)。
通常APIへの接続、長期学習・生成品質の受入ではない。

## 実行とデータ

run 184を102624 stepで正常停止した。model、optimizer、stateの保存が揃い、
GAS=1、pending occurrence勾配なし、training processの終了を確認した。
旧runの重み・設定を新方式へ変更せず、再開もしていない。

初期化の基準は未変更のAnima base v1.0と、そのnative Qwen-Image VAE。
targetはQwen-Image 2.1 VAEの64ch / scale 16で、RGB画像にopaque alphaを付けた。
画像を縮小してsourceの格子を合わせるのではなく、両codecで同じ512×512 cropをencodeした。
FP32・posterior mode・codec既定の正規化を使用した。

48画像はすべて別artist directoryのgeneral-rated画像で、deterministicに選んだ。
fit 24枚、開発validation 8枚、新規test 16枚。captionも対応する画像のものを使った。
最初のvalidationでhead校正のnoise endpoint不足が判明し、sigma=1を含むrecipeを固定してから
追加16枚のtestを評価した。これは限られたartist画像の初期化試験で、全datasetの代表性は未確認。

## 格子と初期化

sourceの16ch×2×2とtargetの64ch×1×1を、同じ64次元tokenとして扱う。
512画像のNは両者1024、Dは2048。旧target-native swapのNは256。
1472×896でN=5152になるのはgeometryの計算であり、その解像度のGPU費用を測ったものではない。

paired fitで得たsimilarityのclean倍率は**g=0.2591468924**。
直交Qのnoise covariance相対誤差は2.31e-15未満だった。
gをそのままnoiseへ掛けず、source clockとstateを同時に変換する。
RF・VPのcorruption、prediction、clean/noise endpointは独立した解析oracleと一致した。

通常のridge clean mapは、24枚のheld-out全体でclean MSE=0.06846と小さい一方、
noise covariance相対誤差0.94976、最小特異値0.0001651となった。
逆写像の最大gainは約6057で、単純な双方向初期化の基準には採用しなかった。
similarityの全特異値はgで、noise clock補正後のsource noise gainは1。
出力のnoise endpointでは1/g≒3.86の誤差増幅があるため、直交性だけで受理していない。

native入力・head重みへの合成は、phaseと4 mask値を独立に確認した。
実入力重みでのFP64最大差は3.997e-15、image列のshapeは[2048,64]、headは[64,2048]。

## 凍結head校正

本体・Q/g/bを凍結し、fit画像24枚×6 exposure=144 exposureを使用した。
sigmaは0.05 / 0.25 / 0.5 / 0.75 / 0.95 / 1。
同じforwardのhead入力147456 rowで、元headからのdeltaをridge=0.1で校正した。
source head座標でのrow scaleを1/dとし、target MSEに対応させた。
target cleanとnoiseはlabelを作るためだけに使用した。

以下は**新規test 16枚のtarget velocity MSE**。各列は同じ画像・caption・noise seedを使う。
単位行列は、格子だけを合わせてcodec座標を初期化しない比較である。

| target sigma | 単位行列 | 直交Qのみ | similarity＋clock補正 | ＋head校正 |
|---|---:|---:|---:|---:|
| 0.00 | 6.85042 | 6.01927 | 1.13675 | 1.07509 |
| 0.25 | 8.76327 | 5.56912 | 1.34665 | 0.96525 |
| 0.50 | 4.42949 | 2.19683 | 1.06666 | 0.73358 |
| 0.75 | 2.37360 | 1.28614 | 0.99274 | 0.74083 |
| 1.00 | 1.89497 | 1.01363 | 1.43801 | 0.89450 |

similarityだけではnoise endpointでQのみより悪化した。head校正後は、このtestの全5時刻で
両者より低い誤差になった。head weightのdelta normは元の約79.6%で、小さな補正ではない。
paired clean mapだけで十分にcodecが一致したとは結論しない。
sigma=0付近のvelocity MSEには観測できないepsの誤差も含むため、その値から鮮明さを判定しない。

BF16本体の実weightで、外部target lossのbackwardが有限となり、head gradient norm=1.725を確認した。
試験processのGPU allocated peakは5,469,427,200 bytes（約5.09 GiB）。
batch 1・512画像・本体凍結であり、通常Full FTのVRAM/step時間の測定ではない。

## 既存U-netへの接続確認

同じモデルに既存`residual_delta_unet`を接続した。
前2 blockはN=1024、中24 blockはN=256、後2 blockはN=1024と実際の入力shapeで確認した。
Dは全blockで2048。新しいU-net実行機構を追加したものではない。

未校正topologyの1 exposureでは、flat teacherとのprediction MSE=0.47534だった。
target MSEはflatの0.59177に対し1.13420となった。
したがって、格子を縮小・復元できることと、初期予測を保存できることは区別する。
新codecでのflatモデルを基準に、topologyを別途teacher fittingする順序を維持する。

## 再実行と残る範囲

```powershell
<REPO_VENV> examples/vae_swap_original_grid_probe.py `
  --native-model <MODEL_ROOT>/anima-base-v1.0.safetensors `
  --target-source model:<MODEL_ROOT>/qwen21/original `
  --image-list <AUDIT_ROOT>/images.json --output <AUDIT_ROOT>/result `
  --side 512 --fit-count 24 --validation-count 8 `
  --backbone-probe --head-calibration --topology-smoke --execute
```

`--execute`なしでは引数を表示するだけ。runやcheckpointは変更しない。
画像listはpath/caption/rating/tagsを持つJSONで、48 artistを上記順に分離した。
保存pair cacheは同じpathと引数でのみ再利用する。元画像・codec内容を変更した場合は新しいoutputを使う。
保存するfold済みIOやheadは実験用の部分weightで、deploy可能な完全checkpointではない。

変更Pythonの`py_compile`と実importが通過。CPUのCUDA未初期化を確認し、
新規18件＋既存alignment 13件の計31件が通過した。
native/U-netの実forward・backward、checkpointing、phase/mask、RF/VPの数値oracleを含む。
API/frontendには変更がない。

通常trainer/samplerへのport、artifact保存・復元、tiled経路、他architecture、payload不一致、
joint warmup、U-net teacher fitting、複数seedの実生成品質は未受入である。
今回のMSEを、run 184の学習済みモデルとの画質比較や長期改善の証拠にはしない。

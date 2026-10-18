# run184のLayerNorm・出力head込みの容量検査

2026-10-18。[前回の切り分け](ANIMA_ARTIFACT_ATTRIBUTION_20261018.md)に対し、
「自由な80chの値をbridgeへ渡せても、実際の正規化headはその値を出せないのではないか」
を、同じcheckpointで検査した。

## 結果

**3教師・sigma=.25／1の全6条件で、実際のLayerNorm・AdaLN・線形head・
出力bridgeを固定したまま、教師latentを高精度に再現するhiddenを構成できた。**
FP32 velocity MSEは1.15–2.06e-11。LayerNormを省略したり、
その直後へ自由な値を注入した結果ではない。
実装のLayerNorm直前へhiddenを渡し、forwardを通し直した。

同じhiddenを実際のBF16 timestep／head／bridgeに通しても、
顔の線や衣装の模様を保持した。VAE直接再構成との画像PSNRは41.83–56.05dB。
今回の範囲では、現在の固定出力head＋bridgeの表現範囲が細部を必ず落とすという
仮説は支持されない。

これは**教師を用いて求めた容量検査のhidden**である。
DiT本体がnoisy latentとtextからこのhiddenを作ること、入力bridgeを含む
最適化の容易さ、他の画像・時刻まで十分であることは未検証。
VAE swapの全ての組合せへ一般化しない。

## 条件

- run184固定129000step、SHA256
  `e142f88294db794c5e5422cbd7c12fe7f475c0cb881396b43f44810bbb7298ca`。
- Anima flat ssDiT、28block、patch2、N1024／D2048、1024角。
  旧来target-native alignment v2、bridge80ch、U-Net／SDXL-like／refinerなし。
- Qwen-Image2.1 VAE、64ch／縦横16倍圧縮、native normalized latent
  `[1,64,1,64,64]`。前回保存した3教師のposterior sampleとnoiseをそのまま使用。
- 教師はteacher-A、teacher-B、teacher-C。全てgeneral。
  前回と同じEXIF／alpha／letterbox処理、同じ160角face・clothing ROI。
- noise seed611809507、全条件で同じFP32 noise tensor。
  `x_t=(1-sigma)*z+sigma*eps`、目標velocityは`eps-z`。
  sigma=.25では75%のclean情報を含み、sigma=1では入力stateは純粋なnoise。
- sigma=1も、教師に対してhiddenを解くORACLEであり、t=1からのT2I生成ではない。
  text encoderとDiT trunkはロードせず、headと時刻埋め込みだけをロードした。
- checkpointの全parameterを凍結。optimizer state／VAE／学習設定は変更しない。
  FP32検査後、同じhiddenをBF16へcastし、実際のBF16時刻埋め込み・
  AdaLN・head・bridgeで再評価。BF16専用のhidden再最適化はしない。
- 全画像をFP32 VAE、full-canvas、tilingなしでdecodeしPNG保存。TF32無効。

## hiddenの求め方と正規化制約

単にpre-LayerNorm hiddenをAdamで長く回すと、最適化の停滞と表現範囲の制約を
分離しにくい。そこで、固定headが取り得る出力を直接扱う。

時刻を固定すると、headは`W*(gamma*LayerNorm(h)+beta)`。
mean-zero空間へ制限した`W*diag(gamma)`のSVDをとり、
有効な320方向の係数と、headの出力へ影響しないnull方向に分ける。
LayerNorm後の値はmeanゼロ、L2 normがsqrt(D)未満であり、
有効係数に対するball制約として扱える。
今回はD2048、head出力は4phase×80ch=320、両時刻ともrank320だった。

まず出力bridgeだけの右逆を共役勾配法で求める。
次に、その80ch出力を作る最小normの正規化hiddenをSVDで求める。
必要なRMSは、全条件・全tokenで0.129–0.302、制約内の割合は100%。
null方向を加えて正規化RMSを満たし、LayerNormのepsilonも考慮して
pre-LayerNorm hiddenへ戻した。
逆解だけでMSE1e-9未満へ達したため、追加の反復最適化は不要だった。
反復が必要な場合に備え、同じball制約のprojected FISTAもprobeに実装してある。

得られたhiddenを**実際のFinalLayer.forward**へ渡し、unpatchifyして
`SpatialAlignmentPair.flow_velocity`を実行した。
単純化した演算とのMSEは約2.1–2.3e-12。
実装のLayerNorm後のmean絶対値は最大1.12e-8、RMSは0.9999994–0.9999997だった。
保存hiddenからの独立GPU再実行では、保存clean latentとの差は全6条件でMSE0。
重みのrequires_grad=Falseと、検証前後のstate hash一致も確認した。

## 定量結果

velocity MSEはswap先64chのnative座標で計算する。
画像PSNRはpaddingを除くcontent領域で、同じtarget VAE直接再構成を基準とする。
前回の教師RGB基準のPSNRとは基準が異なる。

| 教師・sigma | 実DiT単回のvelocity MSE | 正規化head ORACLE FP32 | 同hiddenのBF16実行 | BF16画像PSNR |
|---|---:|---:|---:|---:|
| teacher-A .25 | .527475 | 2.02e-11 | 3.34e-4 | 53.04dB |
| teacher-B .25 | .424224 | 1.78e-11 | 3.11e-4 | 56.05dB |
| teacher-C .25 | .504525 | 2.06e-11 | 3.32e-4 | 53.52dB |
| teacher-A 1 | 未測定 | 1.24e-11 | 2.86e-4 | 41.83dB |
| teacher-B 1 | 未測定 | 1.15e-11 | 2.77e-4 | 45.38dB |
| teacher-C 1 | 未測定 | 1.24e-11 | 2.87e-4 | 42.25dB |

FP32 ORACLE画像のPSNRは85.67–93.00dB。
sigma=.25の実DiT単回画像は同じVAE基準で22.02／25.42／22.92dB。
目標を知ったhidden最適化と、条件付きdenoiseの誤差は同じ意味ではないため、
この差を全てDiTの学習不足の割合に換算しない。

## 独立CPU照合で見つかった差

最初の独立CPU再実行は、sigma=.25でGPU保存値との厳密一致検査を通らなかった。
原因を分けると、64角のnoise priorのradial bin indexにCPU／CUDA間で4位置
（16,16／16,48／48,16／48,48）の差があった。
sigma=.25でのnoise estimate差のMSEは1.78–2.23e-6、clean復元値の差は2.42–3.01e-7。
同じGPU noise estimateをCPU側のhead照合へ与えると、clean差は1.63–1.71e-13になった。
sigma=1ではpriorのpower依存が消え、元から差は約2.6e-12だった。

今回の容量検査とdecodeは全条件CUDAの現行経路で統一している。
このCPU／CUDA差を理由に閾値を緩めてpassとせず、GPUでの再実行一致と、
同一estimate下のCPU head一致を別々に確認した。
現行学習・生成のfieldを途中で変えないよう、productionのbin計算は変更しない。
前回のCPU FP32 readoutとGPU BF16との差にも、このdevice差が含まれる。

## 再現・証跡

```powershell
venv/Scripts/python.exe -X utf8 examples/anima_normalized_head_probe.py --previous <PREVIOUS_AUDIT_ROOT> --output <OUTPUT_ROOT> --stage prepare --execute
venv/Scripts/python.exe -X utf8 examples/anima_normalized_head_probe.py --previous <PREVIOUS_AUDIT_ROOT> --output <OUTPUT_ROOT> --stage fit --device cuda --execute
venv/Scripts/python.exe -X utf8 examples/anima_normalized_head_probe.py --previous <PREVIOUS_AUDIT_ROOT> --output <OUTPUT_ROOT> --stage decode --device cuda --execute
venv/Scripts/python.exe -X utf8 examples/anima_normalized_head_report.py --previous <PREVIOUS_AUDIT_ROOT> --output <OUTPUT_ROOT>
```

probeは既定dry-run。CUDA fitting上限2GiB、実測peak allocated .142GiB。
decode上限16GiB、実測13.273GiB。専用training runは作らず、run184は停止しなかった。
開始時130315step、終了後130621step、phase training、finite loss .378704、LR7.5e-7を確認した。
1枚へのモデル過学習は、DiT本体の学習可能性を切り分ける別の検査として残す。

ローカル出力は`outputs/audits/anima_normalized_head_20261018/`。
`head_capacity.json`に全条件とlatent指標、`witness_verification.json`に独立照合と
state hash、`image_metrics.json`に画像指標を保存した。
`matrix_s0.25`／`matrix_s1`に全景・原寸・face・clothing版があり、
全18画像と実際にFinalLayerへ入力したhiddenも保存した。

構文チェックと実import、pack順序の逆変換、畳み込み＋headのadjoint、
解析解が既知の制約付き最小化とdual boundのCPU検証は成功した。

# Anima VAE swap / U-Net / SDXL-like performance, 2026-10-17

U-Net化は今回の条件で学習をoriginal比約2.7〜3.2倍、推論を約3.0〜3.2倍にする。
一方、学習peak VRAMはND保持swapとほぼ同じで、originalより若干多い。
SDXL-likeの追加費用はbatch4で学習時間約1.1%、推論時間約1.5%、学習allocated
約0.10GiBだった。これは構造の短時間比較であり、学習品質の評価ではない。

## 比較条件

N・D保持を既定にした現在の実装を比較する。「VAE swap」は現在のflat parent
lift版を指し、以前のN非保持swapは参考値として分ける。元のrunやcheckpointは
変更せず、Anima base v1.0とrun184 step102624の保存重みを読み取り専用で使用する。

| 項目 | 共通条件 |
|---|---|
| GPU / driver | NVIDIA RTX 6000 Ada 48GB / 581.94 |
| Framework | PyTorch 2.10.0+cu130 |
| 画像 | 1472×896、batch1 / batch4 |
| 精度 / attention | 学習FP32 master weight＋BF16 autocast、推論BF16 weight＋BF16 autocast。Torch SDPA、TF32無効 |
| 学習 | 全parameter FT、AdamW8bit（repo factory）、LR1e-7、global clip1 |
| Activation | 全28 blockをstandard checkpointing、CPU offload / Block Swapなし |
| その他 | grad accumulation1、EMA / SR / per-parameter clip / 画像分割なし |
| 追加latent refiner | 全構成でoff。SDXL-likeの局所補正とは別の枝 |
| 入力 | 同じ保存済み実TE条件、512 target slots。LLM adapterは毎回実行 |
| 学習データ | synthetic clean/noise、sigma0.5のflow state、MSE loss |
| 推論1step | CFG3.5の条件付き・無条件の逐次2 forward＋CFG合成 |
| 測定 | 各cellを独立processで実行、warmup3回、学習10回・推論20回の中央値 |

VAE encode/decode、TE本体、DataLoader、保存・sample生成は計測範囲外。
latent/textをcacheした学習・denoisingの計算部分を比較している。run184の
現在の全設定を再現したend-to-end iterではない。推論の20回は同じsigmaでの
反復であり、schedulerや画像保存を含む20-step生成の所要時間ではない。

VRAMはPyTorchのpeak allocatedとpeak reservedを分ける。学習のallocated値は
warmup中のoptimizer初期化peakと定常測定peakの大きい方で、モデル・勾配・
optimizer state・activationを含む。推論時にはoptimizerをまだ作っていない。
CUDA contextや他processのGPU使用量は含まない。

保存checkpointはnative baseがBF16、swap保存がFP32だった。loaderのdtype引数は
`assign=True`で読む通常浮動小数weightを一律castしないため、比較側で各phaseの
dtypeを明示的に統一し、全parameterのdtypeとbyte数を検査する。精度未統一の
予備測定は最終表に使用しない。

## 実行構造

全構成ともblock幅D=2048。native Anima VAEは16ch /8x、swap先Qwen2.1 VAEは
64ch /16x。外部diffusion stateはそれぞれのVAEのnative形式を維持する。

| 構成 | 外部latent（batch/frame軸省略） | blockごとのN |
|---|---|---|
| original | 16×112×184 | 5152 ×28 block |
| VAE swap（ND保持） | 64×56×92 | 5152 ×28 block |
| VAE swap＋U-Net | 64×56×92 | 5152 ×2 →1288 ×24 →5152 ×2 |
| VAE swap＋U-Net＋SDXL-like | 64×56×92 | 同じ2 /24 /2。rank64のdown/up・local・skipを追加 |
| 参考：旧N非保持swap | 64×56×92 | 1288 ×28 block |

各cellは実forward hookでこのN配分を検査する。学習では全parameterの99%以上に
gradientがあることも検査し、追加枝だけの学習をFull FTと取り違えない。
実parameter数はoriginalが2,091,068,928、ND保持swapとU-Netが2,092,542,993、
SDXL-like追加後が2,096,935,953。U-Net化自体は元の28 blockをすべて残す。

## 結果

### 学習1更新

秒/iterはforward＋MSE loss＋backward＋global clip＋AdamW8bit更新の中央値。
VRAMはpeak allocated、単位GiB（2³⁰ byte）。batch4の1iterは4画像の1更新。

| 構成 | batch1 秒/iter | batch1 VRAM | batch4 秒/iter | batch4 VRAM | batch4速度 /original |
|---|---:|---:|---:|---:|---:|
| original | 2.062 | 20.50 | 9.279 | 24.50 | 1.00× |
| VAE swap（ND保持） | 2.162 | 20.68 | 9.263 | 25.17 | 1.00× |
| VAE swap＋U-Net | 0.753 | 20.67 | 2.883 | 25.17 | 3.22× |
| VAE swap＋U-Net＋SDXL-like | 0.752 | 20.71 | 2.915 | 25.27 | 3.18× |

batch1のU-NetとSDXL-likeの差は−0.16%で、各測定内のばらつき以下。
SDXL-likeによる高速化を示す値ではない。batch4の追加費用は約1.14%。
主4構成の学習IQR/中央値は0.37〜1.15%で、短時間の各cellを独立processで1回ずつ
実行している。数%の差を別の解像度・GPU・attention backendへ一般化しない。

### 推論1 CFG step

条件付き・無条件の逐次2 forwardとCFG合成を含む。VAE decodeを含まない。

| 構成 | batch1 秒/step | batch1 VRAM | batch4 秒/step | batch4 VRAM | batch4速度 /original |
|---|---:|---:|---:|---:|---:|
| original | 0.740 | 4.19 | 3.495 | 4.98 | 1.00× |
| VAE swap（ND保持） | 0.759 | 4.22 | 3.414 | 5.07 | 1.02× |
| VAE swap＋U-Net | 0.248 | 4.29 | 1.086 | 5.38 | 3.22× |
| VAE swap＋U-Net＋SDXL-like | 0.250 | 4.30 | 1.102 | 5.39 | 3.17× |

SDXL-like追加によるstep時間増はbatch1で約1.11%、batch4で約1.49%。
推論IQR/中央値は主4構成で0.73〜1.99%。前後のfine blockは残り、fine/coarse
residualやskipの保持も加わるため、推論のpeak VRAMもU-Net化で減っていない。

### CUDA allocatorの予約量

以下は同じcellのpeak reserved。CUDA context、VAE・TE本体、他processの使用量は
別で、`nvidia-smi`に表示されるカード全体の使用量とも異なる。

| 構成 | 学習batch1 GiB | 学習batch4 GiB | 推論batch1 GiB | 推論batch4 GiB |
|---|---:|---:|---:|---:|
| original | 20.88 | 24.99 | 4.36 | 5.53 |
| VAE swap（ND保持） | 21.24 | 25.72 | 4.38 | 5.67 |
| VAE swap＋U-Net | 21.28 | 26.23 | 4.54 | 6.30 |
| VAE swap＋U-Net＋SDXL-like | 21.38 | 26.64 | 4.55 | 6.31 |

### 参考：以前のN非保持swap

現行の既定とは分け、同じv2 checkpointからparent liftを外し、全28 blockを
N1288で実行した。外部latentは同じ64×56×92、D2048。parameter数は2,092,403,728。

| batch | 学習 秒/iter | 学習allocated GiB | 学習reserved GiB | 推論 秒/CFG step | 推論allocated GiB | 推論reserved GiB |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.527 | 19.75 | 20.16 | 0.166 | 4.00 | 4.06 |
| 4 | 1.784 | 21.57 | 22.23 | 0.692 | 4.22 | 4.42 |

この構成はfine blockもなくすため、現行U-Netよりさらに軽い。ただしoriginalの
Nを保持する設計ではない。この速度差から品質の優劣は判断できない。

## 構造から予測される差

ND保持swapではbackboneのN・D・block数を維持するため、VAEを替えるだけでは
backboneの計算量を削減しない。VAE本体のencode/decodeコスト差は今回の範囲外。
1472×896では外部latentの要素数も、originalの16×112×184とswapの64×56×92で等しい。

U-Net化すると28 block中24 blockがN/4になる。blockのtoken数の総和はoriginalの
35.7%、N²の総和は19.6%になる。ただし、これらはtokenに比例する演算と画像self
attentionの主要項の目安であり、実時間の比ではない。条件付け、入出力変換、
checkpoint再計算、optimizerなども実行時間に含まれる。

SDXL-likeは同じtoken配分に、rank64の学習可能down/up、局所convolution7箇所、
圧縮skip7本を加える。追加parameterは4,392,960で、約2.09Bのbackboneに対し
約0.21%。parameter比が小さくても追加kernelとactivationの費用は発生する。

Full FTではNを減らしてもweight・gradient・Adam stateはほぼ減らない。FP32
weight＋FP32 gradient＋8bitの一次・二次momentで、大きなparameterには概ね
10 byte/parameterが必要になる。約2.09Bならこの部分だけで約19.5GiBになる。
さらに前後のfine blockも残るため、VRAM削減率は速度改善率と一致しない。
実測でもND保持swapとU-Netの学習peak allocatedの差はbatch4で約0.005GiBだけだった。
このcheckpointing条件では、主に演算時間を減らす変更と捉えるのが適切。

## 再現

`examples/anima_swap_structure_benchmark.py`に元Anima checkpoint、保存済みv2
swap checkpoint、TE条件cache、監査出力先を指定し、`--execute`で実行する。
指定しなければ引数表示のみ。processごとの測定値・raw timing・logは
`outputs/audits/anima_structure_performance_20261017/fp32_master/`に保存する。
同じ親directory内の精度未統一の予備測定は、この報告の表に含めない。

```powershell
.\venv\Scripts\python.exe examples/anima_swap_structure_benchmark.py `
  --original <native-Anima-checkpoint> `
  --swap <v2-swap-checkpoint> `
  --conditioning outputs/audits/native_parent_grid_20261017/anima_final/inputs.pt `
  --output outputs/audits/anima_structure_performance_20261017/fp32_master `
  --execute
```

実装基準commitは`25f697dc`。測定helperは構文checkと実importを確認し、実GPU上で
各構成のnative latent shape、28 blockのN配分、全parameterのdtype、有限な
出力/loss、Full FTのgradient coverageを検査している。

全10 cellが正常終了した。保存済み測定データ（非公開証跡）
には各cellのraw timing、中央値・四分位、CUDA段階別時間、allocated/reservedの
byte数、実parameter数・dtype・gradient coverageを保存した。元checkpointや
run設定は変更していない。測定helperも各子processの終了後に終了している。

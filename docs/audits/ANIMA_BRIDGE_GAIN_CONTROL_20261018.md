# Anima VAE swap：出力bridgeの増幅仮説の対照

2026-10-18開始。**静的測定と凍結モデルの誤差分解は完了し、ゲイン制限後の1000更新は測定中。**

元16chをtarget64chへ写す係数の大きさは再現できた。
ただし、1画像学習後のsigma=.25では、4倍以上の方向へ含まれる誤差は5.70%、
元16chの全出力空間へ含まれる誤差も22.63%だった。
現時点で「誤差の大半が大ゲイン方向へ集中する」という説明は支持されない。
これはbridge全体の最適化の難しさや、他の教師・時刻での影響まで否定する結果ではない。

## 実装上の経路

現在の出力は、元16chのhead出力を`u_old`、追加64chを`u_pass`として、

`v_hat = B_old*u_old + B_pass*u_pass - b + R*noise_estimate(x_t,sigma)`。

`B_old`、`B_pass`、biasは現在の学習対象の3x3 output bridge。
一方、`R = I - B_captured*W_white`は較正時に保存した係数である。
`GaussianNoiseAlignment.residual`は`white`と`outgoing`を使い、
現在のinput bridgeとの積を使う処理ではない。
noise estimateは`x_t`だけを使う固定Wiener priorで、実際の教師noiseを渡していない。

大きな信号同士が相殺することは可能だが、各信号のnormをそのまま誤差の原因割合へ
換算しない。誤差との内積の符号、最終予測との閉包、targetとの関係を併記する。

## 重みからの再測定

run184の133852-stepをCPUで測定した。周波数の単位はcycles／target latent cell。
3x3 cross-correlationの応答を、実際の畳み込みによるsin／cos入力でも独立照合した。
表は周期境界を仮定した内部の応答であり、有限画像のzero-padding境界とは区別する。

| 周波数(y,x) | B_old最大／最小 | B_pass最大 | input元16ch最大 | 実装R最大 |
|---|---:|---:|---:|---:|
| (0,0) | 15.2173／.38534 | 1.18968 | .85115 | 15.1323 |
| (.25,0) | 9.34516／.81158 | 1.11502 | .82962 | 9.24846 |
| (.5,0) | 10.2339／.61539 | 1.05698 | 1.18117 | 10.2209 |
| (0,.5) | 12.4914／.55853 | 1.04784 | 1.19287 | 12.5497 |
| (.5,.5) | 6.48802／.57441 | 1.04292 | .83589 | 6.52863 |

提示されたRの2.19／2.90／3.34倍は、実装どおりの上記の式では再現できなかった。
元の計算scriptは提供されていないため、その値の計算式を確定したとはしない。

DCでの元16ch部分の条件数は39.49。一方、追加64chを含む全80ch→64chの
特異値は15.2503／.97229、条件数15.68である。部分経路の条件数40を、
全bridgeのrank欠落や表現不能の証拠としては扱わない。

target latent cellは16pxなので、.5 cycle/cellの完全な周期は2cell＝32px。
patch2のtoken間隔も32pxである。セル単位の変化、完全な模様周期、decoderを通した
RGB上のartifactサイズを同じものとはしない。

### 重みの変化

| checkpoint | 元16ch列のFrobenius norm | 較正時のoutgoingからの相対tensor変化 |
|---|---:|---:|
| 102624 | 12.691569 | .6573% |
| 129000 | 12.690894 | .7116% |
| 133852 | 12.690815 | .7205% |

normはほぼ一定だが、tensor自体が固定という意味ではない。
bridgeはFull FTのoptimizer groupへ含まれる。
較正の`ridge=1e-2`は、共分散Gramの平均対角値を掛けたpenaltyである。
数値だけから正則化が弱すぎると確定せず、再較正による信号保持とのtradeoffが必要になる。

## 凍結した実予測の誤差分解

完了済みの[FP32対照](ANIMA_FP32_TRAINING_CONTROL_20261018.md)の
129000-step＋1000更新の重みを使用した。133852-stepそのもののGPU推定とは区別する。
Anima flat ssDiT28、patch2、N1024／D2048、Qwen2.1 VAE64ch／16x、
native state`[1,64,1,64,64]`。U-Net／SDXL-like／refinerなし。
教師・context・評価noise4本は保存値を再利用し、FP32 DiT／state／time、TF32なし。
noisy teacher stateからの1 forwardであり、純T2Iの評価ではない。

元16ch寄与／追加64ch寄与／固定R寄与／biasの和は、実モデルの予測と
MSE1.12–4.64e-13で一致した。既存のFP32推論対照の4noise平均MSEも再現した。

誤差のFFTを`B_old(f)`の左特異vectorへ射影した。
Hann windowの主集計とwindowなしの感度確認を保存する。
Hannはzero-padding境界の影響を抑えるが、有限境界の作用を完全に対角化するものではない。

| sigma | velocity MSE | gain>=4方向の誤差割合 | 同じ周波数powerの等方的な目安 | 目安に対する倍率 |
|---:|---:|---:|---:|---:|
| .0625 | .877752 | 4.47% | 約3.64% | 1.23 |
| .25 | .330924 | 5.70% | 4.75% | 1.20 |
| .5 | .109311 | 5.86% | 約5.57% | 1.05 |
| .95 | .073645 | 13.51% | 約5.56% | 2.43 |

sigma=.25では、gain>=2方向は13.40%（等方目安13.86%）、元16chの全方向は
22.63%（目安25%）だった。教師velocity自身のgain>=4への割合は20.48%で、
その方向は誤差だけを通す方向ではなく、必要な信号にも使われている。
各比率は4noiseごとの比率の平均であり、統計的な信頼区間ではない。

sigma=.25の周波数別の誤差割合は、低域r<.125が13.33%、中域.125–.25が27.78%、
高域r>=.25が58.89%。周波数点の割合はそれぞれ4.71%／14.65%／80.64%なので、
点数当たりの密度は全体平均の2.83／1.90／.73倍だった。
高域の割合が大きいというだけで、誤差がセル単位の高域へ集中するとしない。

### 経路の大きさと誤差との関係

sigma=.25、windowなし、4noise平均。cosineは信号と最終errorの角度。
因果的な誤差寄与率や、元16chの真の予測誤差を直接測った値ではない。

| 寄与信号 | RMS | errorとのcosine |
|---|---:|---:|
| 元16ch | 1.50854 | .04339 |
| 追加64ch | .94001 | -.00247 |
| 固定R | 1.14093 | -.15219 |
| bias | .93759 | -.01324 |

元16ch寄与だけを後から1/8にすると、MSEは.330924→2.007362へ悪化した。
教師を使って最適なscalarを事後に求めても、元16chの係数は平均.98346、
MSEは.330298（約.19%減）にとどまった。
このoracle scalarは診断専用であり、生成や学習の入力に教師情報を使う提案ではない。

## 座標の負の対照と、学習する介入

`B_old`を1/8、対応するheadの元16ch出力を8倍にすると、合成した関数は変わらない。
実GPUの6sigmaの初期予測latentはbit一致した。
従って、bridge単独のgain15という数値は内部座標の取り方にも依存し、
それだけでネットワーク全体の予測誤差の増幅を証明しない。

主学習対照はheadの補償を行わず、`B_old`だけを1/8にする。
入力bridge・R・VAE・その他の重みは同じ開始元に保つ。
畳み込みの作用素normは各kernel offsetのmatrix normの和以下なので、
その上界を各更新後に3以下へ射影する。初期上界は22.90054→2.86257。
noise残差Rのgainは変更しない。

1000更新、FP32重み／FP32学習、AdamW8bit、同じteacher／context／noise列／sigma列、
body・bridge LR7.5e-7、fresh IO7.5e-6、adapter2e-7、warmup200、clip8＋global1。
既存FP32の1000更新が比較列。初期関数が異なるため、初期と追加学習後を併記し、
介入の結果をgainだけの単独因果効果として扱わない。

**この学習対照の結果は測定完了後に追記する。**

## 停止・保存と証跡

独立probeへ`pause.request.json`を使う協調停止を追加した。
更新完了後に要求を読み、モデル・optimizer・scaler・generator・RNG・clip統計を保存してから
評価と正常終了へ進む。中間保存は300更新間隔。manifestは両ファイルとchecksumが
そろってからatomicに更新し、保存失敗時はモデルを保持して学習を停止し、retry要求を待つ。

CPU回帰6件で、保存後の次のAdam更新の一致、乱数の復元、途中書込失敗時の
前manifestの保持、停止判定、head相反scale、周波数応答と実Rを確認した。
実GPUでも2更新予定を1更新で正常停止し、保存したoptimizer・RNG・clip統計を
CPUから再読込できた。完成した1000更新試験と、この1更新preflightを混同しない。

再現コードは`examples/anima_bridge_gain_probe.py`、`anima_bridge_gain_report.py`、
`anima_probe_control.py`と既存の`anima_one_image_overfit_probe.py`。
private証跡は`outputs/audits/anima_bridge_gain_20261018/`。
`static/`は重みの測定、`learned_fp32/`は実予測の分解、
`pause_gain_preflight/`は停止検証、`cap3_training/`は主学習対照。
重みと完全な再開用stateはprivate reportのmanifestが参照する。
教師・再構成・生成matrix・raw latent・weightsはGitへ含めない。

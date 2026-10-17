# 可逆codec座標による初期化の実験

2026-10-17。**未受入、production未接続**。
元Anima base＋元VAEの構図・細部を、新規Qwen2.1 VAE swap・U-Net・SDXL-likeまで保つ
目標のうち、まずswap単体のcodec境界と拡散経路を分離して測る。
run 184の設定・weightは変更しない。既存latent refinerは使わない。

## 座標とvector field

元VAEは16ch/8x、交換先は64ch/16xで、同じ物理canvasの総latent要素数は等しい。
元latentをpixel-unshuffle(2)で64ch/16xへ可逆にまとめる。
1472×896では外部`B×64×1×56×92`、本体入力は`B×16×1×112×184`。
元のpatch2と全28 blockを使い、独立なN5152・D2048を維持する。親tokenの複製ではない。

source packed stateをu、target stateをxとし、`x=F_sigma(u)`を学習可能な可逆写像とする。
最初の候補は8段のaffine coupling、幅128、2,067,072 parameter。
固定直交行列Rとgate`g=(1-sigma)^2`を使うため、`F_1(u)=R u`で、
noise端のclock driftは0。Gaussianの初期分布を保持する。

```text
u = inverse_F_sigma(x)
v_source = native_Anima(unpack(u), sigma, text)
v_target = J_F(u, sigma) pack(v_source) + partial_sigma_F(u, sigma)
```

velocityには同じ写像の接線を使う。入力・出力を別々に回帰する経路とは異なる。
固定したx/sigmaでは接線変換がvelocityに対してaffineなので、CFGと可換になる。
runtimeは現在のtarget x_t・sigma・textだけを受ける。教師clean/noiseや画像を渡さない。
校正時にだけ元VAE decoder・target VAE encoderを使う。

実験のEulerは現在のtarget stateとvelocityを逆変換し、source側でEuler更新してから
次sigmaのtarget座標へ戻す。各stepで保持・再入力するstateはtargetのnative形式。
標準のtarget-coordinate Eulerと有限stepで同じという意味ではない。
samplerの変更なしで同じ出力を保証するものとして扱わない。

通常学習のラベルはtarget VAEの`noise-clean`をそのまま使う。
初期の変換fieldがtargetの直線RF noisingに対して最適だとは主張しない。
sourceの直線軌道をF_sigmaで写した曲線のpriorであり、初期損失は0にならない。
実学習後の画質・安定性と、production sample経路は別途検証が必要である。

## Codec校正

既存48画像cacheをfit24・validation8・test16に分け、
ラベルを`targetE(sourceD(source_latent))`として、元codecが表したRGBに対応させた。
元の画像を直接target encodeしたラベルとは区別する。
sourceの未表現情報を回帰させることを、この保持試験の目的にしない。

追加256ペアはfit24だけから作り、native source latentの回転・flip・blend・gain・
小さなnoiseを加えた後、両codecでラベルを新しく計算した。
validation/test画像と生成評価promptの画像を校正へ加えていない。
validation損失でcheckpointを選び、testは選択後に評価する。

| 境界変換のみ | 人物PSNR / SSIM | 風景PSNR / SSIM |
|---|---:|---:|
| fit24、latent損失、3000更新 | 28.01 dB / 0.89466 | 19.79 dB / 0.62095 |
| fit24＋拡張256、latent損失、10000更新 | 30.55 dB / 0.92061 | 22.45 dB / 0.63202 |
| 上記＋固定decoderのRGB/edge損失、300更新 | 31.23 dB / 0.93084 | 23.69 dB / 0.66938 |
| 幅256/12段、fit24＋拡張256、latent損失10000更新 | 30.31 dB / 0.93555 | 23.78 dB / 0.69073 |
| 幅256/12段へ風景を追加、latent損失5000更新 | 31.00 dB / 0.93860 | 23.98 dB / 0.70613 |
| 風景追加後にRGB/edge損失300更新 | 32.63 dB / 0.95019 | 25.77 dB / 0.73314 |
| 正確なtarget E/D再構成control | 48.48 dB / 0.99404 | 35.59 dB / 0.96197 |

上表は元Animaの生成済みclean latentをF_0へ渡した境界試験で、swap生成の結果ではない。
追加ペアありの選択stepは5700。独立test16のlatent MSEは0.27185、
説明分散0.74564、F_0の往復MSEは約5.94e-13。
可逆性の精度とcodec間の対応精度は別であり、**細部保持の条件は未達**。

RGB校正は`RGB MSE + .25 edge MSE + .001 latent MSE`を使う。
fit24＋同じ拡張256に限定し、validation8の損失で300 stepを選択した。
validation RGB MSEは0.03854→0.03192、latent MSEは0.28779→0.41431。
test16のRGB MSEは0.04702（RGBを[-1,1]で比較）だった。
生成済みlatentでの境界画質は改善したが、target E/D controlとの差は依然大きい。

幅256/12段は9,739,136 parameter。同じ校正データでは容量を増やしても受入に届かなかった。
fit24のcaptionではscenery/landscapeタグ0件、monochromeが5件だったため、
datasetのcaptionからgeneral・カラー・風景の追加候補を選んだ。
元48画像のartistと重複しない39 artistの39画像を、27fit/6validation/6testに分離した。
元cacheと合わせてfit51/validation14/test22とし、全て512pxの両codecで計測した。
風景追加のlatent校正は幅256/12段の既存実験重みから継続し、validationで500 stepを選択した。
この継続はcodec変換器だけであり、元Anima本体や102624-stepの学習済みswapを使うものではない。
画像・latentとsplitは`flow_balanced/paired.pt`、結果は`flow_balanced_fit/`に保存した。
追加RGB校正ではvalidation RGB MSEが0.02598→0.02048、
test22のRGB MSEは0.03224（[-1,1]）となった。
結果は`flow_balanced_rgb/`。これも境界変換のみの測定であり、受入条件には未達。
元DiTの生成latentとencoder由来latentの分布差、512px校正から実生成解像度への汎化は
まだ切り分けが必要であり、元DiTから独立したprompt/seedで校正用生成データを作る候補を残す。

## 実生成による経路の切り分け

`examples/anima_codec_flow_probe.py`で2 prompt、Euler40、CFG3.5、shift3、1472×896を測定した。
FP32 state・変換・CFG・更新、BF16の元DiTを使い、全28 blockのN5152をhookで確認した。
この最初の測定はcached target noiseから逆変換したsource noiseを対照にする。
過去gridのsource-shape RNG seedを直接使う対照とは区別する。
scriptの`--noise-reference target`で再現できる。
以後の既定source指定では元native shapeのseedからnoiseを生成し、F_1でtargetへ写す。

| 40-step後 | 人物PSNR / SSIM | 風景PSNR / SSIM |
|---|---:|---:|
| 内部sourceを元VAEでdecode | 45.72 dB / 0.99625 | 36.79 dB / 0.98641 |
| 実際のtarget stateをQwen VAEでdecode | 30.66 dB / 0.90862 | 22.64 dB / 0.69313 |

source final latent MSEは人物0.00013624、風景0.00023268。
主な残差をF_0のcodec対応側へ分けられたが、最終生成の保持条件は満たさない。
この測定をU-Net化の合格として扱わない。

RGB校正後はsource native-shapeのseedを固定して再生成した。
人物の元Anima対照は`stage_matrix/base_portrait_original.png`とRGB完全一致した。
内部sourceを元VAEでdecodeしたPSNR/SSIMは人物35.51 dB/0.99094、風景34.95 dB/0.97811。
実際のQwen decodeは29.00 dB/0.91248、23.31 dB/0.69032で、未受入。
異なるnoise対照を使った前表との数値の差を、RGB校正の改善量とは解釈しない。
両測定ともBF16の本体へ毎step再入力するため、内部経路もbyte一致ではない。

実際のtarget VAEのcleanから`x_t=.5 clean+.5 noise`を作り、
64chの直接`noise-clean`損失を元DiT経由で変換へbackwardした。
全parameterのgradientがfiniteで、normは0.0827〜1.7580、損失は2.84703。
gradient試験では本体を凍結し、optimizer更新はしていない。

CPUの6件は往復、noise端、有限差分による接線、CFG、Euler軌道、gradientを検証する。
これらの数学的テストを画像品質の受入には使わない。

## 残る受入条件

- F_0の境界誤差を元VAEの細部が保たれるまで減らす。固定target decoderのRGB・edge損失を比較する。
- 元source noiseを固定した生成対照、独立prompt、実学習後sampleで確認する。
- 独立tokenのU-Net縮小を別途校正し、SDXL-like追加後も検証する。
  初期から中央blockを縮小し、元の全fine teacherを並列実行して保持したことにはしない。
- 保存復元、native codec形状、直接target損失、sampling、分割境界をproduction経路で検証する。
  それまでは既定・run 184へ適用せず、学習再開の条件を満たしたとは扱わない。

実験coreは`backend/core/experiments/vae_flow_transport.py`。
各校正・生成scriptと`outputs/audits/run184_fresh_blur_20261017/flow_*`にデータを保存する。
この等payloadの画像実験を、異なるpayload・時空間codec・他architectureへ無検証で一般化しない。

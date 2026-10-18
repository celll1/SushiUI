# Anima VAE swap後の細部精度：静的・理論的検討

2026-10-18。[調査整理](ANIMA_VAE_SWAP_DETAIL_FINDINGS_20261018.md)（c9287369）を前提に、
run184のコードを静的に読み、細部が学習で回復しない理由を数学的に検討した。
実施した測定はcheckpointの重みのCPU読取りだけで、GPU・学習・生成・VAE encodeは行っていない。
1枚過学習検査は別作業で並行しており、本書はその結果を含まない。

## 1. 結論

二つの機序が重なっている可能性が高いと判断する。

1. **構造上の上限**：本体DiTは1024画像を、元Animaの512px画像と同じ内容の意味と
   位置座標で受け取る。1 tokenは32px相当で、1画素あたりの`N×D`は元の1/4になる。
2. **最適化の定常化**：LR7.5e-7・batch4の一定条件で、中間blockは方向性のある更新を
   ほぼ失い、baseから2–3%の近傍で定常分布に入っている。

bridge・Wiener noise推定・出力headは、表現可能な関数を制限しない（§2）。
どちらの機序が支配的かは静的には決まらず、§7の対照で切り分ける。

## 2. bridgeは表現範囲を制限しない

固定sigmaで、run184の次の各段は`x_t`のaffine写像である。

| 段 | 形 | 実装 |
|---|---|---|
| 入力bridge | 3×3 conv＋`(1-sigma)`倍のclean bias | `SpatialLatentBridge.flow_state` |
| 入力noise補正 | `sigma(W ε̂ - A ε̂)`を元16chへ加算 | `_correct_input_noise` |
| noise推定 | `ε̂ = F_sigma(x_t - (1-sigma) mean)`、FFT上のgain `sigma/((1-sigma)^2 P + sigma^2)` | `RadialNoisePrior.estimate` |
| 出力残差 | `R ε̂`をvelocityへ加算 | `flow_velocity` |

したがってモデル全体は次の形に書ける。

```text
v_hat = Head(Body(E L_sigma x_t + c_sigma, sigma, text)) + K_sigma x_t + d_sigma
```

`E`はpatch埋め込み、`L_sigma`は入力側のaffine部分の線形項である。
入力bridgeのpassthrough対角は実測1.000（min .997）で、`L_sigma`は情報を落とさない。
系は「64ch／16x latentをpatch2で読むAnima本体」に、affineな埋め込みとheadを付けたものと同値である。
bridgeが影響し得るのは条件数・学習速度であり、関数クラスではない。
これは[正規化head容量検査](ANIMA_NORMALIZED_HEAD_CAPACITY_20261018.md)のORACLE結果と整合する。

`K_sigma x_t = R F_sigma x_t`はガウス事前分布での最適推定を与える固定項である。
DiTはそれを超える非ガウス成分を学ぶ分解になっており、それ自体を細部劣化の原因とする根拠はない。

## 3. コードから確定する初期状態

- 校正は、元VAE側に**縦横1/2へ縮小した教師画像**をencodeさせる
  （`calibration_source_side`：`side // new_scale * old_scale`、
  [latent_adapter.py](../../backend/core/models/components/latent_adapter.py)）。
  内部の元16chは「半解像度画像の元latent」に対応する。
- RoPEはtoken番号で決まり、`rope_*_extrapolation_ratio`はswapで変わらない
  （[config.py](../../backend/core/models/anima/config.py)）。
  1024画像の32×32 tokenは、元Animaの512px画像と同じ位置符号を受ける。
- run184はv2宣言で、`seed_passthrough_input`はv3だけに作用する
  （[latent_io.py](../../backend/core/models/components/latent_io.py)）。
  64ch passthroughの入力列・出力行は、`resize_latent_io`のゼロ初期化から始まった。

step 0では、本体が担うのは半解像度の内容だけである。
元16chで表せない補空間の予測は、固定Wiener残差だけで作られる。
これはガウス事前分布での最適velocityなので、生成されるのは「radial spectrumだけが正しい、
内容と無相関の定常テクスチャ」になる。
新規swapがN・D保持の有無によらず最初からぼけ・粒状感を持つことは、この初期状態で説明できる。
token展開構成も、親hiddenを複製するため同じ半解像度の事前知識から出発する。

元解像度で512から1024に当たる最細のoctaveには、本体の事前学習の対応物がない。
この帯域はpassthrough経路から新たに学ぶ必要がある。

## 4. 重みの測定

入力ファイル（SHA256）：

| 役割 | ファイル | SHA256 |
|---|---|---|
| base | `<PRIVATE_PATH>` | `bd43b7cf…a006e` |
| early | run184 `backup/…_step_102624.safetensors` | `4662afd2…f82b8b` |
| late | run184 `…_step_131695.safetensors`（latest、後に回転される） | `485ac2dd…d3c620` |

再現：`examples/anima_swap_weight_dynamics_probe.py BASE EARLY LATE`（CPU、lazy読取り）。
設定はrun184のconfig：AdamW8bit、body LR7.5e-7、`vae_swap_io_lr_factor` 10（IO 7.5e-6）、
`vae_swap_bridge_lr_factor` 1、batch4、GAS1、weight decay .01、constant LR。
調査整理§3の「bridge LR factor1」はbridgeの値で、IO列・行は10倍である。

### 4.1 新規IOはゼロから抜けているが、読取りgainは偏っている

| 測定 | early | late |
|---|---:|---:|
| 入力列ノルム／ch：元16ch | 1.2130 | 1.2118 |
| 入力列ノルム／ch：passthrough | .6606 | .7357 |
| 出力行ノルム／ch：元16ch | .4942 | .4938 |
| 出力行ノルム／ch：passthrough | .4834 | .5041 |

「ゼロ初期化のIOが育たない」という仮説は否定される。
passthrough入力の特異値はtop 1.36に対し中央値.091で、MP分布型の雑音ではなく構造を持つ。

入力bridgeのDC応答とpatch埋め込みを合成した、target 256方向（64ch×4 phase）の実効gain：

| | 次元 | top | 中央値 | 最小 | top比10%未満 | top比5%未満 |
|---|---:|---:|---:|---:|---:|---:|
| base x_embedder | 64 | 1.840 | .410 | .328 | 0 | 0 |
| run184 early | 256 | 1.569 | .117 | .0335 | 59.4% | 33.6% |
| run184 late | 256 | 1.623 | .135 | .0367 | 55.9% | 28.5% |

baseは全方向をtopの18%以上で読むが、swap後は約3割の方向をtopの5%未満で読む。
DC応答のみで、3×3 convの空間周波数依存は含まない。

### 4.2 中間blockは定常状態にある

`d = early - base`、`e = late - early`とする。
方向性のある移動なら`cos(d, e)`は1に近い。
平均0のランダムウォークなら`cos ≈ 0`、`|e|/|d| ≈ sqrt(29071/102624) = .532`となる。

| 群 | base比の移動量（late） | cos(d, e) | \|e\|/\|d\| |
|---|---:|---:|---:|
| blk00-06 self_attn／mlp | .046／.051 | .24／.30 | .30／.27 |
| blk07-13 self_attn／cross_attn／mlp | .028／.026／.027 | .08／.02／.12 | .38／.43／.36 |
| blk14-20 self_attn／cross_attn／mlp | .029／.023／.029 | .09／.06／.14 | .36／.40／.33 |
| blk21-27 self_attn／mlp | .052／.049 | .40／.47 | .22／.21 |
| adaLN modulation（全段） | .004–.028 | .07–.67 | .15–.44 |
| final_layer | .101 | .60 | .18 |
| passthrough入力／出力 | — | .46／.29 | .21／.13 |

中間blockのattention／MLPは`cos`が.02–.14で、増分はほぼ既存の変位と直交する。
`|e|/|d|`も純ランダムウォークの.532より小さく、一定LRでの定常分布と整合する。
両端block・adaLN・新規IOは、まだ一定方向へ動いている。

### 4.3 target latentの空間スペクトル

校正済み`noise_prior.power`から、1024px（64×64 latent）格子で計算した。

- 0.25 cycles/cellを超える成分の分散割合：6.4%
- 各スペクトル要素の臨界sigma（`(1-sigma)^2 P = sigma^2`）：10%点.141、中央値.220、90%点.478

channelごとの空間スペクトルは急峻に減衰する。
「target latentが白色に近く拡散しにくい」という説明は、channel単位の空間スペクトルからは支持されない。
channel間の共分散はpriorに含まれず、§5.3の検討には別測定が要る。

## 5. 回復しない理由の数学的検討

### 5.1 token間隔による上限（R2）

1画素あたりのMLP演算は元の1/4、self-attentionの対数は1/16になる。
遠景人物の顔は2×2 token程度となり、目などの構造はtoken内部に収まる。
token内部の空間構造は、token単位のMLPと線形headだけで作る必要がある。

DiT（Peebles & Xie, 2023）のpatch sizeの比較では、同じモデル・同じstep数でpatchを大きくすると
FIDが大きく悪化し、その差は学習を続けても閉じていない。
本件の「小さい物体ほど劣化する」症状の分布とも整合する。
これは学習量では超えにくい上限であり、step追加で解消するという予測は立たない。

### 5.2 一定LRでの定常化（R3）

一定LRのAdamは、LRと勾配雑音に応じた幅の定常分布へ落ち着く。
§4.2の中間blockはその状態にあり、baseから2–3%の近傍を離れていない。
「1 token＝32pxで1024の意味を処理する」ための大きな組み替えが中間blockに必要なら、
同じLR・batchでstepを増やしても到達しない。

### 5.3 低分散方向の学習遅延と画像感度（R1、仮説）

線形化したモデルの勾配法では、入力共分散の固有値λの方向の誤差は`(1 - eta λ)^t`で減る。
64ch latentはchannelごとに正規化されているが、channel間には相関がある。
Adamの対角前処理はparameter座標で働き、この相関の固有基底へは回転しない。
このため、分散の小さいpayload方向ほど学習が遅れる。

画像誤差はdecoderのJacobian `J`を通して`‖J u‖^2`で効くが、latent MSEは全方向を同じ重みで扱う。
「latent分散が小さくdecoder gainが大きい方向」があれば、学習の遅さとlossでの軽視が重なる。
§4.1の偏ったgainと整合するが、弱い方向が細部の方向と一致するかは未測定である。

## 6. 解決策の候補

| 候補 | 対象 | 数学的根拠 | 注意 |
|---|---|---|---|
| S1：token間隔を16pxへ戻す | R2 | 1画素あたりの`N×D`を元に戻す | 現在のtoken展開は半解像度の事前知識を複製するだけで、子固有の経路はゼロから学ぶ。本体が元解像度の意味を受け取る初期化（1 cellあたり64次元同士の対応）が要るが、校正だけの元格子初期化はt2iが破綻した記録があり、学習込みで検討する |
| S2a：token payloadの白色化 | R1 | 校正latentの共分散から作る固定の可逆affine `Σ^{-1/2}`。§2より関数クラスは不変で、各方向の学習速度だけを揃える | 共分散の測定が前提 |
| S2b：decoder計量でのloss | R1 | 固定正定値`M ≈ E[JᵀJ]`で`‖v_hat - v‖_M^2`。任意の固定正定値Mで最適解は`E[v|x]`のまま変わらず、有限容量での誤差の優先度だけを変える | `M`はdecoderのJVPで一度だけ校正する |
| S3：本体の学習信号を増やす | R3 | 実効batchをk倍で勾配SNRは`sqrt(k)`倍。LR増加・減衰で定常分布の位置と幅を変える | 本体LRの適正値は未検証 |

## 7. 未判定事項と、1枚過学習検査への提案

R2とR3は、1枚過学習で次の3条件を揃えると切り分けられる。

| 条件 | 期待される差 |
|---|---|
| 低N、LR×1 | 基準 |
| 低N、本体LR×10 | R3が支配的なら細部誤差が下がる |
| 16px間隔（token展開） | R2が支配的なら細部誤差が下がる |

各条件で§4.1の実効gain分布と§4.2の中間block `cos`の推移も記録する。

R1には次の測定が要る（VAE encode／decodeのためGPUを使う）：

- target token payload（256次元）の共分散固有値分布と、§4.1の弱い方向との重なり
- 各固有方向のdecoder gain `‖J u‖`

本書は機序の候補と判定方法を示すもので、原因を特定したものではない。

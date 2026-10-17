# Anima新規swapのボケと比較条件の監査

2026-10-17。run 184を元Anima baseから新規初期化した後のsampleを対象とする。
達成条件は**元Anima base＋元VAEの細部を保持すること**。
102624-step学習済みswapを変形して出力を保つ検証とは区別する。
runは54 stepで正常停止し、weight・optimizer・stateを保存した。

## 過去の成功画像の出所

`outputs/audits/parent_hybrid_20261017/comparison.png`はrun 184の
102624-step checkpointを使う。元baseを指定する`companion_model`は
不足componentの補完元であり、比較するDiTを元baseへ戻す指定ではない。
学習済みbridge、DiT、head、K128 local latent refinerを引き継いでいる。

左右はそのcheckpointをparent U-Net化した構成と、そこへゼロ出力で
SDXL-like moduleを追加した構成。両画像のbyte一致を確認した。
[当時の受入条件](../decisions/SDXL_LIKE_PARENT_UNET.md)にも学習済み重み・refinerを明記している。
ただし、画像の見出しにはcheckpointとrefinerの出所が欠けていたため、生成scriptに追記した。

親tokenの4子への複製、親RoPE、ゼロのfine入力・phaseによる変換は
既存関数を保つ。細部が新たに復活したことや、新規codecへの無学習移植を示さない。
この比較だけでは元baseからの新規swap開始を受け入れられない。

## 新規runの経路を分けた比較

`examples/anima_swap_transport_blur_probe.py`で保存済み54-stepの
本体・IO・bridgeを共通にし、追加したlift・U-Net・SDXL-likeを切り分けた。
**正確な0-step重みの再現ではない。** refinerは全armでoff。
1472×896、runの実prompt、seed611809507、Euler40、CFG3.5、shift3、SDPA。
FP32 weight、BF16 autocast生成、FP32 state・CFG・Euler更新を使う。

全swap armはQwen2.1 VAE64ch/16xでencode/decodeする。
元Anima controlは元VAE16ch/8xを使う。
FはN5152、CはN1288で、Dは全て2048。

| 構成 | 28C swap単体に対するPSNR / SSIM |
|---|---:|
| ゼロ初期化のND保持、28F | 45.76 dB / 0.99759 |
| ゼロ初期化のparent U-Net、2F/24C/2F | 44.03 dB / 0.99669 |
| 同U-Net＋ゼロ初期化SDXL-like | 44.03 dB / 0.99669 |
| 保存済み54-step hybrid | 41.84 dB / 0.99529 |

ゼロ初期化SDXL-likeの有無では最終latent・RGBが一致する。
FP32 predictionのND保持と28Cとの差はMSE約1.4e-12〜9.2e-12。
生成での差は主にBF16の形状・還元順序の差を含む。
swap単体から既にボケと粒状感があり、構造変換の出力保持と新規swapの画質は別である。

元VAE controlとtarget VAEではnoiseの格子・座標が異なる。
同じ整数seedだけを根拠にpixel対応のPSNRを画質比較として使わない。

## 初期codec変換の制約

現v2はsource16chをtarget64chと同じ格子へ校正する。
target側1024pxに対してsource側512pxをencodeするため、元Animaが
1024pxで使うsource latentの独立な4位置をそのまま引き継ぐ初期化ではない。
parent liftはこの既存経路を保持するため、Nを戻すだけでは失われた独立性を取り戻さない。

追加実験`examples/vae_swap_full_phase_probe.py`では、同じ512px cropを
両VAEへencodeした48画像のcacheを使用した。
元VAEの16ch/8xをpixel-unshuffleして64ch/16xへ可逆にまとめ、
元DiTへ渡す直前にpixel-shuffleする。全28 blockのN/Dと独立な位置を保持する。
校正はfit24、validation8、test16で、runtime入力はtarget現在state・sigma・textだけ。
これは実験wrapperであり、保存可能なproduction declarationの追加ではない。

| 独立16画像の3×3回帰 | MSE | 説明できた分散 |
|---|---:|---:|
| target clean→packed source clean | 0.037987 | 85.88% |
| packed source clean→target clean | 0.689425 | 34.96% |

noiseはv2のrow-orthogonal変換と現在stateからのWiener推定を使用し、
相似写像の逆・gainによる誤差増幅を避けた。
実生成では構図が近づいたが、人物・風景とも細部のボケと粒状感が残り、**未受入**。
元N/D・rank・noise共分散を満たしてもcodec変換の精度は別途必要である。

入力は同じ全phase経路のまま、既存の校正CNNをclean readoutに使う候補も比較した。
`Q^T*source_noise_hat-G(source_clean_hat)`を候補velocityとするもので、
codec間の厳密なflow同値性は主張しない。
粒状感は減ったが細線のぼやけが残り、元VAEでdecodeした内部clean推定もぼやけていた。
この候補も未受入であり、productionへ適用しない。

元Animaの生成RGBをtarget VAEで再encode/decodeするcontrolでは、
人物PSNR48.47 dB/SSIM0.99391、風景35.58 dB/0.96186で細部を保持した。
target VAEはopaque alphaを加えたRGBAをencodeし、posterior modeを使う。
これは元画像からのcodec再構成であり、swapモデルによる生成ではない。
target VAE自体に細部を表現する能力がない、という説明とは整合しない。

## 102624-step backupとの同条件比較

所有者が`backup/`へ退避した102624-step safetensorsを読み取り専用で使い、
`examples/anima_swap_trained_comparison.py`でrunの実prompt・同じnoiseから生成した。
元base controlと新規54-stepは前述の同条件audit画像を使った。
全swap armのVAE・noise・sampler・精度・解像度は共通。

| 比較 | 最終latent MSE | RGB PSNR / SSIM |
|---|---:|---:|
| 学習済み28C → ND保持＋2F/24C/2F＋SDXL-like、refiner継承 | 0.0004224 | 42.79 dB / 0.99588 |
| 上記変換後のrefiner ON → 同じ重みからrefinerだけ除去 | 0.0031808 | 29.74 dB / 0.98487 |

元Animaの鮮明な線画と比べると、102624-stepにも粒状感が残る。
今回のpromptでは新規54-stepより輪郭・髪の形状がまとまっているが、
学習履歴・refiner・captionへの適応が異なるため、画質差をND保持化の効果とは解釈しない。
上のPSNRは変換・除去による出力差であり、絶対的な画質スコアではない。

比較画像は`trained_backup/comparison.png`。
上段は元base／102624-step旧構成／そのND保持hybrid変換、
下段は新規54-stepのcoarse経路／保存済みhybrid／102624-step変換後のrefiner除去。
checkpoint、VAE、block構造、refinerの有無を各セルに表示する。

## 元VAEを維持したU-Net対照

`examples/anima_native_unet_control.py`は元Anima base＋元VAEだけを使い、
独立なfine tokenを縮小する影響を確認する。codec swap、親tokenの複製、
teacher replay、teacher fittingは使わない。
同一の対応noise・text、nearest delta復元・親角度平均のRoPEを使った。

| 元VAEでの構成 | 元の28Fに対する人物PSNR / SSIM | 風景PSNR / SSIM |
|---|---:|---:|
| 2F/24C/2F | 11.95 dB / 0.72335 | 11.01 dB / 0.47722 |
| 8F/12C/8F | 7.18 dB / 0.37095 | 5.32 dB / 0.40837 |

人物は大きくぼけ、風景も構成を失い、両方とも未受入。
2F/24C/2Fへのゼロ初期化SDXL-like追加では画像が一致するが、元28Fは復元しない。
独立なfine tokenを持つnativeモデルでは、親複製モデルの同値性を適用できない。
codec変換が改善しても、この縮小は別途校正が必要である。

## 二行三列への比較条件の整理

`examples/anima_swap_stage_matrix.py`は所有者指定の二行三列を使う。
上段は元Anima baseのoriginal／新規ND保持swap／そのU-Net化、
下段は102624-stepの保存時旧swap／ND保持化／そのU-Net化。
下段のoriginalは既にQwen VAEを使い、ND保持化でVAE自体を再交換しない。
SDXL-likeは加えず、refinerは上段off・下段K128継承で各行内を固定する。

上段は元baseの本体・headから初期化し、追加学習は0 step。
54-step checkpointは使わない。既存の一般rating校正候補から32画像を選び、
productionの初期化handlerと同じ3×3双方向校正をsource512px/target1024pxで実行する。
停止runの校正画像の選択そのものを再現するものではない。
runの実promptと過去のportrait promptを、それぞれ独立した二行三列の画像にする。

raw画像・latent・reportは`outputs/audits/run184_fresh_blur_20261017/`以下に保存する。
長期学習で回復することを、この初期化検証の合格条件にはしない。

## NDを保持しない旧swapへの直接U-Net化

`examples/anima_legacy_swap_unet_probe.py`で、parent liftを入れずに
旧swapの独立tokenを直接縮小した。上段は前節の新規校正を使う元baseの旧swap、
下段は102624-stepの保存時旧swapで、refinerは各行内でoff／K128継承に固定する。
本体・bridge・headの追加学習、teacher fitting、teacher replay、SDXL-like追加はない。
U-Netによる追加parameterは0で、実行時hookで全28 blockのtoken数を検査した。

全セルはQwen2.1 VAE64ch/16x、1472×896、velocity、Euler40、CFG3.5、shift3、
SDPA、FP32 weight・BF16 autocast・FP32 state/CFG/Euler。
外部拡散stateは正規化済み`B×64×1×56×92`で、VAEの縦横1/16に一致する。
bridge内部は80ch＋padding mask1ch、patch2、D2048。
外側のN1288は28×46、中央縮小時のN322は14×23となる。
ND保持版の5152→1288→5152とは、縮小前後の絶対格子が異なる。

| 重み／prompt | 中央4 block縮小：PSNR / SSIM | 中央24 block縮小：PSNR / SSIM |
|---|---:|---:|
| 新規旧swap／run実prompt | 12.96 dB / 0.65983 | 12.02 dB / 0.63210 |
| 新規旧swap／portrait | 8.94 dB / 0.58686 | 12.65 dB / 0.64549 |
| 102624-step／run実prompt | 13.07 dB / 0.73444 | 11.75 dB / 0.65964 |
| 102624-step／portrait | 11.30 dB / 0.65050 | 16.25 dB / 0.75603 |

比較基準はそれぞれの行の旧swapそのまま。中央4 blockは12F/4C/12F、
24 blockは2F/24C/2Fで、avg_pool・nearest residual delta復元・parent-average RoPEを使う。
4 blockでも顔・髪・構図が変わり、24 blockでは強いボケと破綻が生じた。
最終latent MSEは新規0.2180〜0.4402、学習済み0.5882〜0.8691。
16.25 dBのぼけた人物画像のように、PSNR/SSIMの大小だけで鮮明さを順位付けしない。
これは初期出力の保持試験であり、学習後の画質上限の測定ではない。

512pxの独立Gaussian入力、sigma=0/0.25/0.75/1の単発予測も比較した。
FP32でも相対RMS差は4 blockで約5.0〜18.5%、24 blockで約30.3〜106.8%。
BF16だけの丸め差では説明できない。これは生成軌道に沿った予測誤差ではない。

fine特徴を`h=UP(h)+d`と分けたとき、residual復元は
`d+U B_coarse(P(h))`を作る。独立な子tokenの非線形変換・attentionは元の
`B_fine(h)`と一般には一致しない。skipに差分が残ることだけでは、
その差分とtext・他位置を関連付ける元の処理を保持できない。
従来の親複製での同値性を、このN1288→322の縮小には適用できない。

画像は`legacy_unet/run_legacy_unet_matrix.png`と
`legacy_unet/portrait_legacy_unet_matrix.png`。各セルと共通見出しに
architecture、block別N/D、VAE、latent形式、refiner、精度、生成条件、promptを記載した。
raw PNG/latent、topology、単発予測と生成誤差は同directoryの`report.json`と併せて保存する。

### 既存refinerとの接続制限の修正

旧swapへのU-Net化を、refinerを外さずに比較するため、Anima単一main streamの
residual/hybrid U-Netをfull-grid refinerの受理範囲へ加えた。
最終headより前に外側の格子へ戻るため、x_t/q_base/Hの対応は維持される。
loader、学習preflight、runtimeで同じ判定を使う。
parent-grid変換、実際の分割学習、旧U-Netの分割生成の拒否は維持する。
本体の縮小誤差を既存refinerが補償できるという意味ではない。

FP32/BF16、residual/hybridの実forward、明示refiner合成との一致、
checkpoint付き逆伝播、strict保存復元とpreflight、非対応格子の拒否を追加検証した。
`anima_legacy_unet_refiner_test`、`anima_local_refiner_test`、
`anima_token_lift_training_test`の計37件がpass。
変更backendの構文check・実import、OpenAPI YAML読込、off既定値も確認した。
frontendのAPI型・refiner設定・rewiring editorを静的確認し、追加の組合せ拒否は見つからなかった。
frontend build/type-checkは所有者実行で、この検証では実行していない。
run 184の設定・学習checkpointは変更せず、GPU検証終了後も停止状態とする。

## 可逆codec座標による追加実験

[実験設計と測定値](../decisions/VAE_SWAP_CODEC_FLOW_INITIALIZATION.md)に記録した。
全phaseの独立N5152・D2048を保ち、同じ可逆写像でstateとvelocityを変換した。
40-step後の内部sourceは人物45.72 dB／風景36.79 dBで元の経路に近づいたが、
Qwen VAEでの最終decodeは30.66 dB／22.64 dBに留まり、未受入。
この結果で元VAEからの新規swap、U-Net、実学習sampleの達成条件を満たしたとは扱わない。

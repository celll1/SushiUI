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

raw画像・latent・reportは`outputs/audits/run184_fresh_blur_20261017/`以下に保存する。
長期学習で回復することを、この初期化検証の合格条件にはしない。

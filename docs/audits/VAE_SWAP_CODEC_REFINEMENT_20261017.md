# 元N/DのVAE swap: codec変換と関数を保つtoken展開

日付: 2026-10-17。対象は[元格子の初期化実験](../decisions/VAE_SWAP_ORIGINAL_GRID_INITIALIZATION.md)。
通常API・trainerへのportや、新方式の長期学習の受入ではない。

## 相似写像の逆が生成を壊す

前回のsourceは16ch / scale 8 / patch 2、targetは64ch / scale 16 / patch 1相当。
N/Dは一致し、RFのstate/clock/velocity変換も解析oracleと一致する。
しかし、それはcodecのclean表現が相似であることを保証しない。

同じ48画像のcacheを、fit 24・開発validation 8・独立test 16に分けた。
target→sourceの相似写像`g*z*Q+b`は、testでsource分散の20.9%しか説明しない。
g=0.25915なので、逆向きでは写像誤差も約3.86倍に拡大する。
rank 64・condition number 1でも、codec変換として良いとは限らない。

以下は独立16画像の**既知source clean latent→target clean latent**の変換。
PSNRは変換後にtarget VAEでdecodeしたRGBと、両codecでencodeした同じ実画像cropとの比較。
画像ごとのPSNRの平均で、t2i生成の画質スコアではない。

| 変換 | target latent MSE | 復元PSNR |
|---|---:|---:|
| 相似写像の逆 | 3.16840 | 9.52 dB |
| 出力方向を独立にfitした線形写像 | 0.80136 | 未測定 |
| 独立した3×3空間線形写像 | 0.68942 | 18.25 dB |
| 空間線形prior＋非線形CNN | 0.43769 | 19.05 dB |
| 正しいtarget latentをdecode | ― | 34.99 dB |

非線形CNNはwidth 128・3 residual block。24画像で2000 updateし、validationが最良の500 updateを選んだ。
input residual用の別CNNは、targetの現在x_tとsigmaからsource cleanの写像残差を推定し、
2000 updateを選んだ。両方とも元のAnima本体・headを変更しない。
入力補正のtest source-state MSE平均は0.02891、sigma=0では0.03699。
source/targetの真のlatentやnoiseは校正データと教師作成に使い、生成入力には渡していない。

元Animaの正しい生成latentを相似逆へ渡すだけでも、元の比較と同様の色むらが出た。
同じ生成画像をtarget VAEでencode/decodeするcontrolは正常で、独立した空間変換も概形を保った。
従って、少なくともこの大きな破綻はN/Dの不足や単純なdecode正規化ミスを必要とせず説明できる。

## clean変換の改善は生成の受入と異なる

1472×896、Euler 40、CFG 3.5、shift 3、negative空、同じpromptと対応noiseで人物・風景を比較した。
元headを戻すだけでもtarget decodeは破綻したが、同じ内部stateを元VAEでdecodeすると画像は保たれた。
head校正だけが原因ではなく、targetへ戻す写像に問題があることを確認した。

独立Gを入れた試作で、source noise予測の逆回転からGのcleanを引くだけでは、
外部の現在x_tと再構成が一致しなかった。これは元の相似変換にはない、試作で追加した問題である。
正のsigmaで`v=(x_t-G(clean_hat))/sigma`へ直し、最後のEuler stepがclean予測に着地することをテストした。
それでも出力変換だけでは低noise側で発散し、入力CNNを加えても実生成は破綻した。

**独立したcodec変換はcleanの変換を改善したが、現校正だけではt2i初期値として未受入**。
clean pairのMSE、noised pairのMSE、生成中にモデル自身が作るstate上での安定性は別々に検証する。
この経路をrun 184へ適用・再開していない。

## 旧swapからの関数を保つtoken展開

codec変換を作り直す代わりに、既にtarget VAEで動く旧swapをteacherにする。
`AnimaTokenLiftProbe`は各旧tokenを2×2へ複製し、全28 blockのNを4倍にする。
初期RoPEも親と同じ、元headからは各子のphaseに対応する行だけを選ぶ。
Animaの画像self-attentionでは、均一なKey/Value複製数はsoftmaxの分子・分母で相殺する。
text cross-attentionやtokenごとのMLP/normは同じ値へ写すので、実数演算では旧predictionを保つ。

追加するfine位置の入力射影、phase embedding、fine RoPE混合係数はゼロ初期化する。
旧local refinerには4子の平均hを渡す。初期には旧hと一致し、主headでは全ての子を個別に処理する。
モデル全体を出力前にcoarse hiddenへ平均する構造ではない。

teacherはrun 184の102624 stepで正常停止・保存したcheckpoint。
旧swapと、その重みを変形した直後のモデルを比較しており、token展開後の追加学習は0 step。
元baseから新規swapした直後の実画像比較ではない。
今回の構成上の同値性はteacherの重みの値に依存しないが、新規swap自体の品質は別の受入が必要である。

## GPU結果

実機はRTX 6000 Ada。sourceはFP32 master weight、生成はBF16 autocast、SDPA、TF32無効。
latent/Euler/CFGはFP32。両側の外部stateは同じ64ch target latentで、初期noiseも同一。
生成時に元VAEを使わず、両側ともtarget VAEで最終decodeした。

512×512の同じrandom state、sigma=0 / 0.25 / 0.75 / 1で単発forwardを比較した。
これはtrue-data lossではなく、関数の差の測定である。

| 精度 | prediction差のMSE | 最大絶対差 | 相対RMS差 |
|---|---:|---:|---:|
| FP32 | 1.40e-12～7.35e-12 | 最大1.43e-5 | 最大2.79e-6 |
| BF16 autocast | 9.24e-5～3.00e-4 | 最大0.0860 | 0.736%～1.609% |

BF16はattention/行列演算の形・還元順序が変わるため、bit一致ではない。
1472×896の実生成では、全28 blockの入力Nが旧1288・展開後5152で、Dは共に2048と確認した。
旧checkpointと展開モデルの最終RGBの一致は以下の通り。

| 同じprompt/seedの比較 | PSNR | SSIM | RGB平均絶対差（0～255） | 最終target latent MSE |
|---|---:|---:|---:|---:|
| 人物 | 44.61 dB | 0.99646 | 0.561 | 0.00037548 |
| 風景 | 46.92 dB | 0.99804 | 0.669 | 0.00016061 |

人物・風景とも、構図・形状・色は保たれ、新たな大きな破綻は見られなかった。
これはteacherの画質を維持する証拠であり、teacher以上の画質や広いprompt範囲の改善の証拠ではない。

旧modelは2,094,941,520 parameter、追加経路は139,265 parameter。
初期の4子は同じ特徴で、有効な独立情報量が直ちに4倍になるわけではない。
ただし実weightのbackwardで、fine入力射影 / phase / 位置係数のgradient normは
1.524 / 1.891 / 0.104と全て有限・非ゼロだった。
checkpointing込み512×512のgradient smokeのpeak allocatedは約8.94 GiB。
これはFull FTや1472×896学習のVRAM測定ではない。

CPUでは1 update後に子の特徴が異なることも確認した。
新しい経路が対称性で固定される構造ではないが、実データでの長期学習改善はまだ測っていない。

生成本体の時間は旧7.17～7.25秒、展開31.58～32.55秒。
TE load/encodeとVAE decodeを除き、40 step・2-pass CFGを含む。
N/Dを戻す費用は残るため、U-netによる中間Nの削減はこの後に別途検証する。

## 再実行・境界

```powershell
<REPO_VENV> examples/vae_swap_token_lift_probe.py `
  --checkpoint <TARGET_NATIVE_CHECKPOINT> --companion-model <NATIVE_BASE_MODEL> `
  --output <AUDIT_ROOT>/lift --execute

<REPO_VENV> examples/vae_swap_token_lift_probe.py `
  --checkpoint <TARGET_NATIVE_CHECKPOINT> --companion-model <NATIVE_BASE_MODEL> `
  --output <AUDIT_ROOT>/precision --parity-only --gradient-smoke --execute
```

`--execute`なしでは引数の表示のみ。checkpointやrun設定は変更しない。
raw画像・checkpoint部分weight・測定JSONはlocal audit outputとして保存する。
run 184は停止したままで、optimizer/stateを新方式へ移行していない。

probeは単独processのfull canvas実験。既存の通常API/artifact形式、分割、block swap、U-netとの併用は未対応。
他architectureではjoint image/text attentionのKey密度補正やmaskの扱いを別途検証する。

変更Pythonの構文チェックと実importが通過し、CUDAを初期化せずにCPU 48件が通過した。
新規のcodec/readout 9件、token展開8件、既存の初期化18件・alignment 13件を含む。
通常APIやfrontendへの変更はない。

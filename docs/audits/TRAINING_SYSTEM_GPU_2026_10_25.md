# 学習システムGPU検証・通常クリップ最適化 — 2026-10-25

## 採用と実測範囲

計画 `78cd56fc4`、raw norm候補 `f8b7df0ae`、バッチ演算 `ed1bf10b7`、
保守的fallback `16f77cfdf`。比較元は `a976fb616` の実norm/clip関数。
通常更新で記録済みの正確なノルムを再利用し、CUDA上のパラメーター別スカラー演算をベクトル化した。
既存のfactor・warmup・global clip・optimizer・epsilon・API defaultsは変更していない。
新しいTriton kernelや近似演算は不要だった。

RTX 6000 Ada 48GB、FP32重み/BF16 autocast、batch4、GAS1/MNT1、Flash/native conduit。
各構造で旧/新/新/旧の4 arm、各2 calibration +4測定更新。
clipの200回warmupを短時間で再現するため、2回の同じcalibrationの後、probeだけのseen counterを200へ進めた。
これは保存済み本番clip状態の復元ではない。測定は通常のpost-warmup実行経路を通す。
一般画像8件は毎回current API rating/path/SHAを照合してから読み、同じpixel/caption/noise/sigmaを使用した。
nativeは公式baseから同じfresh AdamW8bit state、hybridは保存本番70128から同じ942 named momentsを復元した。

| 同一構造内の比較 | 旧中央値 | 新中央値 | ステップ短縮 | peak allocated 旧 / 新 |
|---|---:|---:|---:|---:|
| Anima native Full | 4.4325 s | 4.1272 s | 6.89% | 15.759 / 15.743 GiB |
| run185 CNN hybrid Full | 3.1143 s | 2.6310 s | 15.52% | 24.094 / 24.093 GiB |

input準備、forward、backward、loss待機、norm、adaptive/global clip、optimizer、metricsを分離した。
worker起動、全dataset plan、画像decode、DB書込、sample/saveはこのステップ計時に含まない。
hybrid初回はCPU広域検証と一部重なったため、別の静かな再計時を表に使用した。
nativeの通常計時もCPU検証終了後。profiler/階層spansの遅延と通常計時は別に保存した。
実測値・各arm・VRAM reserved・source SHA・失敗履歴は
receipt（非公開証跡） を参照。

## 一致と非決定性

最初の「別々のbackwardを含む全trajectoryがbitwise一致する」というgateは旧対旧でも不成立だった。
最初のforward lossは一致したが、backward後のnorm、次の更新/損失が揺れた。
その原因をFlashだけに断定しない。該当log/hashを保持し、成功扱いにはしていない。

採用gateは1回だけ計算した実ネットワークの同一勾配から、同じ開始weight・moments・clip尺度で
旧/新の更新を実行する独立の厳密試験にした。native685、hybridは所有942中937 parameterに勾配があり、
勾配のない5件もweight/stateを保持して比較した。outlierを意図的に作り、hybridで134 parameterを実際にclipした。
native/hybridのclipped gradients・全model weights・optimizer state・running scales/seen・summary・
更新後のmodel velocity出力はbitwise一致し、実更新と有限値を確認した。
独立した学習trajectoryや生成PNGの完全一致・品質benchmarkまで承認する結果ではない。

## 共有部品とfallback

| 境界 | 実装と理由 |
|---|---|
| norm計測→ordinary clip | 共通FusedGradNormAccumulatorが一度の正確なraw normを保持。平方からsqrtし直す丸め差を入れない。有限のordinary計測だけをbatchへ渡す |
| ordinary CUDA scalar clip | 共通FusedGradClipper.clip_many。既知尺度、同じdevice、dense/非alias gradient、同じwarmup phaseで適用。各parameterのscaleと観測順を保持し、gradientにはnative foreachを使う |
| CPU/host/mixed device・cold/mixed phase・alias | 元の逐次clip。storage aliasの同時in-place更新や転送、初期化意味の変更を避ける |
| fused backward / ringbuffer | 元の逐次hook。全勾配が揃う前に更新・解放する契約なのでordinary batchへ寄せない。繰返しnorm記録は元の平方和を維持 |
| monitor-only | 元の記録/平方和/sqrt経路を維持し、勾配を変更しない |
| native forward/loss | Anima/LTX等のnative ops。RGB/latent/audio/videoとconditioningの違いは共通clipの責務にしない |
| standalone trainer / YuE2専用loop | このBaseTrainer ordinary最適化の一括承認対象外。VAE/Tagger/Style/Captioner/ABCを同じimage loopへ変更しない |

共有経路を使う他モデルでも条件が合えば適用されるが、全19 architecture/全method/全414 optionを
公式weightでGPU承認したという意味ではない。[全体対応表](../guides/TRAINING_SYSTEM_CENSUS.md) と
[CPU監査](TRAINING_SYSTEM_AUDIT_2026_10_25.md) の境界を維持する。

## LTXと試験・本番

- native tiny LTX-2.3 CUDAで実24 LoRA targetを注入。OFF/ON/ON+checkpoint各2更新、有限gradient、
  frozen weights一致、video32→16/16→32・audio3維持、route解除後のfull samplingとinner出力一致を確認した。
  実保存3payloadはCPU上の実nativeモデルへgeneration loaderで再ロードし、全parameter tensor一致、
  出力最大絶対差2.39e-7以下（FP32、rtol/atol1e-6）を確認した。CPU全model出力のbitwise gateは
  最大2.38e-7の差で不成立だったため保持し、payload一致と出力許容差を分けて記録した。
  official local cacheはrefsのみでweight未配置。公式19B weightのVRAM/品質は未承認。
- shared CUDA stressはFP32/FP16/BF16、zero/missing/spike、warmup/mature/monitorの6構成で逐次と一致。
  dtype/accumulation/fused/repeated/nonfinite/alias/host/save/resumeの追加契約はCPU試験で確認した。
- CPU最終は857 passed +190 subtests、40 files。backend py_compile/real import、CUDA未初期化。
  途中のtest constructor引数漏れは修正し失敗logも保持。frontendは前段87契約・型・分離build成功、
  以後frontend source変更なし。新たなブラウザー受入は実施していない。
- 各CUDA caseはallocated/reservedとも0へ解放し、子process消滅を確認した。
- 初期の検証側wrapper未作成、checkpoint hookの位置引数、Qwen3のempty-only batchを修正。
  clip校正がwarmup内だった試行も中断してpost-warmupで再計測した。失敗・中断の履歴を保持した。

元のstep70128の本番weight/optimizerから一度だけ再開し、実step70143、有限loss 0.045448311を確認した。
942 named optimizer restored / 0 fresh、正しいstep070128 optimizer、元params/sample/YAMLの全体一致、
再開ログのCNN eps1e-10 /194 FP32 tensorsを確認した。probe weightや短縮datasetは本番へ採用していない。

## 保持と運用

所有者承認済みの旧build .nextのみ327,653,113 logical bytes（約0.305GiB）を削除した。
外側332設定/source/log等をhashで保持し、内側のtrace/types/maps/JSON/画像等は証跡へコピーした。
設定・source・全失敗log・生成画像・元checkpoint/momentsを保持し、他の候補は削除していない。
実使用量と保持理由は共有probe inventoryへ記録した。

一時subsetを用いた検証では元topology/weight/named optimizerを保持し、最後は元dataset設定へ戻して
本番実更新を確認する。追加GPU確認が予想される実装中は同じ停止枠を維持し、最後に一度だけ再開する。
この規約はAGENTS.mdとAPI testing guideにも保存した。

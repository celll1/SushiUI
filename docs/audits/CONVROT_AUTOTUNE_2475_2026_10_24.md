# ConvRot INT8 GEMM PR2475検証（2026-10-24）

[計画](../decisions/CONVROT_AUTOTUNE_2475_PLAN.md) / [共有実装・境界](../guides/CONVROT_GEMM_TUNING.md) / 数値receipt（非公開証跡）

## 判定

[sd-scripts PR2475](https://github.com/kohya-ss/sd-scripts/pull/2475)は、既存Triton INT8 GEMMの候補を6から10へ拡張する。現環境の既定はnative CUDA優先であり、その順位と計算を維持した。既存dispatcherが互換Tritonを選んだ場合だけ独立autotunerで候補を追加する。量子化形式・丸め・逆回転・backward・学習モードの既定値は変更しない。

実機はRTX 6000 Ada、PyTorch2.10.0+cu130、comfy-kitchen0.2.28、triton-windows3.7.1.post27。Ampere/Blackwellの上流報告はローカル実績ではない。現在のAdaで一律の推論・学習高速化は確認しておらず、native CUDAを引き続き優先する。

## 受け入れ範囲

- CPU: 初回広域372件、GPUに基づく入口修正後の重点178件通過。CUDA専用53件はCPU実行ではskip。変更backendのcompileと実importを通し、CUDA未初期化を確認。API/UI変更なし。
- GPU: 14形状×4経路×3計時、同14形状のGEMM単体2経路、追加4候補×scale2種×dtype3種×bias2種=48正当性ケース。native旧/新とTriton6/10の出力は各backend内でbit一致。
- 3ブロックの実ConvRot Linear＋LoRA、非reentrant checkpoint、transient/cached/prefetchの各backwardを検証。2ブロックringで退避を通し、各経路3回の実AdamW更新、input/adapter勾配、最終parameter・lossが旧/新で一致。凍結コード・scale・markerは不変。
- inference用Inductor custom opとfake shapeを実CUDAで検証。最後のallocated/reservedは両方0。診断のCUDA graphは計時分離のためだけに使用し、製品機能として追加していない。
- 合成Linear/小規模LoRAの受け入れであり、各公式モデルの全体速度や長期品質、全オプション組合せのGPU承認には拡張しない。

## 定常Linear計時

単位µs、各3計時の中央値。同一入力・code・scale。初回呼出しと定常計時を分離し、定常計時前に短い継続負荷を入れた。CUDA eventにもCPU送信の空白が含まれる。clockを固定していないため、同じlaunch候補同士の差をPR効果と解釈しない。全サンプル・選択候補・初回時間・VRAMはreceiptに保持。

| M | K | N | CUDA旧 | CUDA共有 | Triton6 | Triton10 |
|---:|---:|---:|---:|---:|---:|---:|
| 4127 | 3072 | 3072 | 269.49 | 263.41 | 287.45 | 296.56 |
| 4127 | 3072 | 16384 | 1355.26 | 1375.34 | 1730.20 | 1503.35 |
| 4127 | 8192 | 3072 | 785.33 | 764.08 | 906.70 | 863.41 |
| 16508 | 3072 | 3072 | 1320.81 | 1337.69 | 1526.98 | 1408.89 |
| 16508 | 3072 | 16384 | 5366.02 | 5352.54 | 6183.90 | 6607.40 |
| 16508 | 8192 | 3072 | 3255.92 | 3280.01 | 3771.77 | 3757.40 |
| 1024 | 2048 | 2048 | 52.39 | 55.59 | 103.11 | 108.72 |
| 1024 | 2048 | 8192 | 98.79 | 101.41 | 99.32 | 106.10 |
| 1024 | 8192 | 2048 | 125.19 | 121.85 | 164.67 | 135.24 |
| 4096 | 2048 | 2048 | 147.78 | 154.72 | 130.52 | 132.64 |
| 4096 | 2048 | 8192 | 487.06 | 517.63 | 515.98 | 519.31 |
| 4096 | 8192 | 2048 | 569.75 | 557.10 | 654.81 | 674.25 |
| 1 | 1024 | 1024 | 47.59 | 47.49 | 93.30 | 85.36 |
| 31 | 1024 | 1024 | 51.53 | 56.30 | 155.40 | 83.30 |

## CPU送信とGPU時間の分離

追加診断は同じ4形状に限定し、CPU affinityを固定して9回の交互eager計時を行った。CUDA graphでは7回の交互replayでCPU送信を分離した。別protocolの絶対時間を上表と直接比較しない。

| M/K/N | eager CUDA旧/共有 (µs) | graph CUDA旧/共有 (µs) | graph Triton GEMM6/10 (µs) |
|---|---:|---:|---:|
| 1024/2048/2048 | 51.46 / 51.65 | 37.32 / 37.48 | 36.62 / 28.76 |
| 1/1024/1024 | 45.34 / 45.85 | 3.72 / 3.69 | 10.40 / 6.41 |
| 31/1024/1024 | 51.15 / 50.62 | 6.37 / 6.36 | 6.15 / 6.18 |
| 4127/3072/3072 | 267.00 / 271.00 | 291.08 / 288.94 | 216.62 / 218.74 |

拡張探索経路の追加診断では、1024/2048/2048のGEMM単体が約21%、1/1024/1024では約38%短縮した。しかし前者のeager Linear全体は約84µsのままで、後者もnative CUDA約45µsがTriton約83µsより速い。カーネル単体の改善をそのまま生成全体の改善とはしない。最終単段dispatchではCUDAのeager差はこの交互診断で約−1〜+1.5%の範囲であり、native速度改善は採用理由にしていない。

## 学習計時とVRAM

各3実更新の平均step時間（ms）。独立した長期学習benchmarkではなく、数値・勾配・更新の確認が主目的。入力幅3072、4127行、3ブロック、BF16の凍結基底とFP32 LoRA。

| backward | CUDA旧/共有 | Triton6/10 | peak allocated MiB |
|---|---:|---:|---:|
| transient | 8.404 / 7.651 | 7.971 / 7.482 | 458.06 |
| cached | 7.447 / 7.582 | 7.396 / 7.806 | 512.06 |
| prefetch | 7.780 / 7.711 | 8.060 / 7.746 | 476.06 |

旧/新のallocated peakは各学習mode内で一致する。Triton6/10の同一dtype出力、loss、input/adapter勾配、最終学習parameterはbit一致。CUDA対Tritonには従来からactivation量子化の実装差があり、backend間のbit一致は前提にしない。

## 初回・履歴・保守

10候補は初回の探索量を増やす。receiptのfirst_secondsは当該形状・経路の最初の観測値であり、以前の形状や試行で生成したJIT cacheを再利用し得るため、process-coldの比較ではない。数値JIT本体とdependency側のtuner/cacheは変更していない。独立cacheのnargsは失敗時にも解放し、mutable launch引数をlockで保護する。

初回候補の常時opaque opは小さい行列のCPU負荷を増やしたため不採用。次の候補でeagerを分離し、最終候補ではnative eagerを単段dispatchへ整理した。最初の解放検証は成功後に削除されるnargs属性を直接読んで失敗したため、検証側を修正。全履歴・失敗ログを保持し、最終候補の全行列・学習・compile・0-byte解放を再検証した。Windows compiler探索の非致命的なreader文字コード警告もraw logに保持している。

## 本番復旧

run185は元step 54201と元optimizerから一度だけ再開し、有限loss 0.19697323でstep 54203まで実更新を確認。named optimizer942件復元/新規0件、API params・sample・YAMLは一致。probeの重みや設定は採用していない。
mainは最新履歴を保持してff-only統合し、ownerのfrontend/.package_hashを保持した。backendは停止枠中に専用APIで一度だけ再起動。起動中のモデル復元POSTは409で拒否され、後続のread-only確認で元Ming sourceのロード完了を確認し、再送は行わなかった。公開defaultsと元設定・sample・YAMLを確認してから一度だけ学習を再開した。

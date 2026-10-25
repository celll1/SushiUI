# Concept preview / initial prefill GPU受入 — 2026-10-25

baseline `089611e5f` と候補を、一つのrun185停止枠で比較した。[CPU監査](CONCEPT_PREFILL_STARTUP_2026_10_25.md)の後続段階。元step 72982 のweights/942 named optimizer/stateと設定を保護し、各caseを独立プロセスで実行した。

## 速度とVRAM

| 対象 | 旧(s) | 新(s) | 短縮 |
|---|---:|---:|---:|
| 全metadata・元20epochのconcept preview計2回 | 173.934 | 56.600 | 67.46% |
| worker開始→全metadata処理・最初のpixel処理前 | 251.128 | 135.265 | 46.14% |
| 同一8件subsetの連続text+latent prefill | 10.143 | 5.578 | 45.01% |

| case | 診断除外host全体(s) | peak allocated(GiB) | peak reserved(GiB) | sampled driver(MiB) |
|---|---:|---:|---:|---:|
| baseline-full_metadata | 251.128 | 16.099 | 16.111 | 18689 |
| candidate-full_metadata | 135.265 | 16.099 | 16.111 | 18696 |
| baseline-subset | 53.639 | 20.709 | 21.141 | 23924 |
| candidate-subset | 47.382 | 20.709 | 21.141 | 23924 |
| candidate-text | 53.633 | 21.204 | 21.580 | 24505 |
| candidate-latent | 47.136 | 21.818 | 22.211 | 25155 |

prefill中のmain実転送は **2→1往復**。既存parking ownerで物理momentのCPU退避と元デバイス・値の復帰も検査した。旧はtext/latentのinclusive spanの合計、新は`initial_encoder_prefill`親spanを使用する。新しい子spanから外側転送が移ったため、子だけの比較や親子の加算はしない。

計時はhost wall。検証用hash/CPU copyの実測時間は別記し差し引いた。CUDA kernel単体の時間ではない。driver値は4秒samplingでdisplay/backend等を含み、allocator peakとは別物。順序はbaseline→candidate、OS/driver cacheの完全cold統制はしていないため単一対照の値を普遍的な速度保証にしない。元の全データpixelを開く比較ではなく、full metadataはpixel前で止めた。

## 同値性・境界

全154,304 metadata、preview件数列、開始weights/momentsは一致。現在のrating:generalとexact pathを確認した8件だけをimage probeへ使用し、encode出力（sampling済みlatentを含む）・前後RNG・学習入力・loss各成分が一致した。posterior parameter単独の独立品質評価や長期学習評価は含まない。

CUDA backwardの非決定性がある場合だけ旧/旧repeatを実行し、全learned weightのmax/RMS誤差を旧/旧の2倍（floor max=1e-7、RMS=1e-9）以内で確認。optimizerも全保存tensorのraw storageを同じ基準で照合し、param groupsとstepは完全一致。AdamW8bitのUINT8は量子化コードなので、raw max差255等は復号したmomentの数値誤差ではない。更新後momentのbitwise一致やdequantized momentの独立誤差評価は承認していない。退避・復帰の間に更新されないmomentは値/deviceの完全一致を確認した。数値とhashはGPU receipt（非公開証跡）へ記録し、全trajectoryのbitwise一致を宣言しない。

text-onlyはlatentを専用disk cacheへ分離し、latent-onlyはper-exposure textをlive encodeに保ち各2有限更新を確認。初回latent-only probeのtext disk cacheはconcept倍率の既存guardが拒否したため、guardを維持して派生設定だけ修正しfresh retryへ実行した。共有cacheには書き込まない。synthetic SDXL paired-encoder fixtureではmainの2 optimizer group、resident trained TE2のoptimizerを使い、combined frozen-text / latent-only trained-TE2の成功・encode例外・cancel計6条件を確認した。元moment値/device・main復帰と次の実有限更新、最終allocated/reserved=0。公式SDXLの速度・画質受入ではない。全probe子の終了を確認し、production以外のGPU jobは操作していない。

## mainと本番復旧

元step **72982** のcheckpoint/optimizerから一度だけ再開し、元の全データで **step 73006**、有限loss 0.10799740を確認。942 named state restored / 0 fresh、CNN eps=1e-10・194 FP32 tensors、元params/sample/YAML完全一致。worker開始から最初の実optimizer更新は **325.797s**。元設定はYAMLにも保持され、probe設定や重みは採用していない。

本番のconcept preview計2回は **71.440s**、連続prefill親spanは **148.169s**（子text 20.405s、latent 123.691s）。全driver sampled peakは **26024 MiB**。先行の本番復旧は別checkpoint/開始位置から444.017s、prefill合計111.304sだった。今回は本番prefill自体が長く、対象画像・bucket・cache条件を固定した対照ではないため、本番prefillの高速化率は算出しない。8件同条件の45.01%短縮を本番全体へ外挿せず、実際の全体325.797sを別の観測値として扱う。

GPU段階ではCPU受入済みbackend3file以降の数値演算・API/default/frontendは追加変更なし。CPU343件・81条件の完全plan/state/RNG比較に加え、実constructor事前検査と6条件の新probe CPU確認、変更backendのpy_compile/実importとdirect-file worker確認が成功した。最新mainへ `f16d4d994` でff-only統合し、owner変更を保持した。backend再起動は不要。

承認済みCPU派生checkpoint/moment **161ファイル / 125,419,431 logical bytes（約0.12GiB）を削除**。fresh dry-run後、設定/source/log/画像/入力モデル等467ファイルを前後SHAで保持した。新しいGPU比較用weights/momentsと保護本番sourceは削除していない。

共有/個別ownerと理由は[仕様](../guides/CONCEPT_PREFILL_STARTUP.md)、実行範囲は[固定queue](../decisions/CONCEPT_PREFILL_GPU_QUEUE.md)を参照。seedの早期先読み、encoder batch化、並列decodeは未導入で、今回の高速化に含めない。

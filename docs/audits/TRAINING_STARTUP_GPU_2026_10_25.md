# 学習再開初期化のGPU検証 — 2026-10-25

共有concept件数/geometryの高速化を、run185と同じHybrid U-Net/CNN構造・保護step71865 weights/named momentsで検証した。基点 `a392d4d151c7be37c7057bafeda519c361b76d7e`。実装・共有/個別の所有境界は[仕様](../guides/TRAINING_STARTUP.md)、CPU履歴は[先行監査](TRAINING_RESUME_STARTUP_2026_10_25.md)を参照。

## 計時とVRAM

全154,304件metadata・元20 epoch・厳密再開からpixel prefill開始前までの調整済みwall timeは **803.834 → 248.353秒 (69.10%短縮)**。重み/optimizer hash等の診断時間を差し引く。caption加工前のraw cacheを固定しmainタグ表を使用したため、fresh SQLite JOINの時間と全データprefill/first updateはこの比較に含まない。元mid-epoch0 workerがmetadata DBを再読込する点は残る。

| 処理 | 旧実装(s) | 新実装(s) |
|---|---:|---:|
| dataset_metadata | 33.194 | 32.551 |
| caption_processing | 32.833 | 32.176 |
| trainer_construct | 9.761 | 9.462 |
| concept_count_preview | 728.179 | 174.106 |
| training_state_restore | 0.015 | 0.015 |
| optimizer_restore | 2.245 | 2.161 |

spanはinclusiveで、dataset/caption等の親子を合計しない。Animaのmodel loaderは専用overrideのためmodel_componentsの共有spanを通らず、trainer_construct内に含む。欠落spanを0秒の実測とは扱わない。実際の実行planは従来どおり構築し、件数だけの全epoch previewから不要なoccurrence/caption/digest構築を省いた。seed復元による再previewを含む旧/新の件数配列・開始weights・optimizer hashは完全一致。

8件generalの実GPU学習プローブは元weights/momentsからの新規data counter・2更新・1024解像度・prefill interval2。小規模jobの全体時間差はcold/warm loaderも含むため件数最適化の効果とは断定しない。初回旧/新のピークallocator VRAMは allocated 20.709 GiB / reserved 21.141 GiB で一致。driver値はWDDM/display/backgroundも含み、allocatorとの同一視やprocess終了時0の主張はしない。

## 同値性と失敗履歴

開始weights/942 named optimizer・入力/RNG・予測/reconstruction loss・件数は一致。独立CUDA backward後の最終weight/optimizer hashは異なったため旧/新/旧の全model weight tensor比較を追加した。新旧最大差 5.58793545e-08、旧旧最大差 7.26431608e-08、新旧RMS 6.47234798e-11、旧旧RMS 6.43960823e-11。事前基準max 1.45286322e-07 / RMS 1e-09以内。最終optimizer momentsの全数値一致や全trajectoryのbitwise一致、長期品質改善は主張しない。初回旧subsetの手動first-update lossにはpredictionとreconstructionの単純和を記録した誤りがあり、初回対照は別記の各loss成分で判定した。後続数値3ケースは正しい重み付きlossを記録する。

最初のfull-metadata probeは隔離output名のため元sidecarを見つけられず、厳密epsilon再開guardで停止した。guardは維持し、検証ownerの参照だけを保護した元state/optimizerへ修正してfresh出力で再試験した。全失敗ログ・設定・sourceと再試験をlocalに保持。subsetでagentがreadする8画像は実行時のAPI rating:generalとexact pathを再確認。全metadataケースは未admit画像のpixel前で終了した。

## main・本番復旧

元step 71865から再開し、step 71900、有限loss 0.16669598を確認。942 named optimizer restored / 0 fresh、CNN eps=1e-10 / 194 FP32 tensors、元params/sample/YAML完全一致。完全な元datasetでの実更新である。

実本番の処理別計時・first updateは公開JSONの `original_production_resume.startup` を参照。検証プローブの診断hash時間を含む値とは区別する。

実本番のworker開始から最初の成功optimizer更新まで **444.017秒（7.40分）**。元の完全なデータでの一回の実測であり、旧実装の同条件first-update対照やcold/warmの反復比較ではない。

| 本番の処理 | 時間(s) |
|---|---:|
| dataset_metadata | 49.249 |
| dataset_query | 7.115 |
| caption_processing | 40.960 |
| trainer_construct | 12.580 |
| concept_count_preview | 225.880 |
| concept_execution_plan | 17.874 |
| optimizer_restore | 2.590 |
| text_swap_prefill | 19.836 |
| latent_swap_prefill | 91.468 |

親子spanはinclusiveで重複する。imports/config readyまで8.10秒。text/latent prefillには重み・optimizerのresidency移動と復帰を含み、純粋なencoder kernelだけの時間ではない。

本番初期化中のwhole-driver VRAM観測ピークは GPU0: 25,255 MiB。3秒間隔のsampleであり、display/backend/backgroundを含む。旧実装とのallocator peak比較には前述の専用subsetを用い、本番値からVRAM削減率を算出しない。

最終CPU回帰250件、変更backend全5moduleとAPIの実importが成功し、CUDA未初期化を確認。censusは19architecture/414defaults/24featureで再生成・照合成功。先行frontend型検査/build成功後にfrontend変更なし。workerだけの変更でAPI/default変更なし、backend restart不要。main `2ac5b3fe706d94532e979b7123016eb976cddbce`へff-only統合し、owner frontend/.package_hashのbytesを保持。実mainとdirect-file workerのpy_compile/実import・CUDA未初期化を確認した。最終復旧receiptの追記差分はdocsのみ。追加GPU行列やprobe設定の本番採用は行わない。

## 保管・削除

承認済み候補187ファイル、5,561,192,859 logical bytes (約5.18 GiB)を削除。外部保護244ファイルのSHA一致、build内設定/source/log/画像193ファイルをZIP保管しentry SHA一致を確認。新しいGPU出力・比較重み・保護本番sourceはこの削除に含まない。

実SHA・個別case計時・VRAM・数値範囲・復旧証拠はsanitized receipt（非公開証跡）に記録。

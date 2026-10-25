# 学習再開初期化のCPU調査 — 2026-10-25

## 結果と原因

run185を停止せず、別worktree/branch `codex/training-resume-startup`で計画コミット`55090c808`の後に実装した。基点は`a392d4d151c7be37c7057bafeda519c361b76d7e`。この段落以下は先行CPU段階の履歴。後続GPU検証とmain/本番復旧は[GPU監査](TRAINING_STARTUP_GPU_2026_10_25.md)を参照。

主なCPU負荷は、進捗/総step用の件数だけを得るために、全20 epochの完全なconcept計画を生成していた点。occurrenceのdict/caption view構築、分類/実行digest、rebatch/shuffleまで実施し、チェックポイントseed復元時にもpreviewを再計算する。元設定seed=-1では最初に仮のseedで計画するため、同じ20 epochを違うseedで再計算し得る。固定geometryも各epochで再算出していた。

以前の本番再開は約19分で実更新を確認し、latent prefill単体はログに1分52秒を記録している。しかし旧ログには各CPU段階のwall timestampがなく、残りの正確な配分は断定できない。今回のCPU測定とsourceの反復回数から、concept previewが数分単位の主要因となることは支持される。CPU時間を掛け算した推定を、そのまま本番再開全体の実測値にはしない。

## 実測

| 対象 | 旧処理 | 新処理 | 短縮 | 条件 |
|---|---:|---:|---:|---|
| 合成12,000件×3 epochの件数 | 2.637s | 0.678s | 74.3% | 3反復、順序交互、中央値。geometry準備を除く。 |
| 本番cache由来154,304件・1 epoch計画 | 19.790s | 6.055s | 69.4% | epoch0/1の中央値。元caption処理設定・mainタグ表、画像bytes読込0。 |
| 同154,304件×2 epoch preview全体 | 55.371s | 20.759s | 62.5% | bucket geometryの旧2回/新1回を含む各1pass。 |

本番metadataの両epochは旧/新で`189571, 189288` batchesが一致した。これはraw cacheから元寸法を選択した比較fixtureであり、実workerのcaption加工・途中のbucket寸法書換を全て再現していない。ログ中の本番計画の数値と同一であるとの主張はしない。初回phase1測定と最終測定をlocalに保持し、公開receiptは最終source SHAに結び付けた。別CPU作業・稼働中runとの同居環境であり、GPU再開の短縮率を表す表ではない。

## 互換性と検証

- 旧コミット対照81条件で、実行batches/labels/replay、分類hash・digest・checkpoint state、Python RNGが一致。固定/一様multiplicity、replay、packing、local swap、背景配置、natural-language aliasを含む。
- 最終CPU回帰250件成功。件数・geometry配線、random/crop RNG、Ming layer signature、重複source、empty/tail、packing cursor、実trainer再開等を含む。追加の実tiny CPU学習計時1件も成功。
- 変更backend全5moduleのpy_compileと実import、API routesの実import成功。CUDA初期化false。frontend型検査0 diagnosticsと分離production buildがexit0。frontend/API control変更なし、ブラウザー検証なし。
- 初回の広域381件は283成功/98失敗。78件は新規fixtureで異なるarchitectureの不互換bucketキーを混ぜていた誤りを修正し、最終suiteで解消。残り20件はMOSS onlineのstrict再開拒否。代表1件は基点の**元train + 元concept planner**でも`Cannot resume: dataset or batch structure changed`が再現した。全20件を独立に旧実装照合したとは扱わない。今回の変更でstrict guardを緩和せず、別の既存問題として残す。

## 本番の継続・残るgate

読み取り専用APIでrun185がstep 70974→71361へ進み、有限loss 0.07759443を確認。params/sample/YAMLとCNN epsilon=1e-10がすべて不変。lifecycle POSTは0回。ownerのfrontend/package hashも維持した。

実装所有箇所、ログの読み方、3項目のまとまったGPU検証queueは[仕様と検証手順](../guides/TRAINING_STARTUP.md)に記載。先行CPU段階では実modelのGPU受入が未検証だった。後続の実績・範囲はGPU監査へ記録する。MOSS online strict再開問題もmerge時に既存/変更起因の差を確認する。

数値・source SHA・検証範囲はsanitized receipt（非公開証跡）を参照。設定/ソース/ログ/合成画像/失敗履歴はignored local証跡に保持している。

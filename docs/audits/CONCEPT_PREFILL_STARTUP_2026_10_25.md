# Concept preview / prefill CPU調査 — 2026-10-25

run185を止めず、別worktree/branch `codex/concept-prefill-startup`で計画 `8de151442` を先にコミットし、実装 `faa3c1662` をCPU検証した。mainへの統合と物理GPU検証は未実施。

この文書はCPU段階時点の履歴。後続の承認済みGPU検証・main反映・本番復旧の現在の状態は[GPU監査](CONCEPT_PREFILL_GPU_2026_10_25.md)で管理する。

## 実装と実測

concept件数の残る負荷は、同じgeometry/config/seedの分類を各epochで繰り返すこと。既存分類・schedule ownerを共有し、1回の固定geometry preview内だけ分類結果を再利用する。固定倍率では不要なRNG生成と反復countを除き、uniformの重複identityは同じsegment内の同一drawを再利用する。実行用plan/stateのABIと分類/seedの所有者は変更しない。

| CPU対象 | 旧(s) | 新(s) | 短縮 | 条件 |
|---|---:|---:|---:|---|
| 合成12,000件×5epoch・uniform 3–5 | 0.939 | 0.581 | 38.1% | 3反復・順序交互・中央値 |
| 同・固定倍率4 | 0.943 | 0.209 | 77.9% | 同条件 |
| 本番raw cache 154,304件×2epoch・uniform 3–5 | 11.442 | 8.001 | 30.1% | 2反復・順序交互・中央値 |

すべてCPU計時で、準備用copyを含む。metadata fixtureは元寸法/mainタグ表/元設定由来で、workerのcaption加工・途中の寸法書換・モデルloadを全て再現しない。実workerの全体速度への換算はしない。metadata2epochの件数は189262/189357で旧/新一致。実画像pixel読込0、benchmarkプロセスのtorch importなし。

初回text/latentの連続swap prefillは、既存の `encoder_refill_residency` を共有する外側scopeでmain modelとnamed optimizerを一度だけ退避・復帰する。旧配線の2往復に対し、CPUで実trainerブロックを実行してmain/moments各1往復を確認。scalar encode順序・buffer payload・posterior用RNG streamを維持し、例外/cancelでも復元する。**物理転送時間、CUDA VRAM、生成品質への効果は未測定**。

共有/個別の所有境界と理由は[実装仕様](../guides/CONCEPT_PREFILL_STARTUP.md)を参照。MOSS専用counts、Ming等native prefill、動的geometry/replay/packingの契約は既存ownerに残す。既存 `encoder_reuse` と重複するcacheは追加せず、sampled noiseの再利用や重複latent encodeの無条件省略はしない。

## CPU受入

- 広域CPU **343件成功**。実prefillの成功/例外/cancel、payload/RNGとCPU AdamW更新、共有moment所有、Ming native/fused residency、実tiny CPU学習・中断再開を含む。
- 変更前commitとの完全なplan/batches/labels/replay/digest/state/RNGを **81条件で一致**。実際にconcept groupを持つfixture、複数seed/epoch、uniform/fixed/replay/packing/aliasを使用した。
- 変更backend3moduleのpy_compile・実importとAPI importが成功し、CUDA未初期化。旧/新それぞれ8件constructor事前検査も成功、GPU実行0。probeはbaselineのcount helperも入れ替え、計時decoratorを二重追加しない。
- frontend型検査exit0・診断0。frontend/API/default変更なし。buildは同一frontend sourceの先行成功から再実行せず、ブラウザー検証なし。censusは19architecture/414defaults/24featureで再生成・照合。

初回のpacking fixtureは重複sourceが既存guardで拒否されたため、guardを維持して成功fixtureを分離した。初回広域の61 setup errorは登録済みbasetempの親未作成を修正。既存codecテスト1件は実体が等倍codecなのに圧縮率8を宣言しており、変更前テストでも拒否を再現した。宣言だけ等倍へ修正し、本番VAE guardは変更していない。最初のdry preflightは本番再開で更新済みcacheと旧SHAが異なり拒否。旧証跡を保持し、新しい入力証跡で再実行した。これらの失敗・修正履歴はlocalへ保持。

## 本番・保管と次のGPU gate

本作業中のlifecycle POSTは0。run185はstep 72292 → **72686**、有限loss 0.26134834で稼働を継続し、元params/sample/YAMLとCNN eps=1e-10は不変。候補コードをmainへ適用していないため、この稼働は候補のGPU受入ではない。

承認済みの比較重み **8,563,008,452 logical bytes（約7.98GiB）を1ファイルだけ削除**。fresh dry-runとSHA照合後、他の694ファイル（設定/source/log/生成画像/受入証跡）を前後SHAで保護した。新規CPU fixtureや保護本番sourceは削除していない。

必要な物理検証は[GPU queue](../decisions/CONCEPT_PREFILL_GPU_QUEUE.md)の固定7ケース＋必要時だけ旧旧repeat1ケースへまとめた。main候補の全体startup・VRAM・posterior/input/RNG・有限更新・例外/解放を確認する。GPU検証や停止の予約は今回作成していない。seed先読み、encoder batch化、並列decode、cache identity負荷等の残る候補と危険条件は実装仕様へ記載した。

各case数値・source SHA・実行範囲はsanitized receipt（非公開証跡）を参照。

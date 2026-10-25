# Prefill検証スクリプト準備・CPU受入 — 2026-10-25

計画`72d2398e1`を先にコミットし、専用branchで実装`d9174e0c2`を作成した。
**GPU実行0・run185停止0・サーバー再起動0・main反映0**。製品側CPU候補の既存結果と今回の検証準備は別の証拠である。

## 実装

- 旧版`338624748`の学習/image/caption/batched-caption関数とencoder-reuse globalsを固定し、共通依存の漂流を拒否する。
- baseline／計時のみ／decodeのみ／host keyのみ／併用の5条件。VAE入口の実入力・geometryを観測し、REPA等の設定を変えない。
- 詳細同値性確認とquiet速度測定を分離。3組の交互quiet比較、micro、共有SDXL ownershipで計13 subprocess、必要時だけ旧旧1回。
- host時間、CUDA stream span、allocator、driver、process RSSを別項目にする。CUDA eventの読取りは測定後、重いhash処理をquietから外す。
- 不変の8件スカラーmetadataを使用。実画像を読むGPU時は現在APIのgeneral/path確認後にimage SHAを照合する。
- source/state/fixture/入力/pixel・geometry/RNG/loss/moment/数値境界、条件の実使用、942 restored/0 fresh、CNN eps/194FP32を集計gateにする。CPU成功をGPU成功として受理しない。

[実装仕様・共有/個別owner・コマンド](../guides/PRODUCTION_PREFILL_PROBES.md)に境界を記載した。

## CPU検証

| 検証 | 結果 |
|---|---|
| 新規ハーネスと既存prefill回帰 | **116 passed**、CUDA未初期化 |
| 最終sourceの5条件constructor | 全PASS、モデル構築前で停止、画像/重みロード0 |
| quiet constructor | PASS、詳細payload check無効、CUDA未初期化 |
| synthetic input/decode micro | 5条件PASS、CPU copy simulation/fallback |
| shared SDXL synthetic ownership | 6条件PASS、成功/例外/停止、stateと次更新確認 |
| CPU batchを物理GPU集計へ入力 | 意図した拒否、成功レポート未生成 |
| 現在の稼働runに対するidle guard | GETのみで拒否、停止操作なし |
| py_compile/実import | 7 tool modules＋BaseTrainer/API成功、CUDA未初期化 |
| frontend型検査 | exit0。UI/API/default/OpenAPI source変更なし、新規build/browserなし |

CPU最初のconstructorは、以前の可変metadata参照のSHA不一致で拒否された。失敗を保持し、明示refreshの記録付きで現行スカラーmetadata8件を専用snapshotへ抽出した。さらにprobe拡張では本番可変cacheを経由しないようにし、コミット済みsourceの最終5条件を通した。元ログ・失敗attempt・snapshotは保持。CUDA・本番runへの操作はない。

## 本番・残る検証

run185はstep **74663→74957**、有限lossで継続。CNN eps=1e-10を含むparams/sample/YAMLは不変。今回のlifecycle POSTは0。

物理GPUの速度・VRAM・出力同値性は未検証。[固定queue](../decisions/PRODUCTION_PREFILL_GPU_QUEUE.md)を後の許可済み停止枠で実行する。新規Full比較参照を作る前に容量・台帳を確認し、fresh保護source/current general admissionを使う。全反復が終わるまで同じ停止枠を維持し、採用・最新main整合後は元全データ/設定で再開して実更新を確認する。今回その操作は行っていない。

詳細はsanitized receipt（非公開証跡）。以前の約0.35GiB削除候補も今回のfixtureも削除していない。

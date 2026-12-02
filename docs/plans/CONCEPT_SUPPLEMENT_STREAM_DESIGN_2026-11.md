# Concept supplement の循環ストリーム化

## 目的

補充で集めた画像を、集まった直後に学習へ入れ、学習を終えた画像は退役させ、
concept ごとに新しい投稿へ入れ替え続ける。補充はデータセットへ蓄積するものではなく、
上限付きのストリームとして扱う。

## 決定事項

| 項目 | 決定 |
|---|---|
| 補充が学習サンプルに占める割合の上限 | `concept_supplement.stream_share`、既定 0.25 |
| 未学習の補充の上限 | `concept_supplement.pending_limit`、既定 1500 件 |
| 差し込む範囲 | `concept_supplement.insert_horizon_batches`、既定 512 バッチ（API/YAMLのみ） |
| 目標数到達後 | 退役した分を新しい投稿で補い続ける |
| 退役した画像のファイル | `max_cache_gb` に達するまで残し、超えたら古く退役したものから削除 |
| 露出 | 計画済みの画像と同じ（multiplier の抽選、露出ごとの解像度、caption・timestep の抽選） |

## 計画との関係

- エポックの計画（キャッシュ対象）は、ローカルのデータセットと、refresh pool のうちエポック開始時点の
  journal にあるものだけから作る。補充の通常エントリは計画に入らない。件数プレビューも補充に依存しない。
- 計画状態の `append`（version 2）に次を記録する。
  - `pool_entries`: エポック開始時点の journal 件数。これ未満の refresh pool が refresh に使われる。
  - `start`: エポック開始時点で未消化の最小の journal 位置。
  - `rounds`: 差し込みごとの記録（`upto`、`cursor`、件数、サンプル数、追加バッチ数、空き枠への充填数、digest）。
- 差し込みは journal の位置の古い順（FIFO）。`[前回の upto, upto)` の通常エントリを消化する。
  bucket に合わない画像も消化済みとして扱う。

## 差し込み（ラウンド）

学習中は、テキストと latent の両方の buffer が次のウィンドウを読む直前に行う。再起動時は再開位置で行う。
範囲 R = [cursor, cursor + insert_horizon_batches)。

1. 予算: R のローカルのサンプル数を L、R に既にある補充サンプル数を S とすると、
   今回の補充サンプル数は `floor(stream_share / (1 - stream_share) × L) − S` まで。
   エントリごとの露出数（multiplier の抽選）が予算に収まる間、古い順に取る。
2. 各露出の目標位置は R を露出数で等分した位置。base が multiplier より先になる順序を守る。
3. 空き枠優先: 目標位置以降、R 内で、同じ画像を含まず、bucket が合うバッチの空き枠に入れる。
   base は画像自身の bucket、multiplier は露出解像度の候補のいずれか。
4. 残りは bucket ごとにまとめて新しいバッチにし、目標位置に挿入する。
5. 計画状態・データセットの fingerprint・concept の対象数・エポックのステップ数・総ステップ・
   LR スケジュールを更新する。

再起動では、エポックの計画をキャッシュから復元し、記録したラウンドを順に再生して、
チェックポイントの計画状態と一致することを確かめてから再開位置で再開する。

## 退役と入れ替え

- チェックポイントの保存時に、保存位置より前で全露出を学習し終えたエントリを
  `concept_supplement/retired.jsonl` に記録する（保存時の global step 付き）。
- 起動時、再開するチェックポイントより後に退役したものは退役扱いしない。退役したエントリの
  ファイルは再ダウンロードしない。
- 学習側は消化した位置を `concept_supplement/stream.json` に書く。収集側は未消化が
  `pending_limit` 以上の間は待つ。
- concept の充足は、データセット件数 + 退役していない補充件数で判定する。退役で不足した concept は、
  未使用の投稿で補う。投稿を使い切った concept は `exhausted`。
- キャッシュが `max_cache_gb` を超えたら、古く退役したものから削除する。削除できるものがなければ待つ。
- 退役したエントリが再び学習に入る場合（再開でエポック順序をバッチ 0 からやり直したとき、またはそれにより
  消化位置が保存位置より前に戻ったラウンド）、学習側は退役を取り消し（`retired.jsonl` に step null の行）、
  削除済みのファイルを md5 照合で再取得する（`evicted.jsonl` に restored の行）。再取得できないものは
  警告を出し、そのバッチは読めない画像として既存の処理でスキップされる。再び学習し終えたら通常どおり退役する

## 対象外

テキストか latent のエンコードが `swap_onthefly` 以外、crop plan、MOSS online concept、
参照画像による batch 分割、`rebase_remaining` では差し込みを行わない。

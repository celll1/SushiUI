# 学習中のタグ指定バッチ差し込み（concept injection）

## 目的

学習中にユーザーがタグを指定して API に送ると、そのタグを持つ画像を指定枚数だけすぐに学習へ差し込む。
画像はデータセットから取るのを基本とし、足りない分（または指定した割合）を Danbooru から補う。
差し込んだ学習は露出統計に含めるが、concept batch order の計画とは切り離す（再開時の順序の復元に影響しない）。

## 決定事項

| 項目 | 決定 |
|---|---|
| 差し込むタイミング | 次のエンコードの境目（テキストと latent の両 buffer が次の区間を読む直前。`swap_onthefly` で最大 `text_encoding_swap_interval` バッチ待つ）。`onthefly_gpu` は次のバッチ |
| 総ステップ数 | 差し込んで新しく作ったバッチの分だけ延長する（空きに入った分は延長しない） |
| 停止・再開 | 停止時点で未実行の差し込みは破棄する。計画・再開位置には影響しない |
| 枚数が足りない場合 | ある分だけ差し込み、不足数を結果に返す。同じ画像の繰り返しはしない |
| Danbooru の画像 | supplement と共有キャッシュ（`danbooru_cache_dir/concept_supplement`、投稿 ID 名・md5 照合） |
| 複数リクエスト | 先着順。空きのある計画バッチへの充填と、同バケットのリクエスト間での相乗りで効率化する |
| 対象 | concept batch order が有効な run。テキスト・latent エンコードが `swap_onthefly` または `onthefly_gpu`。勾配累積 1 |

## リクエスト

`POST /training/runs/{id}/inject`

```json
{
  "match": {"tags": ["sailor moon", "white leotard"], "exclude_tags": ["monochrome"]},
  "count": 64,
  "danbooru": "fill",
  "danbooru_share": 0.25,
  "selection": "least_exposed"
}
```

- `match`: Priority Training のエントリと同じ書式（`tags` は全て含むもの、`caption_contains` も可）。照合は
  `priority_training.classify_items` を使い、照合規則を増やさない。`exclude_tags` はいずれかを含むものを除く
- `count`: 差し込む枚数（1 枚 1 露出、multiplier なし）
- `danbooru`:
  - `off`: データセットのみ
  - `fill`（既定）: データセット優先、不足分を Danbooru から
  - `mix`: `count × danbooru_share` を Danbooru から取る（データセットが足りていても）。一方が足りなければ他方で補う
- `selection`: 一致が `count` より多いときの選び方。`least_exposed`（既定、露出履歴の少ない順）/ `random`（シード付き）
- `GET /training/runs/{id}/inject/preview?...`: データセット内の一致数（DB による概数）を返す
- `GET /training/runs/{id}/inject`: リクエストの状態（queued / collecting / ready / injected / done / dropped、
  データセット・Danbooru の枚数、不足数、空きへの充填数、新規バッチ数）。
  状態は run の履歴 DB（`training_concept_injections`）に置く。学習側は専用スレッドから書き、
  状態の変化はすぐ、進捗だけの更新は 30 秒に 1 回にまとめる（学習を DB 待ちで止めず、書き込み回数も抑える）。
  リクエスト本体は他の制御と同じファイルのキュー（学習側は取得時に削除するだけ）

## 学習プロセス側

1. 受付: 毎バッチ、`training_file_rpc` の第 3 のキュー（`.inject_request_*`）を確認する。受け付けたリクエストは
   メモリ上のデータセットのアイテムと照合し、選んだアイテムを確保する
2. Danbooru: 不足や `mix` の分は別スレッドで取得する（supplement と同じ取得手段・API 間隔・帯域・md5 照合）。
   データセットにある投稿（`post_keys` / `file_keys`）は除く。共有キャッシュにある投稿は再利用する。
   取得結果は `concept_supplement/inject.jsonl`（投稿・サイズ・リクエスト ID）に記録し、journal には入れない
   （ストリームと補充の集計に混ぜない）。concept のグループは supplement と同じ分類で付ける
3. 境目での差し込み（ready のリクエストを先着順に）:
   1. 次の区間（境目から `text_encoding_swap_interval` バッチ）の計画バッチの空きに、バケットキー
      （`concept_batch_key`）が合い、同じ画像がバッチ内に無い位置へ入れる。計画のバッチは書き換えず、実行リストの
      その要素だけを「計画のアイテム + 差し込みのアイテム」の新しいリストに置き換える
   2. 残りはバケットごとに `batch_size` ずつまとめ（リクエスト間で相乗りする）、境目の直後に新しいバッチとして
      実行リストへ挿入する。端数は小さいバッチ
   3. 新しいバッチの数だけエポックと総ステップ数を延長し、LR スケジュールを再アンカーする
4. キャプション: データセットのアイテムはそのデータセットの設定、Danbooru の投稿は supplement の設定。
   implied tag dropout はその時点の位置の表

## 計画（batch order）からの切り離し

- concept 計画（`concept_plan.batches`、digest、ラウンド記録）には触れない
- 実行リストの要素に印を付け、計画上の位置 = 実行番号 − それまでに挿入した差し込みバッチ数 とする。
  再開位置（チェックポイントの `batch_idx`）、`_current_batch_position`、supplement のラウンド位置、退役の判定は
  全てこの計画上の位置を使う
- supplement のラウンドは実行リストの後ろを計画から作り直すため、同じ境目ではラウンドを先に行い、その後に差し込む。
  ラウンドの作り直しで消える未実行の差し込みは作り直し後に再配置する
- 露出統計: 実行したバッチとして記録される。次のエポックの露出優先度にも反映される

## 共有キャッシュの管理

- 容量: builder の使用量計算に `inject.jsonl` のうち削除されていない投稿を加える
- 削除: 差し込みの投稿は、そのバッチを実行し終えたら削除の対象（supplement の退役と同じ扱い）
- 同じ投稿 ID を journal の未退役エントリや未完了の差し込みが参照している間は削除しない

## フェーズ

| Phase | 内容 | 状態 |
|---|---|---|
| I1 | リクエストキュー、API（送信・状態・プレビュー）、OpenAPI | 完了 (f7eb6eb63) |
| I2 | 学習側: 照合・選択・バッチ形成・境目での挿入・計画位置の分離・ステップ延長・露出統計 | 完了 (ce750140b) |
| I3 | 空きのある計画バッチへの充填とリクエスト間の相乗り | 完了 (7aedf48f6) |
| I4 | Danbooru の補充（fill / mix）、共有キャッシュの容量・削除管理 | 完了 (36df4b73e) |
| I5 | UI（学習モニターの差し込みパネル、タグ入力・プレビュー・状態表示） | 完了 |

## 検証

- 計画位置の分離: 差し込みの前後・途中でチェックポイントを保存し、再開位置と計画の照合が差し込みなしと一致すること
- supplement ラウンドとの同居、空きへの充填（バケット・重複の条件）、ステップ延長、露出統計への計上の単体テスト
- 実学習での確認はユーザー側で行う

# 共起に基づく条件付きタグドロップアウト（implied-tag dropout）

## 目的

キャラクターなどの特定的なタグ A と、それにほぼ常に付く広いタグ B（衣装、copyright など）が
共起すると、A 固有の見た目が A と B のどちらにも帰属しうる。

| 状況 | 起きること |
|---|---|
| A と B が常に同時に出る | A だけでは衣装などが出ない（顔だけ出る） |
| B の出現の多くを A が占める | B が A 固有の特徴を学習する（汚染） |
| 独立 dropout で A だけ落ち B が残る | A の特徴が B に流れる（現行のカテゴリ別 dropout で起きる） |

copyright も同じ構造をとる。P(copy|chara) ≈ 1 だが P(chara|copy) が高いのは主人公だけなので、
copyright は主人公の特徴を持ち、脇役は chara+copy で顔しか合わない。

いわゆるマルゼン式（トリガーに集約したい要素のタグをキャプションから消す）を確率的に行い、
A への集約と B 単体の学習を両立させる。決定的に消す場合の副作用（着せ替え不可、B がその画像群から
学習されない）は、B を確率的に残すことで避ける。

参考:
- [としあきdiffusion Wiki: LoRA/学習方法](https://wikiwiki.jp/sd_toshiaki/LoRA%EF%BC%8F%E5%AD%A6%E7%BF%92%E6%96%B9%E6%B3%95)
- [akiraU: LORA学習におけるマルゼン式とタグの付け方について](https://note.com/akirau338/n/nfa00a235fb98)

## 決定事項

| 項目 | 決定 |
|---|---|
| 計画の単位 | 学習に入るデータ全体。全データセット合算で 1 つの表を作り、全データセットに適用する |
| 件数の数え方 | 実際の学習出現回数（repeat / sample multiplier を反映） |
| パラメータの置き場所 | ラン単位（`TRAINING_DEFAULTS`）。データセット単位は opt-out フラグのみ |
| opt-out したデータセット | 統計には含める（B の意味の形成に寄与しているため）、適用だけしない |
| 既存のカテゴリ別 dropout | データセット単位のまま変更なし。implied dropout の前段に直列で適用 |
| 2 つの率の合成 | 補正しない。P(B 残る) = (1 − 独立率) × (1 − p_implied) |
| `keep_first_n` | 独立 dropout にのみ適用。implied dropout には適用しない |
| 常に保護 | アンカー自身、Rating / Quality、人数タグ |
| アンカー保護モード | 既定 off（現状維持）。opt-in で (a) 保護 / (b) 一括ドロップ |
| 既定 | 機能全体 off |

## 統計

アンカー A ごとに n_A、n_AB、n_B から次を求める。

- P(B|A) = n_AB / n_A
- lift = P(B|A) / P(B)
- share = P(A|B) = n_AB / n_B

B を A の従属タグとみなす条件（すべて満たす）:

- P(B|A) ≥ τ
- lift ≥ λ（`1girl`、`solo` など全体で多いタグを除外）
- n_A ≥ min_support
- 特定性の順序 A > B。階層は Character > Copyright > 低頻度 General。
  同階層では n_B > n_A のときのみ。copyright を理由にキャラタグを落とすことと、相互ドロップを防ぐ

アンカー候補のカテゴリは選択可能。General は件数が [min, max] の範囲のものをアンカー候補にする。
Artist は既定で対象外。対象から外すタグの除外リストを持つ。

## ドロップ確率

- 集約項: p_absorb = s · (L − τ) / (1 − τ)。L は A の画像数（重みなし）に対する P(B|A) の Wilson 下限
  （`confidence_z`、既定 1.96。0 で点推定）。n_A ≥ min_support も重みなしの画像数で判定する
- 汚染上限項（任意、ρ）: B の学習出現のうち A が占める割合を ρ 以下にする。
  p_share = max(0, 1 − ρ·(n_B − n_AB) / ((1 − ρ)·n_AB))
- p(A, B) = min(p_max, max(p_absorb, p_share))
- 1 枚に複数のアンカーがある場合は各アンカーからの p の最大

初期値案: τ = 0.6、λ = 3、s = 0.5、p_max = 0.8、ρ = off、min_support = 10。プレビューで実データを見て詰める。

## 処理順（1 サンプル）

1. カテゴリ順の並べ替え（既存）
2. 独立 dropout（データセット設定: 全体率 / カテゴリ別率 / `keep_first_n` / 人数タグ除外）
3. implied dropout: 手順 2 の後に残っているアンカーだけを条件に従属タグを落とす
4. シャッフル、正規化、キャプション全体の dropout（既存）

アンカー保護モード（独立 dropout で A が落ちる場合）:
- (a) 保護: 従属タグを持つアンカーは独立 dropout で落とさない
- (b) 一括ドロップ: A が落ちたら A の従属タグも落とす

乱数は `_caption_rng(item_path, epoch, "implied_dropout")`（`tag_dropout_per_epoch` の決定性に従う）。

## スケーラビリティとデータフロー

- 計数: Character / Copyright アンカーのペアは 1 パス目で数える。General アンカーを使うときだけ、
  単体件数でアンカー集合を確定した後に 2 パス目を行う。O(Σ アンカー数 × タグ数)。全ペア計数はしない
- 表は output_dir にキャッシュし、学習開始時に固定する（実装メモ参照）。学習中に streaming で入る
  concept supplement と Danbooru 増強のサンプルは統計に加えず、固定した表で処理する
- 適用口は `process_caption_with_tag_data`（と旧経路 `process_caption`）。本体、concept supplement、
  Danbooru 増強、`sample_occurrence` の全経路がここを通る
- 表の digest は各データセットの caption_config に入るため、resume 計画と concept 計画のハッシュに含まれる
- `text_encoding_mode = pre_encoded_cache` ではキャプションが固定されるため、有効化時に warning

## フェーズ

| Phase | 内容 |
|---|---|
| P0 | 高速経路と旧経路の不一致を修正（完了）: 全体率 0 のとき、高速経路は無効・旧経路はカテゴリ別率で有効だった。UI は全体率 > 0 のときだけカテゴリ別率を表示するため、旧経路を「全体率 0 = 無効」に揃えた。既存データセットに該当設定は無い |
| P1 | 共起統計モジュール（完了、`core/training/implied_tag_dropout.py`）: 2 パス計数、アンカー選定、表構築、逐次加算、JSON 化と digest。重みは呼び出し側が渡す（P2 で concept multiplier の期待露出数を渡す）。run185 の 10 データセット 241,259 件で計数 12.5 秒、表構築 3.8 秒（CPU） |
| P2 | caption_processor への適用（完了）: 処理順・保護・決定性、アンカー保護モード。実ドロップ件数のエポック別ログは未実装（表構築時のサマリのみ） |
| P3 | パラメータ配線（完了）: `TRAINING_DEFAULTS.implied_tag_dropout` → `openapi.yaml`（`ImpliedTagDropoutRequest`）→ Pydantic → YAML の train 節 → フロントエンド（Training Config の Implied Tag Dropout 枠、データセットの caption processing に opt-out） |
| P4 | プレビュー API と UI（完了）: `POST /training/implied-tag-dropout/preview`。学習開始時と同じスナップショット（`core/datasets/training_snapshot.py`）と concept 重みで数え、検索・並び替え・ページング付きの表を返す。計数は直近のキーで保持し、閾値等の変更では再計数しない |
| P5（任意） | 小規模データ向けに Danbooru 全体の共起を事前分布として使う（既存クライアント再利用） |
| P6 | 作家単位の根拠（完了）: `evidence_unit: artist`（既定）。P(B|A) をアンカーの作家グループごとの出現率の平均とし、Wilson 下限の n を作家グループ数にする |
| P7 | concept supplement への適応（完了）: 表を journal の位置 k で定義し、計画済みアイテムは T(pool_entries)、差し込みエントリはラウンド開始時の T(available) |

検証は単体テスト（確率式、処理順、決定性、保護）とプレビュー表の実データ目視に限る。収束確認の学習はしない。

## 実装メモ（P2）

- 表は `output_dir/implied_tag_dropout.json` にキャッシュする。キーは params の digest と入力 fingerprint
  （supplement 以外の (dataset, image_path, tag_data) と concept 設定の fingerprint）。supplement の増加では
  作り直さない。concept 計画の digest は `_caption_processing_config` を含むため、表が変わると concept ラン
  では再開時にエポック順序がバッチ 0 からやり直しになる。キャッシュはこれを再起動ごとに起こさないためのもの
- 重み: concept multiplier が有効なら、concept メンバーに multiplier の期待値（fixed は m、uniform_int は
  (min+max)/2）を掛ける。分類は `concept_batch_order._classification`（`expected_multiplicities`）を使う。
  refresh 専用アイテムは統計から除外
- 表の受け渡し: プロセス内レジストリに digest をキーとして登録し、caption_config には JSON の
  `implied_tag_dropout: {digest, anchor_protection}` を付ける（`attach`）。付与は `_process_cached_items`
  と Danbooru 増強（MOSS オンライン経路を含む）の設定生成箇所。未登録の digest はエラー
- 初回読み込みのキャプションは表の構築前に作られるため、有効化後に作り直す
- アンカーの判定は独立 dropout の後に残っているタグで行う。最も特定的なアンカーは他のアンカーの従属タグに
  ならないので、implied dropout で落ちたタグの特徴は常に残るアンカーが受け持つ

### 比較レビュー（P2）

| 機能 | 旧実装 | 新実装 | 状態 |
|---|---|---|---|
| 機能無効時のキャプション | 現行 | `from_config` が None、`attach` は設定の複製を返すのみ | ✅ 同等 |
| 独立 dropout | 現行 | protect 時のみアンカーを除外、落ちたタグを記録 | ✅ 同等（off 時） |
| 露出ごとの遅延解決 | `_caption_processing_config` | 同じ経路、digest 付きの設定 | ✅ |
| 旧経路（sample_occurrence） | シグネチャで引数を絞る | `implied_tag_dropout` 引数が自動で通る | ✅ |
| Danbooru / MOSS 経路 | 独自 config | attach 済み config | ✅ |

破壊的変更なし。リスク: 有効化した最初の再開で concept ランのエポック順序がやり直しになる（設計どおり）。

### 比較レビュー（P3）

| 機能 | 旧実装 | 新実装 | 状態 |
|---|---|---|---|
| 既存ランの YAML 読み戻し | キーなし | 既定値（enabled: false）でマージ | ✅ 互換 |
| データセットの caption_processing | 既存キー | `implied_tag_dropout_opt_out` を追加（既定 false） | ✅ 互換 |
| ConceptSupplementControls | 内部の入力部品 | `ListInput` / `NumberInput` を export のみ | ✅ 同等 |
| 統計モジュールの既定値 | dataclass のリテラル | `TRAINING_DEFAULTS` を参照 | ✅ 値は同一 |

検証: リクエスト → YAML → 読み戻し → 再検証の往復、params roundtrip / training schema / dataset defaults テスト、
フロントエンドの型検査と本番ビルド。

## 実装メモ（P4）

- 学習用スナップショットの読み込みを `train_runner` から `core/datasets/training_snapshot.py` に移した。
  `train_runner` は import 時に CUDA アロケータ設定と FP8 W8A8 無効化を行うため、API プロセスから import しない
- 計数に効く項目は `COUNT_FIELDS`（anchor_categories、general_anchor_max_share、min_support）と concept 設定。
  プレビューはこれとデータセット集合をキーに計数を 1 件保持する。`build_pairs` は計数と異なる COUNT_FIELDS を拒否する
- 読み込みは 1 件あたり約 30µs（ファイル存在確認を含む）。concept（約 20 万件）で 6.7 秒
- concept supplement の項目はプレビューに含まない（ラン外では journal が無いため）

## run185 シミュレーション（2026-12-02）

run185 の 10 データセット（約 55 万件、タグ付き 18.7 万件、concept 重み付き）で、キャラ 1 人のサンプルを
キャラの画像数の帯ごとに集計した。数値はキャプション中の implied dropout で落ちるタグの割合（期待値）、
括弧内は画像を半分ずつに分けて作った 2 つの表の従属タグ集合の Jaccard 一致度。

| 画像数 | 修正前（重み付き件数・点推定） | 修正後（画像数・Wilson 下限 z=1.96） |
|---|---|---|
| 10–19 | 9.0%（重み付き件数の帯） | 1.7% |
| 20–49 | 6.6%（0.23） | 2.5%（0.54） |
| 50–99 | 5.1%（0.51） | 2.9%（0.87） |
| 100–299 | 4.8%（0.72） | 2.8%（0.90） |
| 300–999 | 3.7%（0.89） | 3.0%（0.88） |
| 1000+ | 3.8%（0.89） | 2.8%（0.93） |

修正前は min_support と P(B|A) を multiplier 重み付きの件数で見ていたため、実画像 2〜3 枚のキャラでも偶然の
共起が従属タグになっていた。`normal quality` が tag_data 上 General だったため
保護から漏れていたのも修正した（正規リゾルバの特殊タグ定義 `tag_group_utils.special_tag_group` を使う）。

キャラの特徴ではない General タグも従属タグになる問題は、
P6 の作家単位の根拠で対処した（下記）。

## 作家単位の根拠（P6）

特定の作家の癖・出典の性質（成人向け構図、`comic` など）は、その作家の画像にしか現れない。キャラの特徴は、
そのキャラを描く複数の作家の画像に共通して現れる。そこで:

- 画像を作家タグの組でグループ化する（作家タグの無い画像はデータセットごとに 1 グループ）
- P(B|A) = A の作家グループごとの「B を含む A の画像の割合」の平均
- Wilson 下限の n = A の作家グループ数。作家が 1 人のキャラは根拠なし（落とさない）
- 計数は各画像に 1 /（そのアンカーのその作家グループの画像数）の重みを付けた共起数で行う。平均は
  その和 ÷ グループ数。メモリは共起カウンタと同規模、パラメータ非依存（プレビューの計数キャッシュが効く）

比較（落ちるタグの割合。括弧内は分割した 2 表の一致度）:

| 画像数 | run185 画像単位 | run185 作家単位 | 拡張（約 343 万件）画像単位 | 拡張 作家単位 |
|---|---|---|---|---|
| 10–19 | 1.7% | 0.5% | 1.9% | 0.6% |
| 20–49 | 2.5%（0.54） | 0.8%（0.49） | 2.7%（0.57） | 1.0%（0.55） |
| 50–99 | 2.9%（0.87） | 1.2%（0.85） | 2.6%（0.78） | 1.5%（0.79） |
| 100–299 | 2.8%（0.90） | 1.2%（0.90） | 2.6%（0.84） | 2.1%（0.85） |
| 300–999 | 3.0%（0.88） | 1.4%（0.82） | 2.6%（0.91） | 2.5%（0.91） |
| 1000+ | 2.8%（0.93） | 1.2%（0.86） | 2.5%（0.95） | 2.3%（0.94） |

- 成人向け内容・形式のタグ（計測用リスト）が従属タグになるキャラのペア: run185 231 → 1、拡張 1,979 → 13
- 作家 1 人のキャラ（20 枚以上）: 従属タグ 0（run185 230 キャラ、拡張 840 キャラ）
- 作家の多いキャラは画像単位とほぼ同じ表になり、多作な作家の偏りが均される（匿名ケースAの従属タグ確率 0.03 → 0.23）
- レーティング層別の一貫性（最小値）も試したが、内容タグは消えず変身前後などで本来の特徴を壊したため不採用
- 作家の少ないキャラ（匿名ケースB、作家 10）は本来の衣装も落とさない。データからは分離できないため保守側に倒す。
  件数の少ないキャラの補強は P5（外部の多数の作家）かデータの追加による

## concept supplement への適応（P7）

T(k) = 本体データセット + journal の先頭 k 件から作る表。journal は追記専用なので k から一意に再現できる。

- 計画済みのアイテム（本体と refresh pool）: エポック開始時の T(pool_entries)。表が変わるのはエポック境界のみ
- 差し込みエントリ: そのラウンドの T(upto)。ラウンドごとに journal の差分を加算する
- 作家グループ内訳の逐次更新は本体の画像が target_count 未満のアンカーのみ（補充の対象と同じ基準）。
  それ以外のアンカーは本体の統計で据え置く。タグ全体の件数（lift / share）は全件加算
- supplement エントリの重みは multiplier の期待値。退役エントリも統計に残す
- 再開時は保存済みの k と journal から同じ表を作る。本体統計の要約をキャッシュして起動時の再計数を避ける

### シミュレーション（run185 本体 186,685 件 + journal 15,797 件、正確な T(k) を毎回再計数）

補充対象 2,727 コンセプト（本体の画像数の中央値 7）:

| k | 表を持つアンカー | 平均作家グループ数 | T(全件) との Jaccard | エントリの落ちるタグ数 | 対象コンセプトの本体サンプルの落ちるタグ数 |
|---|---|---|---|---|---|
| 0 | 1,012 | 13.2 | 0.60 | 0.69 | 0.98 |
| 2,000 | 1,061 | 14.4 | 0.64 | 0.75 | 0.99 |
| 5,645 | 1,196 | 16.7 | 0.75 | 0.84 | 1.00 |
| 10,000 | 1,316 | 19.1 | 0.87 | 0.95 | 1.02 |
| 15,797 | 1,411 | 21.9 | 1.00 | 1.02 | 1.05 |

- 例: scaramouche（本体 14 枚・作家 12）→ +505 件で作家 238、`blunt ends` も従属に。manhattan cafe (creeping shadow)
  （本体 2 枚）→ +78 件で作家 61、`black hair`、`horse ears`、`necktie` など
- 更新間隔: (5645, 10000] のエントリで、エポック開始時の表と新しい表の差は平均 0.34 タグ（0.71 対 1.04）→ ラウンド単位で更新する。
  計画済みアイテムは差が小さい（0.98 → 1.05）→ エポック単位で足りる
- 近似: 本体 300 枚以上の 139 アンカーを据え置いた場合、確率が変わるのは 312 ペア（平均 |Δp| 0.012、最大 0.146）、
  エントリの落ちるタグ数の誤差は平均 0.007。正確な再計数は 1 回約 20 秒で、ラウンドごとには行えない

### 実装メモ（P7）

- 差し込みエントリの位置は、シミュレーションで仮定した `upto` ではなく、ラウンド記録の `available`（そのラウンドが
  読み込み済みの journal 件数）にした。`upto` は取り込むエントリが決まってから確定するが、露出のコピーはその前に
  作られる。`available` は記録済みで、再生時にも同じ値になる。取り込むエントリ（seq < upto ≤ available）は
  自身を含む prefix の表を使う
- `implied_tag_dropout.BaseSummary`: 本体の表・タグ全体の件数・本体の画像が target_count 未満のアンカーの
  画像ごとの (作家グループ, 重み, タグ) を保持し、`output_dir/implied_tag_dropout.pkl` にキャッシュ
- `PositionalTables.table(k)`: 本体の表をコピーし、journal の先頭 k 件に現れる低頻度アンカーだけを
  (アンカー, 取り込み件数) 単位で再計算した結果に置き換える。再計算は本体のそのアンカーの画像・本体の総数・
  そのアンカーの journal エントリだけから決まるので、T(k) は構築順に依存しない。lift / share の n_B と総数は
  「本体 + そのアンカーの journal エントリ分」
- キャプション設定は `{position, digest, anchor_protection}`。表は位置から作り直し、digest の一致を確認する
- 計画済みアイテムの位置付けは `BaseTrainer._attach_implied_position`（即時キャプションなら作り直す）。
  件数プレビューのコピーにも同じ位置を付け、計画キャッシュのキーを揃える
- 本体の統計から supplement データセットを除いた（以前は含めていて、キャッシュのキーと食い違っていた）

run185 での確認: 本体要約の構築 55 秒、pickle 80.8 MiB（再読み込み 0.4 秒）、詳細を持つアンカー 31,755（画像 353,948）。
journal の位置 400 件ごとの表構築は中央値 0.28 秒・最大 0.97 秒。順に作った表と新規に作った表の digest が一致。
T(全件) と正確な再計数の差は journal エントリで平均 0.008 タグ、本体サンプルで平均 0.006 タグ。

### 比較レビュー（P7）

| 機能 | 旧実装 | 新実装 | 状態 |
|---|---|---|---|
| supplement 無効時の表 | 単一の表 | 位置 0 のみ（本体の表と同一） | ✅ 同等 |
| キャプション設定 | `{digest, anchor_protection}` | `{position, digest, anchor_protection}` | ⚠️ 形式変更（有効化済みのランは無い） |
| 表キャッシュ | `implied_tag_dropout.json`（表のみ） | `implied_tag_dropout.pkl`（本体要約） | ✅ キーが変わり再構築 |
| ラウンドの記録・再生 | 変更なし | 取り込み時に位置を付けるのみ（digest の rows は item id のみ） | ✅ |
| 本体統計への supplement 混入 | 含んでいた | 除外（journal で扱う） | ✅ 修正 |
| 逐次加算 `add()` | P6 で削除済み | `PositionalTables` が担う | ✅ |

既存テストの失敗: `concept_plan_cache_test`（他テストと同時実行時）と `concept_priority_integration_test`（5 件）が
「CUDA 初期化済み」で失敗するが、HEAD の worktree でも同じ失敗であり、今回の変更とは無関係。

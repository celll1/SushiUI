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

保留: キャラの特徴ではない General タグも従属タグになる。

# Conceptの露出履歴優先と自然言語caption照合

この機能は画像生成モデルの `concept_batch_order` を拡張する。既定では従来の順序と
単語境界照合を維持する。タグ分類器・VAE単独学習・音声／動画への対応を増やす機能ではない。

## 設定

既定値の正本は `backend/api/param_defaults.py` の
`TRAINING_DEFAULTS["concept_batch_order"]`。API・YAML・プリセット・編集画面は同じオブジェクトを使う。

```yaml
concept_batch_order:
  enabled: true
  category: character
  min_items_per_concept: 8
  exposure_priority: least_mean
  match_natural_language: true
  caption_match_mode: script_aware
  caption_auto_discover: true
  caption_aliases:
    example_character:
      - Example Character
      - 例示キャラクター
```

| 設定 | 既定 | 動作 |
| --- | --- | --- |
| `exposure_priority` | `off` | `least_total`: 累積sample passの少ないconceptを優先。`least_mean`: 累積値÷現在の該当画像数を優先。画像単位の観測passを第2優先度にする。 |
| `caption_match_mode` | `word` | 従来の単語境界。`script_aware` は索引を用いた文字列照合と、日本語の境界・組版記号への対応。自然言語照合が有効な場合だけ作用する。 |
| `caption_auto_discover` | `false` | 選択カテゴリの現在の分類済みタグと `include` から照合名を追加する。補助tags captionも参照する。自然言語照合が有効な場合だけ作用する。 |

`min_items_per_concept` は従来どおり適用される。対象数未満・未一致の画像は通常データに
なる。一般タグ全体を自動的に均等化する機能ではなく、選択した Character / Artist が対象。

## 優先順序と履歴

変更するのは順序であり、学習回数・batch size・caption・bucket・replayの総数・epoch長・
optimizerを変更しない。元計画の通常データのバッチと位置を保持する。優先度が低い画像を
捨てたり、優先度が高い画像に新しい反復を追加したりしない。完全なepochを最後まで流した
ときの露出差自体を解消する機能ではなく、途中停止・新epochでの提示順の偏りを緩和する。

同一画像がbase・multiplier・replayとして複数回現れる場合、関連するバッチを連結成分として
まとめる。各成分内の元の順序を保持して成分を並べ替えるため、追加提示がbaseを追い越さない。
バッチの混合・再組立ては行わない。packedな混合conceptを含む成分の第1優先度は、含まれる
conceptのスコアの平均、第2優先度は含まれる画像の観測passの平均。最後は元の位置で安定化する。
大きい連結成分は個別画像だけ動かせない。この制約を守るため、常に個々のconceptの厳密な
昇順になるという保証はない。

`focus_batches`、境界swap、replay間隔、packing窓は最初に元計画を作るために使用する。
優先順序を適用した後のfocus/replay間隔は変わり得る。成分に含まれる各occurrenceのsegment・
caption RNG・member provenanceは保持する。packing統計は優先並べ替え前のpacking段階の値。

成功したbackwardで使った画像のpassを数える。MNT・倍率・replayはそれぞれ加算し、スキップした
処理は加算しない。画像履歴のキーはdataset IDと既存の安定source identityのSHA-256。
新しい履歴にローカルパスは書かない。canonical source identityを提供するMOSS onlineは保存先を
移しても同じキーになる。通常のローカル画像の移動・dataset IDの変更・同じパスの内容差し替え
までを同一画像として自動解決するものではない。画像内容を毎回読み込むハッシュ処理も加えない。

画像履歴は優先機能を初めて有効にした時点から開始し、その開始stepを保存する。一度作った
履歴はオプションをoffに戻しても保存・継続する。古いcheckpointの画像履歴を遡って捏造しない。
観測passが0／不明でも、導入前に未学習だったという意味ではない。履歴のCharacter / Artistを
後から取り違えて使う変更は拒否する。

既存のconcept累積値は保持する。画像を削除しても過去のpassを引かない。`least_mean` はこの
累積値を現在の画像数で割るため、現在の個々の画像の真の過去学習回数とは異なる。なくなった
conceptの現在対象数は0に更新し、履歴は保持する。例えば1,000画像／1,000passと10画像／10passは
どちらも正規化値1だが、total方式なら後者を先にする。

## 保存・再開・データセット変更

epoch開始時に決めたpermutationを `concept_batch_plan.exposure_priority` に保存する。
version・epoch・方式・元計画digest・画像履歴開始stepに結合し、同epochの再開ではこの決定を使う。
再開時点で累積値が増えていても、完了済み位置へ別の順序を当てはめない。欠落、不正な置換、
通常データの移動、sourceの提示順逆転は拒否する。

一時的なstartup plan cacheは履歴に依存しない元計画だけを保存する。再開順序の権威は
checkpointでありcacheではない。previewのbatch数を求めるために将来の露出履歴を予測しない。
優先適用が並べ替えだけなので、既存のcount previewをそのまま使える。

データセット変更時は既存の再開方針を守る。`existing` は新epochの計画を作り、累積step・
optimizer・露出履歴を保持する。`strict` は変更を拒否する。オプション自体を変える時も既存の
設定hash／epoch境界の条件を守り、途中cursorを新設定へ移植しない。
MOSS onlineの保存済みepochは元のsourceと不変journalの一致も必要で、実行中の入力変更を
新たに許可するものではない。

データ追加とオプション有効化を同時に行う `existing` 再開は、保存fingerprintから画像集合の
変更を証明できる場合だけ、新epochへ移行できる。通常の非packed plan v1/v2、またはepoch途中でpackingへ切り替えていない（`start_batch` 0の）packed plan v3で、保存・現在の
GASが1、MNT一致、正常なcursor、pending勾配・runtime・ledger・online journal・cropなしが必要。
global step・optimizer・既存concept履歴とseedを保持し、旧cursor/permutationを新計画へ移さない。
同じデータのepoch途中、strict、複雑な継続所有の変更は従来どおり拒否する。
優先適用時のmode・移動batch数・履歴開始step・NL設定・CPU時間は `[ConceptPriority]` に記録する。


`rebase_remaining` と優先順序の併用、および `tail_packing_resume_policy: remaining` による
途中packing移行と優先順序の併用は明示拒否する。完了済みprefixの保持を別の計画台帳が所有する
ため、epoch全体のpermutationと同時に変更する継続証拠をまだ実装していない。
既存の非優先 `rebase_remaining` やpacking移行を削除・弱化しない。

## 自然言語の照合

標準の正規化はUnicode NFKC、casefold、underscore→空白、連続空白の整理。
concept名（tag由来のkey）は、さらに括弧をcaptionと同じエスケープ形式にそろえる（`normalize_tag_for_output`、
例: `haruna \(kancolle\)`）。生成時の強調構文がエスケープなしの括弧を使うため、エスケープ形式だけがtagを
一意に表す。`haruna_(kancolle)` や `haruna (kancolle)` と書かれたtagも同じconceptになる。
自然言語captionとの照合では、名前とcaptionの両方のエスケープを外して比べ、エスケープ形式のkeyを返す。
エスケープなしの名前で記録した以前のexposure履歴と補充journalは、読み込み時にエスケープ形式へ統合する。
従来の `word`＋自動発見offの経路とplan digestは維持する。
新しい索引経路はcaptionの各開始文字から名前trieを検索し、全別名を毎caption走査しない。

`script_aware` はダッシュ類を空白に、組版上のapostropheを通常のapostropheへ正規化する。
`EXAMPLE_CHARACTER`、`Example–Character`、全角英数字を対応する名前へ照合できる。
`ExampleCharacter` を `ExampleCharacterExtra` の一部分として照合しない。漢字・カタカナで始終する名前は隣接する
ひらがなを許容し、`例示キャラクターが走る` にも対応する一方、`偽例示キャラクター` や `例示キャラクターオ` は拒否する。
これは形態素解析ではない。ひらがなだけの名前、漢字が連続する文や特殊な綴りは明示別名と
captionの確認が必要。同じ正規化別名を異なるconceptへ割り当てる索引設定はエラーにする。

姓名の逆順、日本語名、別人の同名、作品別の接尾辞は意味から推論しない。必要な綴りを明示する。
自然言語しか存在しないデータセットで分類タグもない場合は、`include` または `caption_aliases`
で名前を指定する。外部の人物辞書・LLM・画像認識・ネット接続は使用しない。
否定文や引用も文字列があれば一致するため、意味上その人物を描写する証拠とは限らない。

学習に選ばれた自然言語のraw captionと、補助natural_language captionを照合する。
自動発見時は補助tagsのカテゴリ情報から名前も取得する。補助captionはsnapshot/cache keyに
含まれ、初回読込とepoch reloadの両方で取得する。分類用にcaptionを書き換えず、dropout後の
文字列で所属conceptを変えない。

## 共有と個別所有

| 処理 | 実装 | 理由 |
| --- | --- | --- |
| 名前正規化・新しい照合・必要補助caption種別 | 共有 `concept_matching.py` | アーキテクチャのtensor計算に依存しない。既存単語境界は互換経路として残す。 |
| 画像履歴・露出集計 | 共有 `concept_exposure.py` | 成功した学習passの会計とcheckpoint状態を一か所で管理する。 |
| バッチ成分・優先permutation | 共有 `concept_priority.py` | source順序・通常データ固定・履歴結合の制約を共通化する。 |
| 最終適用とcheckpoint照合 | 共有 `BaseTrainer` | 全画像handlerの実際の実行列とcursorがここで確定する。 |
| オンライン画像の不変journal | MOSS ownerから共有優先処理を呼ぶ | journalが実行順を保存する前に優先処理する必要がある。再開時はjournalに結合した実行batch数を照合する。 |
| API/YAML・設定画面 | 共通recipeと小さいcontrolled UI | 既定値、型、プリセット、明示off/falseを統一する。 |

共有のconcept ordering対応15画像アーキテクチャに配線する。LTX、MiniMax-H3、ACE-Step、YuE2、
VAE-only等は既存の拒否を維持する。各アーキテクチャのmethod・conditioning・cacheの制限も残る。

## 検証とGPU受け入れ

先行[CPU監査](../audits/CONCEPT_HISTORY_PRIORITY_CPU_2026_10_28.md)の351件に加え、
追加重点CPU91件と一括[GPU監査](../audits/CONCEPT_HISTORY_PRIORITY_GPU_2026_10_28.md)を完了し、
実装をmainへ統合した。run185はstep139399で停止holdを維持し、元設定・重み・momentsを変更しない。
サーバー再起動とブラウザー受け入れは未実施。既定OFF／legacyを維持する。

| 項目 | 実証と境界 |
| --- | --- |
| Anima native／run185 hybrid | 公式重み、合成512入力で共有計画が駆動する実学習・負荷を比較。prefill／DB／通常worker全体を含まない。 |
| 固定priority保存→再開 | Anima hybridは942 named moments／CNN eps1e-10から同じsuffix・入力・loss・重み・momentsが一致。probe-only math attentionとstep seed固定。 |
| MOSS Full／LoRA／ReLoRA／Control | 小型実CUDA trainerのcheckpoint／runtime／GAS・MNT再開で入力・ノイズ・重み・moments・露出がbitwise一致。公式MOSS重みの品質保証ではない。 |
| 新epochのデータ追加 | CPUで旧履歴保持と新concept優先。実データの変更・本番復旧は行わない。 |
| 他の構造・method・online／packed | 既存CPU証拠と拒否契約を維持。全公式重みの物理GPU受け入れには外挿しない。 |

優先段階は今回の小規模入力で約0.24～0.38ms、露出record約0.14～0.17ms。
allocated差2MiB以内、reserved差最大32MiB。
固定arm順序・異なる提示順の短い測定から速度優劣は判断しない。大規模履歴の定期JSON書込は
別の負荷であり、全データ初期化の追加時間をこの数値で保証しない。
収束・画質改善は同一予算／複数seedの別検証が必要。実データ画像・実生成例の閲覧やコミットは行わない。

[2026-10-28 本番有効化監査](../audits/CONCEPT_PRIORITY_PRODUCTION_RESUME_2026_10_28.md)に、追加36,304件を含むrun185の新epoch、word自動発見でのNL照合、sample shift1.0、実更新・実負荷と許可差分を記録する。

# Concept露出優先・自然言語照合 GPU監査

2026-10-28。一括GPU受け入れを完了し、実装 `128ad6c0c` を最新mainの
`ef830a7f4` からff-onlyで統合した。run185はユーザー指定どおりstep139399で停止を維持。
本番のstart/stop、backend/frontend再起動、設定変更、実データ画像の閲覧は行っていない。

[実装仕様](../guides/CONCEPT_HISTORY_PRIORITY.md) /
[計画](../plans/CONCEPT_EXPOSURE_PRIORITY.md) /
[先行CPU監査](CONCEPT_HISTORY_PRIORITY_CPU_2026_10_28.md) /
sanitized receipt（非公開証跡）

## 検証範囲

- RTX 6000 Ada 48GB、インストール済みrepo venv。すべて合成RGB入力。
- 実Anima nativeと、run185の保護済み139399 hybrid重み／named optimizerを使用。
  512×512、FP32重み・BF16 autocast、既存のgradient checkpointing方針で実forward／backward／clip／AdamW8bit更新。
  共有分類・計画・露出集計を呼ぶ専用driverで、DB、通常worker初期化、prefill、生成画質を測るものではない。
- 小型MOSS／Qwen／Flux2-VAEは実BaseTrainerのFull／LoRA／ReLoRA／Controlを使用。
  8step連続とstep2から6step再開。Full／LoRA／ControlはGAS3・MNT2、ReLoRAはGAS1・MNT1。
  通常のcheckpoint／optimizer／runtime／未完了勾配の保存・復元を通した。
  小型fixtureの結果を公式MOSS重みの品質・速度の保証にはしない。
- 実GPU学習の優先方式は `least_mean`。`least_total`、packed、オンラインjournal、
  Iris、データセット変更方針の広い組合せは先行CPU351件と追加CPU91件の限定証拠。

## 動作と同値性

| 項目 | 結果 |
| --- | --- |
| 露出優先 | cat=100、dog=50、alice=0の明示した合成履歴から少ないconceptを先に実学習。背景位置・元バッチ・source occurrenceの順序は共有計画の制約を維持。 |
| 自然言語 | 全角大文字Kitty、組版ダッシュDog–Hero、日本語「アリスがいる」を対応するconceptへ分類。タグ形式と自然言語形式を混在。補助tagsで名前を発見し、captionを書き換えない。partial-name拒否もCPUで照合。 |
| 新epoch | 既存履歴を保持し、追加した新conceptを先頭にする共有計画をCPUで確認。本番データ変更／本番再開は行わない。 |
| Anima hybrid再開 | step2の専用cutpointから同じepoch decisionとsuffixを復元。942 named状態復元・0 fresh、CNN eps=1e-10、194 FP32 CNNテンソル。モデルstate945テンソル（buffer含む）、optimizer 4,480テンソル、入力・loss・露出履歴が連続実行とbitwise一致。 |
| MOSS実トレーナー4方式 | 入力・ノイズ・重み・optimizer・露出履歴・epoch decisionがすべてbitwise一致、差の最大値0。GAS未完了位置からの復帰を含む。 |
| 解放 | 3子processそれぞれallocated/reservedとも0、その後全GPU子process終了を確認。 |

Animaはprobe内だけSDPA math／決定的演算を使い、stepごとのseedも固定する。
Animaの専用cutpointはモデル・named moments・露出・順序の比較用で、通常workerのRNG復元を
丸ごと証明するものではない。実worker側のRNG／ノイズ／pending gradients復元はMOSSの検証範囲。
本番のattention、決定性設定、seed、学習設定は変更していない。独立したFlash backwardの
全trajectory一致や、他の全公式モデルでの数値同値性を主張しない。

## 処理負荷

各arm8更新の最初2更新を除いた6更新の中央値。共有計画が選んだデータの順序はOFF/ONで
異なる。context長を揃え、画像・captionのencodeと入力hash・checkpoint IOは反復時間から除外。
両armとも既存画像履歴を保持する条件で、freshな履歴なしOFFとの比較ではない。
計画時間はepochごとのCPU処理、VRAMは当該processのPyTorch allocator peak。

| 構造 | OFF反復 | ON反復 | allocated GiB OFF / ON | reserved GiB OFF / ON | ON優先段階 |
| --- | --- | --- | --- | --- | --- |
| Anima native | 0.487398s | 0.518464s | 11.955975 / 11.956707 | 12.083984 / 12.076172 | 0.240ms |
| Anima hybrid | 0.664226s | 0.612639s | 20.086748 / 20.085039 | 20.921875 / 20.953125 | 0.383ms |

反復差はnative約+6.4%、hybrid約-7.8%だが、固定arm順序・少数反復・入力順の違いがあるため
速度の優劣や高速化率として採用しない。優先化は提示順を制御する機能。
露出recordのCPU中央値はnative 164.0µs、hybrid 142.6µs。
allocated差は2MiB以内、reserved差は最大32MiB、小型MOSSのallocated peakは最大68.29MiB。
Animaの観測RSS最大はnative/hybridで7.43GiB / 24.76GiB。比較用CPU重み・moments・mmapを含む
driverの値であり、本番追加RAM量ではない。

先行CPU測定は2,000名／1,000captionの分類1.235590→0.011266s、20,000画像／
19,000バッチの優先処理0.357466s。permutation 122,069bytes、画像履歴1,420,043bytes。
今回の小規模GPU測定から、大規模履歴の定期JSON書込や全データprefillの負荷は確定できない。

## main整合・保持

追加重点CPU91件成功。先行CPU351、frontend93、型検査／分離build成功のsource SHAを再照合。
候補とmainの両方で変更15ファイルpy_compile、11モジュール実import、CUDA未初期化を確認。
OpenAPI／既定値／UIの編集・プリセット・明示off/false／分類用補助captionの初回・epoch再読込を
source reviewし、最新mainと競合なし。既定はOFF／legacyのまま。

mainの初回import後のraw SHAガードは、新規ファイルのWindows checkoutによるCRLF/LF差で停止した。
実importのエラーではない。元ログを保持し、候補の記録済みraw SHA、mainの実raw SHAと、
CRLFだけをLFへ正規化した全内容の一致を再照合した。両ハッシュと対象ファイルをreceiptに記録する。

run185の重み・optimizer・state SHA、元params／sample／YAML、現在のモデル・生成設定を
read-onlyで照合し不変。ownerのfrontend `.package_hash` bytesを保持してff-only統合した。
backend再起動／新しいTCP API公開／ブラウザー操作は本タスクでは行っていない。
旧backend schemaでは新UI項目を隠す既存互換ガードを維持する。

承認済みの完了済み分離build `.next` 2ディレクトリだけをfresh dry-run後に削除。
394ファイル、657,715,698 logical bytes（約0.613GiB）。対象外7,759ファイルのSHA一致を確認し、
設定・ソース・ログ・画像を保持した。新しいGPU cutpointや本番保護sourceは削除していない。
実画像・実生成例・ローカル絶対パス・生の本番captionはコミットに含めない。

画質・収束改善、全15公式画像アーキテクチャのGPU受け入れ、MOSS公式online／packedの
物理GPU比較は今回の承認範囲に含めない。設定と共有／個別所有の理由は実装仕様を参照。

# Concept露出優先・自然言語照合 CPU監査

2026-10-28。以下はGPU検証前に確定したCPU受け入れ時点の記録。
後続の[GPU監査・main統合](CONCEPT_HISTORY_PRIORITY_GPU_2026_10_28.md)を参照。

CPU実装・検証を完了。独立branchの受け入れであり、main／稼働backendへの適用と
GPU・ブラウザー受け入れは未実施。run185はstep139399の停止holdを保持し、元のモデル・生成設定・
params・sampleのread-only比較は不変だった。実データ画像は読まず、実生成例はコミットしない。

[実装仕様と設定・GPU待ち項目](../guides/CONCEPT_HISTORY_PRIORITY.md) /
[事前計画](../plans/CONCEPT_EXPOSURE_PRIORITY.md) /
sanitized receipt（非公開証跡）

## 実装と検証

| 項目 | 結果 |
| --- | --- |
| 最終CPU | 351件成功。変更ファイルのpy_compileと実import成功、CUDA未初期化。 |
| 共有計画 | OFFのgolden digest、全画像coverage、背景の元位置、各sourceの提示順、固定／一様倍率、replay、packing、count preview、cacheとRNGを確認。 |
| 履歴・再開 | 部分的な旧履歴、hashed画像ID、現在対象数、epoch固定permutation、壊れた決定の拒否、データ変更時のstep／optimizer／履歴保持を確認。 |
| 実CPUトレーナー | 小型MOSS Full／LoRA／ReLoRA／Control、Iris Full／LoRAで保存→再開suffixと入力・重み・momentsを既存fixtureの許容値で比較。GAS／MNT、解像度変更、オンラインjournalにも限定証拠あり。全公式モデルの数値・画質を承認するものではない。 |
| 公開設定 | 4学習methodの実ASGI create／edit→YAML preflight、既定値／OpenAPI整合、unsupported architectureの拒否、キャッシュ復元を確認。実TCP上の新API公開は未実施。 |
| 自然言語 | 大文字・全角・空白、組版記号、日本語助詞、部分名拒否、別名衝突、カテゴリ別の自動発見、補助caption、自然言語のみの学習、rare閾値、caption不変を確認。意味推論・誤字補完ではない。 |
| Frontend | controlled UI／プリセット／明示off・falseを含む93件成功。型検査0、本番分離build0。初期値・復元・submit／API型をsource review。既存schema fetchのcancel処理を保持。ブラウザーは未実施。 |

## オンライン再開で発見した既存不具合

広域候補は341件成功・オンライン2件失敗だった。同じ2ケースは未変更mainでも失敗し、
優先機能を無効にした状態でも再現した。元画像3バッチ、concept基本計画8バッチ、オンラインを
含む実行19バッチを区別せず、checkpointの19を生データ側の3と比較していた。

MOSS ownerが検証済みcheckpoint/journalのtotal_batches・concept state・epoch・保存batch数を
照合して実行数を返すよう修正した。元データfingerprint、設定signature、journal SHA、再生成した
入力・順序の比較は残した。修正後は優先ON/OFF・全4学習方法・解像度curriculumを含む12件の
実オンライン継続が成功し、最終広域検証も成功した。条件の緩和による成功ではない。

初期のintegration検証では一時出力の親ディレクトリ作成漏れによる12 setup errorがあった。
実装不具合と混同せず、検証driverを修正してfresh出力へ再実行した。旧ログ・失敗履歴はlocalに保持。

## 合成CPU測定

GPUや実学習の速度ではない。3回の中央値、同じprocess内のwarm filesystem／Python条件。
別名の組立てと分類hash生成を含む。測定中に他の本タスクのテスト／buildを重ねていない。

- 2,000名・1,000caption: 従来 1.235590s → 索引方式 0.011266s。
  この合成入力の分類結果・分類digestは一致。日本語や表記正規化の動作差を全て同値と主張しない。
- 20,000画像・19,000実行バッチ: 優先段階 0.357466s。
  バッチ集合と背景位置は同一。permutation JSON 122,069bytes、
  画像履歴JSON 1,420,043bytes。実データでのRAM peakやGPU VRAMは未測定。

## 採用範囲

既定は従来動作を維持する。共有15画像architectureに配線し、MOSS journalの所有境界だけ個別に
共有処理を呼ぶ。LTX／MiniMax-H3／ACE-Step／YuE2／VAE-only等の従来拒否は維持。
priorityとremaining-data ledger再配置、および途中packing移行の同時変更は拒否する。
設定をrun185へ書き込まず、GPU待ち項目はguideにまとめた。

# Portable TE identity / store reuse — 2026-10-28

## 実装結果

AnimaのFull／LoRA／ReLoRA保存に、実ロードした外部Qwen3のportable参照を追加した。
local pathをcheckpointへ書かず、完全SHA-256と、確認できた場合だけ公開HF出所を記録する。
生成とFull／adapter resumeは保存参照を優先する。未配置なら既存モデルを解放する前に
明示TE選択を求める。別形式への再packや未知の互換品を同じweightとみなさない。

モデル未ロードでも使えるAnimaの明示TE入力を追加し、API／OpenAPI／TypeScript／
環境ローカルの選択復元を揃えた。既存のAPI parameterを再利用し、新defaultは追加していない。
個別／共通の所有と理由は[実装仕様](../guides/PORTABLE_TE_PROVENANCE.md)を参照。

共通TE storeは配置済みcomponentをその場で借用する。既定Gemmaの自動借用は
公開配布digestとの一致を必要とし、新規downloadは固定版の1つのweight形式だけ取得する。
既存の異なる完成済みstoreや、過去の重複weightを上書き・削除しない。

## CPU・frontend受入

| 確認 | 結果 |
|---|---|
| 新規重点＋Anima既存整合検証 | 77成功、exit0 |
| 全選定CPU回帰 | 166成功、5skip、既存4失敗でexit1 |
| 未変更mainのH3対照 | 21成功、同一4失敗 |
| backend compile／API実import | 成功、CUDA未初期化 |
| frontend contracts | 91成功、exit0 |
| frontend型検査／分離production build | 両方exit0 |
| ブラウザー／実GPU生成 | 未実施。稼働backend・UIを変更していない |

4失敗は既存H3 fixtureの不完全なsafetensors headerをMOSSの既存識別経路が読むもの。
node IDを検証JSON（非公開証跡）に保持し、全件成功とは扱わない。
初回検証では新規fixtureのパス作成不足、環境のStarlette/httpx不整合、他architectureの
split配置をAnimaと見なす実装不備があった。fixture、ASGI検証入口、Animaの内容判定を修正し、
新規失敗を解消した。元のlogはignored localに保持し、既存testの許容差やgateは緩めていない。

## 実配置Qwen3のCPU計測

同じ実ファイル（1,192,135,096 bytes）のSHA-256が公式配布値と一致し、
公開repo／固定commit／相対pathを含む参照を生成した。初回のstream hashは
0.8985秒、索引からの再解決は7.89ms。
warmではweight本文の再読込を禁止した状態で成功した。tensor model作成0、CUDA未初期化、
copy0／download0で、元の配置を借用した。小さい索引は552 bytes。
これはこの環境の単一fileでの観測であり、全ストレージ・全モデルの速度保証ではない。

run185はstopped139399を維持。前後でparams、sample、生成設定、現モデル、ownerの
package hashが一致した。本番checkpointのmetadata書き換え、stop/start、backend restart、
main反映は実施していない。既存139399はlegacy参照なしのままで、公開後の次回保存から記録する。

## 検証境界・保持

移動／rename、不一致／欠落、明示代替、HF blob、shard欠落、並行writer、Windowsの
mtime復元書き換え、保存参照のprivacy、Full／LoRA保存、adapter resume、HTTP400と
既存モデル保持をCPUで確認した。Gemmaは公開file metadataと小型fixtureによる検証であり、
5GBの実weightを新規取得したり、PiD/Gemmaの実GPU品質を確認したものではない。

TEのtensor演算は変更していないが、branch公開後の実モデルload／Generate／UI操作は
別の受入である。run185を再開する操作は今回の依頼に含めない。

設定・source・全検証log・失敗履歴・本番read-only証跡をignored localに保持した。
実生成例やprompt本文、実在端末のpathをcommitに含めない。不要build出力は測定して
削除候補にするだけで、新しい削除は行わない。

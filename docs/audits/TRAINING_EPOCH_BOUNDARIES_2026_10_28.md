# Training Monitor epoch表示・境界修正（2026-10-28）

run185はデータ追加後、global step139399とoptimizerを維持したまま、
新しいデータ計画のepochを0（表示1）から開始していた。旧表示はこのローカル
番号だけを示し、旧グラフは同じepoch番号をまとめて現在の最終stepに線を引いていた。
そのため新しい周回と前の区間を区別できなかった。

修正後は、確認されたデータ変更を表示epochの区切りとして扱い、
`Epoch: 2 · Dataset 2: 1 / 20`と区別する。前区間の全データを完走したとの
意味ではない。学習のepoch予算・sampler・scheduler・weights・optimizerは変更しない。
今回の実ログ・DBを読み取り専用で照合し、step139399のdataset_reset境界を復元した。

境界線は水色の破線、再開線は橙色の実線とし、同じstep・近接pixelでは
水色を太くして両方を表示する。ラベルは上端と下端に分け、右端では内向きにする。
未完了epochの移動する終端線を廃止し、再開checkpointと最初の更新の1step差による
架空の追加resume番号も除いた。

| 検証 | 結果 |
|---|---|
| epoch/API CPU回帰 | 最終24件成功（legacy/run-owned DB、reset/通常再開/rollback/疎なmetrics） |
| 既存学習bookkeeping/進捗回帰 | 49件成功 |
| 新SVG/monitor回帰 | 16件成功、同一座標の2色・2ラベル・tooltipを実SVGで確認 |
| frontend契約 | 98件成功（新しい5件も標準コマンドへ統合） |
| backend compile/import | 成功、CUDA未初期化 |
| frontend型/分離build | 最終版ともexit0、型診断0、lint/type省略なし |
| ブラウザー | 既存タブはログイン画面。認証後の実UI確認は未実施 |
| 本番 | run185継続、step141887・有限loss・設定不変。stop/start/backend restartは0回 |

新backendの反映は次回の承認済み再起動まで保留。したがって実ブラウザーでの
表示反映完了を主張しない。APIのcurrent_epochは従来どおりデータセット内の番号であり、
追加epoch_contextが表示側の区別を提供する。GPU試験や再開試験は不要な表示変更。

保守上の共有範囲と欠けたログの扱いは[仕様書](../guides/TRAINING_MONITOR_EPOCHS.md)、
測定した境界・実行状態は機密情報を除いたreceipt（非公開証跡）。
実画像、caption、ローカルdataset/modelパスはコミットしない。

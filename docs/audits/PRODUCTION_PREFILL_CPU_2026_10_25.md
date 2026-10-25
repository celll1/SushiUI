# 本番prefill遅延の調査・CPU実装 — 2026-10-25

run185を止めず、最新main`338624748`から別branchで計画`ff26db4b7`を先にコミットした。候補はCPU段階で、main統合/GPU検証は未実施。

| 初期化区間 | 前回step71865 | 今回step72982 |
|---|---:|---:|
| 同じ256-batch枠のtext/latent処理件数 | 497 | 623 |
| latent bufferのsource key数 | 220 | 254 |
| VAE実encode（cache miss） | 219 | 254 |
| VAE cache hit | 278 | 369 |
| latentのinclusive span(s) | 91.468 | 123.691 |

処理件数は25.35%、実VAE encodeは15.98%増えた。resume cursor適用後の先頭256batchが異なり、batch内件数も変わる。loopの進捗表示では約88→123秒で、件数正規化後にも約11.5%の差が残るが、秒丸めの表示であり原因の内訳ではない。旧scopeは転送を含み、新scopeは外側parentへ転送を移している。cache missはsource数にほぼ対応し、eviction数507→702だけでVAE cache thrashingとは判断できない。旧ログには処理画素数/decode/前処理/転送/kernel別の証拠がなく、残差は新計時と同条件GPU検証で切り分ける。

## 候補とCPU受入

共有startup ownerへ件数/source/画素/shapeとhost処理時間の集約ログを加えた。text側はcaption件数・encode・結果CPU転送、latent側はdecode/前処理/key/cache/encode/転送を記録する。最終レビューで空だったtext集約を接続し、正常/例外/停止時の実prefill blockで検証した。1枚先行CPU decodeは元PIL metadata、消費順、crop RNG、scalar encode・posterior samplingを維持し、停止確認・例外・unused image/threadの解放を行う。FP32 host fingerprintはコピーした入力と同値singleton viewに限定し、既存posterior cache/producer invalidationを残す。対応する4 family以外と入力を再構築するnative pathは元のキーを使用する。[共有/個別ownerと理由](../guides/PRODUCTION_PREFILL_ANALYSIS.md)を参照。

最終ソースの広域CPU **377件**と重点 **65件**が成功（重複あり）。JPEG/PNG/RGBA/palette/WebP、先行decode上限・停止前I/O・例外順序、uploadのCPU copy simulation、4D/5D singletonとchannels-last、mutation/replace/native引数fallbackを含む。変更前commitの実`encode_image`に対する12条件でpixels/crop/micro-conditioning/RNGと次のAdamW weight/momentsが完全一致した。GPU uploadの物理同値性は未確認。

backend4moduleのpy_compile・実importとAPI importがCUDA未初期化で成功。frontend/API/default変更なし、型検査exit0。frontend buildは同一sourceの既存受入を利用し、新規build/ブラウザー操作は行っていない。生成censusは19handler/414defaults/24groupsを再生成・照合した。

合成JPEG8 source・32 occurrenceのdecode＋CPU resize/normalize/hashを旧/新交互3反復で計時し、warm中央値 **0.629852→0.441112s（29.97%短縮）**、pixels hash一致。torch importなし。GPU待ちや生成・学習全体の効果へ換算しない。

検証補助`inspect.py`が標準moduleを隠した起動失敗は改名して解消した。最初の相対パス改名も対象違いで失敗したため絶対パスで修正。失敗ログは保持し、最後は実import/全検証を通した。これらはGET/CPU処理のみでrun185操作はない。

## 本番と保管

run185はstep 73494→**74006**、有限loss 0.06728676で継続。元params/sample/YAMLとCNN eps=1e-10が一致し、lifecycle POSTは0。候補はmainに未適用。

承認済み比較参照 **2ファイル / 12,914,688,991 logical bytes（約12.03GiB）を削除**。fresh resolved-path/process/dependency/SHA確認の後、他の68ファイル（設定/source/log/画像/cache/receipts）を前後SHAで保持した。保護本番source、旧CPU証跡、共有cache、worktreeは維持。

後続は[固定GPU queue](../decisions/PRODUCTION_PREFILL_GPU_QUEUE.md)。既存GPU probeは`train`/countsだけの旧版置換なので、そのままでは今回のbaselineにならない。`encode_image`/cache helperまで含むcommit固定対照、7固定ケース＋必要時旧旧repeat、元設定の本番復旧を次の別承認枠にまとめる。今回のGPU実行・停止・自動継続は0。

数値・source SHA・検証範囲はsanitized receipt（非公開証跡）を参照。

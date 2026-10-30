# run185のVRAM飽和と異常遅延

## 確認した現象

main統合後に再開したrun185で、専用GPUメモリが47.1/47.5GBに張り付き、
共有側も約3.7GBを使用した。step203211以降の逆伝播がCUDAドライバ待ちで
停滞し、workerのprivate commitは約112.9GB、system commitは約206GBに達した。
GPU使用率100%という表示だけでは、正常に計算が進んでいると判断できなかった。

実batchサイズ4、partition数2、最大入力9072tokensで旧履歴と照合した。

| 条件 | 統合前の中央値 | 今回の実測 |
|---|---:|---:|
| 2入力group、実行18000tokens | 16.36秒（29件） | step203211: 178.89秒 |
| 1入力group、実行9072tokens | 6.26秒（862件） | step203212: 289.03秒 |

初期の履歴比較は停滞前の区間に限られており、「退行なし」とする根拠には
不十分だった。params、sample、YAMLと保存済みbatch planの同一性だけでも、
長時間稼働時のメモリ安全性は証明できない。

APIから一度だけ正常停止を要求した。遅延していた処理の完了後、step203212の
重み・学習状態・named optimizerを保存し、workerとlauncherが終了した。
本番の常駐backendは再起動していない。

## 修正

- allocatorの上限設定は、indexなしの`torch.device("cuda")`を渡すと失敗していた。
  indexまたは現在のdeviceを示す`None`を渡し、設定失敗時には実行を拒否する。
- 上限は実際のdriver空き容量と自身の予約領域から求め、設定済みmarginを保つ。
  他プロセス等で予算が縮んだ場合は追従し、超過した未使用cacheを解放する。
  カード総容量だけから決めた固定上限では、driverや他clientの使用分を見込めない。
- Animaの予測キーに、実際に共有可能なpartition入力group数を含める。
  同じcanvas・最大9072tokensでも、後続forwardに蓄積済みparameter勾配がある
  2入力の場合は、1入力より実測peakが約8GiB大きかった。
- OOM時には、失敗したforward/backwardの例外tracebackが保持するframeを
  解放してから同じbatchを再試行する。解放前の再試行は旧計算グラフも保持し、
  activation offloadを有効にしても再びOOMになった。
  OOMを起こしたbucketにはoverflowを記録し、成功したoffloadの実測値を使って
  次回もoffloadを選べるようにする。

固定batchの拒否条件、optimizerの部分更新検査、元の学習設定は維持する。
batch縮小やmomentsのリセットで受入条件を弱めない。上限設定失敗は統合前の
logにも存在するため、この不具合を今回のmergeが導入したとは断定しない。
観測された停滞はWDDMへのspillと整合するが、driver内部のpage faultを
直接traceして原因を確定したという意味ではない。

## 検証と復旧

実機で旧device指定のValueErrorを再現し、修正後の上限適用と、1GiB以内の
意図的なOOM検知（約0.01秒）・その後の有限な逆伝播を確認した。
回帰テストでは例外の実tensor参照解放、固定batchでの勾配完全一致、
部分更新済みfused optimizerの拒否、非OOM例外のtraceback保持を検査する。

検証用の8件はcurrent API metadata、rating:general、exact pathとhashを
再確認した。実重み・named optimizerを隔離DBへ復元し、元のtopology、精度、
checkpointing、固定batch条件で、合成latentの大きな4枚batchを検証した。
1入力・2入力を同じcanvasで交互に12step実行し、すべて有限な更新が成功した。
942 named optimizer状態復元・fresh0、CNN194 FP32 tensors・epsilon1e-10を確認した。
派生runの結果を本番復旧の
証拠として代用しない。

| 修正後の実重み条件 | 中央値 | allocator peak |
|---|---:|---:|
| 2入力group・同じ4枚batchでoffload | 14.86秒 | 27.87GiB |
| 1入力group・通常実行 | 6.18秒 | 35.43GiB |

初回はOOMから同じbatchを再試行し25.71秒。以降のOOM再発はなく、
各条件6回が成功した。driver全体の使用量は最大42779MiB（41.78GiB）だった。
異なるtraining imageや合成latentのloss値を品質比較の証拠にはしない。

最終CPU検証はcurated576件＋6subtests、focused99件＋356subtests成功。
変更Python5filesのcompile、主要2moduleの実importも成功し、CUDA未初期化と
runtime tripwire0を確認した。traceback解放を無効にすると新規2回帰が失敗し、
旧上限処理でも新規cap回帰が失敗するnegative controlを確認した。

本番はstep203212から元の全設定で再開し、100step以上の実更新を別途検証した。
本番の復旧実測と台帳容量は末尾に記録する。
機械可読の設定snapshot・hash・stack・全worker log・測定値はignored local証跡へ保持する。

周辺の拡張テストでは、MOSSのdevice引数に未対応のtelemetry fixture、
fused処理の古いAST前提、OpenAPI説明文の不一致による失敗があり、
そのsuite全体の合格は主張しない。OpenAPI説明文の不一致は修正前HEADでも
再現した。今回API parameter、default、frontend sourceは変更していない。


## 元全設定の本番復旧

修正commit d1d97ae3bをmainへ記録した後、step203212からAPIで一度だけ再開した。
元の全dataset38/42/39/19、params/sample/YAMLと固定batch4を維持した。
942 named optimizer状態復元・fresh0、CNN194 FP32 tensors・epsilon1e-10を
本番logで確認し、step203213の最初の有限更新からstep203331まで進行した。
resume sessionのDBには118件の有限lossを確認した。
記録されたpartition処理の最大は7.20秒で、
本番実更新中のdriver採取値は最大39790MiB（38.86GiB）だった。
共有領域は最大約2.08GiBで、末尾10採取は一定だった。
検証した期間で分単位の停滞は再発していない。将来の全bucketや他GPU負荷まで
無条件に保証するものではない。

常駐backendは再起動していない。新しいworkerはmain配下から起動した。
ownerの既存frontend/.package_hashを保持し、pushは行わない。

今回の派生checkpoint/optimizer/DBは37.54GiBでcleanup_proposedとした。
前回GPU受入の派生出力39.88GiBも同状態で保持している。
本番出力・証跡・他chatのworktreeは削除対象に含めない。
削除にはownerの承認とfresh dry runが必要であり、ここでは削除していない。

# Training system — grouped GPU verification queue

## 後続実施の記録

このqueueはCPU監査時点の計画。後続のG1/G4の実測と採用、G2のnative tiny CUDA範囲、
本番再開の証拠は[GPU監査](../audits/TRAINING_SYSTEM_GPU_2026_10_25.md)を参照。
G3のloss同期省略、G5のcache/offload意味を変える候補は採用していない。
official LTX19Bと全19構造/全414項目の受入は残る。

## 状態と優先順位

2026-10-25、CPU audit/source `a976fb616`。
[監査結果](../audits/TRAINING_SYSTEM_AUDIT_2026_10_25.md) と
[対応表](../guides/TRAINING_SYSTEM_CENSUS.md) を前提にする。
今回のimport/metadata/純CPU計画作成はCPU証拠で採否を判断し、run185は止めない。
以下は未実施の物理観測と将来の数値/転送変更の受入queue。実行済みとは扱わない。
全19 architecture×全414 optionsの行列には拡張しない。

| 順 | Case / 対象 | 条件と測るもの | 採用条件 |
|---|---|---|---|
| G1 | Anima native / run185構造 Full | 同じ保存weight/moments、同一generalデータ/noise/timestep、MNT1と現設定。warmup後の連続updateでCPU準備、dispatch、forward、backward、optimizer、loss/metric同期、cache/refillを分離。通常計時と短いprofilerを区別 | 有限loss、実更新、named state、speed/peak allocated/reserved。同期を動かす前のbaseline |
| G2 | Native LTX-2.3 TREAD LoRA | rewiringなし。OFF/ON、固定route/seed、videoとaudio、checkpoint recompute。sample前後のroute解除と全grid復元。CPU小型実モデルの証拠に公式重みのVRAM/数値を追加 | 有限gradient/更新、audio長不変、保存/reload、samplingの全token復元。ON/OFFの画像同一性は要求しない（training計算が変わる） |
| G3 | loss/telemetry集約候補 | G1で同期が有意な場合のみ実装。Anima FullとSDXL LoRA各1代表、MNT/GAS、分割OOM/取消のtoy故障注入 | loss/gradient/更新/trigger/DBのstepと順序一致。全体時間が有意に改善しなければ採用しない |
| G4 | grad norm/clip融合候補 | G1でreduction/launchが有意な場合のみ。ordinary + fused-backward代表。942程度の異種shape、部分gradient、multi-device/host state条件を制限 | preclip normと更新一致、NaN/Inf処理一致。既存accumulator再利用より速いこと |
| G5 | checkpoint/offload/cache候補 | 実測で支配的な1構成を選ぶ。新規変更時のみ、固定weights/RNG、pending GAS、sample/refill/save/latest復帰と明示release | frozen hash、named optimizer、RNG/cursor/欠損拒否、VRAM/DRAMと転送量。cache省略で再開意味を変えない |

G3–G5はGPU対応を実装済みという意味ではなく、G1の証拠で不要なら終了する候補。
現時点で新しいCUDA kernel、同期省略、optimizer arithmeticは採用していない。
YuE2のABC trainingはNAR生成cacheとは別。ARの因果LMやVAE/Style/Taggerへ
画像diffusion用MNT/CFG融合をそのまま適用しない。

## 一回の停止枠で行う手順

1. CPU gate、具体的なcandidate SHA、case数・出力先・容量上限を確定する。
   official weightsやデータが足りないcaseを、稼働を止めてから準備しない。
   出力先を共通inventoryへ先に登録し、他GPU利用者を確認する。
2. run185のその時点のstatus/params/sample/YAML/source、保存可能な本当のboundaryと
   weights/named optimizerを新規に保護する。現CNN eps=1e-10、coarse scale、全LR groupを含む。
   このauditの68076や過去の63724等を再開元と決め打ちしない。
3. 一回停止し、worker/子の消滅とsaveの完全性を確認する。必要caseをまとめて順次行う。
   データを実際に開く前にcurrent DB/API rating:generalとpathを照合し、欠落/競合は拒否する。
   参照とcandidateは独立出力、固定入力/開始state。各caseのfail logを保持し、無制限に拡張しない。
4. 各case後にcache/モデル/childを解放し、最終allocated/reservedを確認する。
   kernel変更等でAPI再起動が本当に必要な場合も停止枠内に専用APIでまとめる。
5. 元の本番weightsとnamed optimizerから元設定で一度再開する。probe重みを採用しない。
   acceptedや初期step表示では完了にせず、少なくとも2回の実更新、有限loss、expected named
   state復元/0 fresh、params/sample/YAML一致を確認する。失敗なら追加POSTを重ねず診断する。
6. 数値・速度・VRAM・失敗履歴・採否・実復旧をdocsへ記録しcommitする。
   不要weightsは設定/source/log/必要画像を保持したmeasured削除案にする。無断削除しない。

長い初期化でfollow-upが必要になった場合は、新たな対象/範囲でユーザーの承認を得る。
以前の別taskの完了済みheartbeatやresume-requestを再利用しない。

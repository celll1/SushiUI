# 学習システム横断監査 — 2026-10-25

この文書は先行CPU監査の記録。後続のGPU検証・最適化・本番復旧は
[GPU監査](TRAINING_SYSTEM_GPU_2026_10_25.md) に記録する。

## 結果と検証範囲

計画 `308dbf19c`、実装 `a976fb616`、比較元 `292cf16c5`。
別ブランチ `codex/training-system-audit` で実施し、本番の停止・再開・設定変更・
サーバー再起動は行っていない。今回の変更は CPU の計画作成、import、能力メタデータ、
説明と検証用 fixture に限る。optimizer、forward/loss、CUDA kernel、学習率は変更していない。

[生成された対応表](../guides/TRAINING_SYSTEM_CENSUS.md) は全19 handler、4 method、
24 feature group、414中央 training defaults を列挙する。
[VAE/Tagger/Style/Captioner](../reference/validation/TRAINING_SYSTEM_CENSUS.json) も別の学習面として収録した。
測定・検証 receipt（非公開証跡） に実source SHAと試験一覧を保存した。

静的候補1,074ファイルの走査は全行の意味的読解や全値の動作承認ではない。
414項目すべてに参照候補があっても、各モデルで消費する証明にはならない。
356項目は現在のUI feature group外であり、generic設定、method固有設定、native guardが混在する。
19×414の全値・全組合せをGPU検証済みとは扱わない。

## 修正した問題

| 問題 | 原因・対応 | 根拠と適用範囲 |
|---|---|---|
| 軽い設定参照がtrainer/API全体をロード | training/API packageのeager再exportをlazy化。従来のpublic名・class/router/WebSocket objectの同一性を維持 | fresh process、実import、export identity。実際にtrainer/routerを要求すれば従来どおりロード |
| defaults参照がMiniMax-H3 loaderをロード | native recipeの4定数を軽いhybrid_constantsへ分離し、H3 package再exportもlazy化 | 中央default値は変更なし。native preflight/API試験と全従来exportのidentity |
| 能力メタデータ参照が量子化model/kernelへ到達 | 共通quantization_catalogに名前/対応集合/表示関数を分離。converterは同じobjectを再export | defaults/能力表とconverterに別コピーを作らない。fresh capability importはCUDA初期化を拒否するguard下で成功 |
| LTX TREADがUI能力表で隠れる | 古い一括拒否が後続の対応集合と重複。古い宣言を削除 | native CPU実モデルのvideo routing/backward、audio長維持、解除後の通常sampling経路との完全一致。rewired topologyやstochastic depthの拒否は維持 |
| 概念分類でcaptionとaliasの正規化を反復 | planごとにpatternをcompileし、各captionを1回だけ正規化 | Unicode/境界/aux caption、include/exclude、multiplier/packing、RNG/state/digest一致。process-wide caption cacheは作らない |
| focus chunk取得で残りリストを反復コピー | dequeから必要分だけ取り出す | 元の名前順・shuffle順・segment境界を維持。旧commitに対する7条件golden digest、完全plan反復比較 |
| 既存resume guard試験の前提欠落 | source snippetより前に設定されるMOSS/Irisの中立状態をfixtureに明示 | 本番コードの制約は緩和せず、全assertionとMOSS固有契約試験を維持 |
| 説明のdrift/上書き | feature label重複キー、旧P0/P1 scaffold説明、19/18の旧件数、Ming未対応・YuE2 LoRA-onlyの記述を修正 | registry/能力表/native実装/CPU証拠と照合。YuE2 Fullはdense-BF16 plannerの条件付き対応 |

## CPU計時

repo venv、画像を開かない合成fixture、旧commitの実関数とcandidateを交互に3反復。
同じ入力・seedからbatch順、label、replay、stateとdigestまで比較し、全反復で一致した。
再現は `tools/benchmark_training_cpu.py --baseline-ref 292cf16c5`。

| 完全concept plan作成 | 条件 | 旧中央値 | 修正後中央値 | 短縮 |
|---|---|---:|---:|---:|
| natural-language alias | 3,200件、64概念、batch4 | 0.8853 s | 0.3446 s | 61.1% |
| 長い単一概念 | 12,000件、focus1、batch1 | 0.2280 s | 0.1585 s | 30.5% |

これは計画作成の速度であり学習iteration全体の速度ではない。
run185はalias照合OFF、focus8なので、61.1%を本番へ外挿できない。
本番データでの起動全体や従来の長い初期化時間は今回再測定していない。

別のfresh-process診断ではtorchを先にロードしてからmodule importを計時した。
`concept_support`は旧24.226 s/6,404 modulesから2.87 ms/1,094、
`api.arch_capabilities`は旧7.295 s/6,408から14.50 ms/1,110になった。
旧側は各1回でcache/orderが揃わないため厳密な速度比や起動全体の短縮率は示さない。
最終側はtrainer/routerを要求せず、CUDA未初期化。defaults単独とtraining_configは
fresh processでtorch自体もロードしないことを別の試験で確認した。

## 一連の機能と所有者の評価

| 段階 | 現在の共有/個別処理と理由 | 評価・残る論点 |
|---|---|---|
| REST/defaults/YAML/preset/edit | 中央defaults、training_configの共通builder、dataset_params、能力表、native preload contract | 共有済み。API能力表はnegative declarationなので、absenceだけで動作承認しない |
| dataset/caption/concept/bucket | 共通のdataset/caption processor、concept plan/occurrence/exposure、crop/bucket policy | 今回CPU計画を改善。tag groupは既にsingleton/O(1)参照で、別の巨大cacheを追加する根拠なし |
| latent/text/cache | 共通namespace、VAE identity、host cache/prefetch + native geometry/conditioning payload | 共有基盤あり。RGB Iris、video/audio window、参照画像、native tokenの差は残す |
| forward/objective/CFG | ArchHandlerとnative ops、共通noise/loss/CFG helper | 画像/音声/video、DDPM/flow、null stage、clean endpointが異なり、1つのforwardへ統合しない |
| MNT/GAS/OOM | 共通spine、chunkのeffective-batch重み、retry draw、partial fused-step taint | 既存alignment/fused/resume試験を再確認。単純なloss平均化やretryの再実行は更新を変え得る |
| optimizer/precision/LR | 共通factory・group schedules・named state・host residency・fused hook | 共有済み。FP32/BF16、quantized base、ringbuffer、CNN epsilonのownershipを一律化しない |
| LoRA/ReLoRA/Control/EMA | architecture-neutral adapter algebra/capability + method×arch training adapter | 分担は妥当。merge/save形式、native Control、EMA対象が違うため全methodを全モデルへ開放しない |
| memory/checkpoint/offload | 共通dispatcher/conductorとnative transfer/recompute hooks | semantic guardが必要。Python抽象化だけで転送やCUDA overhead改善と断定しない |
| sample/save/resume | 共通SampleContext/progress、manifest/atomic性、named optimizer/runtime RNG/pending gradients | 再開契約は単なるweight loadより広い。cache/seed/cursor/optimizer保存を省く高速化は採用しない |
| metrics/cancel/lifecycle | metrics buffer/background DB writer、notice/RPC、process/coordinator所有権 | 既にstepごとのDB commitを回避。残るper-row UPSERTやflush順序は実測と故障試験が必要 |
| YuE2 | ABC causal-LM専用loop、LoRA/条件付きdense planner Full | VAE/timestep/image batchを通さないnative loopは必要な差。未使用の抽象train_step hookをdead codeとして削除しない |
| VAE | standalone VaeTrainer、decoder/二重gate付きencoder、manifest/RNG/EMA | diffusion spineのencodeはno_gradなので共通train loopへ寄せるのは不適切 |
| Tagger/Style/Captioner | 各objectiveのstandalone trainer。共有run helpers、coordinator、artifact/snapshot再開 | classification/embedding/causal textのデータ契約は個別。UI/API lifecycle部品の共有は既にある |

## 保守性・dead code・未完項目

- `base_trainer.py`は23,745行、`train()`は6,648行。`train_runner.main()`も2,142行あり、
  全体が十分にrefactor済みとは言えない。次はdata-plan/resume-policy/batch assemblyを
  小さな契約へ分離する候補。単純な移動はlocal variableと例外/再開境界を壊し得るため、
  今回は巨大loopを書き換えず、golden planと既存state試験を先に維持・補強した。
- 手書きtraining/API辞書の重複literal keyは修正後0件。静的候補の非参照だけでは
  registry/getattr/CLI/plugin経由のdead codeを証明できない。削除したのは重複宣言と
  置換済みprivate matcher。互換再export、native refusal、YuE2専用hookは保持した。
- `loss.item()`はMNTごとの同期候補。grad normは既にrun不変parameter censusをcacheし、
  deviceごとのscalar集約とclipperとの再利用を持つ。新たなforeach/fusionや遅延読出しは、
  実CUDA時間とOOM/partial-update/triggerの一致を測ってから判断する。
- 全414項目の全architecture別実消費、official weightsの全method、mixed optionの全GPU品質は未完。
  既存のIris/MOSS option censusも証拠subsetとして維持し、今回一括で検証済みに格上げしない。
- 物理GPUで必要な観測/新しい数値最適化のgateは
  [まとめたGPU検証queue](../decisions/TRAINING_SYSTEM_GPU_QUEUE.md) を参照。
  CPU/import/metadataだけの変更のためにrun185を止める段階ではない。

## 検証・本番・事故記録

- CPU: 33 test files、759 passed +190 subtests、73.93 s。変更backendのpy_compileと
  実import、終了時CUDA未初期化。76 warningsはPydantic/Pillow/weight_norm非推奨と
  意図したLR負例等で、失敗を隠す設定変更はしていない。
- frontend: 契約87/87、型0 diagnostics、分離Next production build成功。
  source reviewでdata-driven feature gateと設定保持/unsupported optionのclear経路を確認。
  frontend sourceは変更なし。ブラウザー受入は未実施、稼働中backend/UIへ未公開。
- run185: 開始67612から68076まで進行、有限loss 0.09803297。
  params/sampleの全体一致、CNN eps=1e-10を確認。lifecycle POSTは0件。
- 初期のCPU計時スクリプトの1つはguardより前のimport連鎖で意図しないCUDA contextを作った。
  当該subprocessは終了済み。以後はapplication import前にguardし、根のimport連鎖を修正、
  fresh processで初期化を例外にする試験も通した。本番継続/設定一致を直後と最終で確認した。
- 最初の広域検証harnessはWindows spawnでpytestを再入する入口だった。
  command lineを照合した自分のverifier/子だけを終了し、main guardを追加して最終suiteを完走。
  本番workerは操作していない。途中の失敗logもlocal証跡に保存した。

設定・source・log・生成画像・過去GPU証拠は保持する。今回GPU重み/optimizer probeは新規作成なし。
新しい分離frontend buildは約0.312 GiBで、log/reportを別保管したうえでcleanup_proposedにする。
この監査はその削除許可を含まない。

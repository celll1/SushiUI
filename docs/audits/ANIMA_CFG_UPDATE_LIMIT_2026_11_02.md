# Anima initial CFG update limit: implementation acceptance

2026-11-02。生成側のopt-in改良。学習loss、稼働runの設定、promptは変更しない。
方式選定と学習側の候補は[設計・調査記録](../decisions/ANIMA_GUIDANCE_STABILIZATION.md)を参照。

## 提供する動作

Anima Eulerの高ノイズ域で、条件付き予測を超えてCFGが追加する変位だけを制限する。
`d = v_positive - v_negative`、`g`を既存schedule/branch-ratio適用後のCFGとして、
`e = abs(dt) * (g-1) * RMS(d)`、
`g_effective = 1 + (g-1) * min(1, max_rms/e)`を使用する。
`g <= 1`、対象sigma外、制限不要の画像はそのまま返す。

| パラメータ | Canonical default | 意味 |
|---|---|---|
| `cfg_initial_update_enabled` | false | 明示的に有効にした場合だけ適用 |
| `cfg_initial_update_max_rms` | 0.025 | 1画像・1stepの追加変位RMS上限。正の有限値 |
| `cfg_initial_update_sigma_min` | 0.9 | 適用する絶対sigmaの下限。0〜1 |

FP32で画像ごとに計算する。通常時の追加CPU同期・モデル評価はない。
inpaintはmaskの二乗重みで編集領域を評価し、空maskは介入しない。
partial denoiseでも元の絶対sigmaと実際のEuler幅を使う。
partitionは全領域の予測合成後に一度だけ適用する。
Styleの独立項 `lambda * (styled - unstyled)` はこの制限で縮小しない。
raw prediction clipを併用した場合、RMS上限はclip前の追加CFG項に対するものである。
Reference Guideの後段更新も別の操作として維持する。

対応はAnima Euler。Spectrumは枝予測を省略するため拒否する。
他architecture・他samplerでも有効設定を黙って無視せず、APIで拒否する。
周期的なAnima学習sampleには`sample_`接頭辞の同じ設定を渡す。
別samplerを使うinteractive in-training previewは明示的に拒否し、
新しい方式を実行したかのような結果・metadataを残さない。

## UI / transport

txt2img・img2img・inpaintのCFG/NAGタブからadvanced controlsを有効にできる。
outpaintにも同じ共通controlを配置した。loopではmainからの継承またはstep別上書きを使う。
queue dispatch、4つのmultipart送信、PNG、gallery、画像からの復元、sample YAMLを接続した。
新しい既定値はAPIから取得し、disable時も数値設定を保持する。
旧画像の`cfg_schedule_max = None`を復元してNaNにする問題も解消した。

旧API名は維持し、説明を次のように修正した。

- legacy SNRは予測枝のnorm比率であり、拡散過程のSNRではない。
- legacy mimic scaleはraw prediction clipの最小閾値であり、別CFGを模倣する値ではない。
- 全行程のCFG曲線と初期追加更新制限は別機能。NAGも独立のattention機能である。

`POST /schema/guidance-preview`は本物のAnima schedulerをCPUで使い、
実sigma列・Euler幅・nominal CFG・適用域を返す。予測なしでeffective CFGを推測しない。
developer metricsには画像ごとのeffective CFGと制限前後の追加RMSを追加した。
Animaの明示的なCFG start=0を1へ変えてしまうfallbackと、0〜1のscheduleで
negative枝を用意しない問題も修正した。

## 実重みの比較

同一checkpoint SHA256
`3fd57311ddb750e197983ad8a333768e71422e9ebc7a6713f14ceb984003080f`。
先行調査の2失敗seedと明暗・shift対照を使用した。
生成media、tensor、adapter、詳細receiptはignoredの
`outputs/anima-cfg-implementation-20261102` / `local/anima-cfg-implementation-20261102`に保持する。
識別可能なキャラクターを含む生成物をGitへ追加していない。

| 条件 | offの平均Y → on | offのY<32比率 → on | NFE |
|---|---|---|---|
| failure A、768×1344、20step、CFG7、shift1 | 35.40 → 124.08 | 80.25% → 10.75% | 40 → 40 |
| failure B、同上 | 59.47 → 135.53 | 72.01% → 17.86% | 40 → 40 |
| high-shift、36step、CFG7.5、shift3 | 141.81、元画像と画素一致 | 14.65%、不変 | 72 |
| daylight対照 | 246.42 → 236.46 | on 1.74% | 40 |
| night対照 | 2.40 → 9.57 | on 91.16% | 40 |

failure Aのoffは既存gallery画像と画素一致した。両失敗例のonは目視でも
極端な暗化が改善した。high-shift対照では介入不要となり、元画像と画素一致する。
背景の小さい人物等を取り除く方式ではなく、全promptの画質改善を保証しない。
構図や配色は変わり得るため、既定offの実験機能とする。

20stepのonは8.42〜9.57秒、CUDA peak allocated 8.685GiB。
off先頭の14.77秒との速度優位は主張しない。起動・cacheの順序効果を分離していない。
これは当該processのallocated値であり、Task Managerの全process合計ではない。

512×512・8stepの追加受入:

| 経路 | 秒 | NFE | CUDA peak allocated GiB |
|---|---:|---:|---:|
| img2img | 10.71 | 16 | 8.432 |
| inpaint | 5.12 | 16 | 8.432 |
| 2領域partition | 6.63 | 32 | 8.436 |
| 独立Style guidance | 6.60 | 32 | 8.893 |
| partition + 非ゼロrank2 LoRA + Reference Guide | 12.38 | 32 | 8.436 |

最後のLoRAは実checkpointと同じtopology metadataを持つ検証用adapterで、
1 moduleへの装着・解除と元のparameterの完全一致を確認した。
topology情報を省いた最初の検証adapterは既存契約で正しく拒否された。
inpaintの保護latentはCPUで検証した。実画像の保護領域はVAEの全画面decodeにより
元RGBと完全一致しない既存仕様があり、今回の検証ではMAE 0.93だった。

## 自動検証と境界

- 関連CPU suite: 239件合格。その後追加したPNG/gallery round trip 2件も合格。
  最新の新機能suite単独は26件合格。
- Python変更18 filesをcompile、backend 15 modulesを実import。CUDA未初期化を確認。
- フロントエンド契約145件合格。共通controlがserved defaultsを使い、
  非対応の保存済み設定をoffにできること、全4送信でfalse・0・省略を区別することを含む。
- 最終のisolated type-checkは0 diagnostics、production buildもexit 0。
- live APIのdefaultsと実sigma previewが正常。公式restart APIのみを使用し、
  各回に学習・生成のidleを確認した。稼働runの停止・設定変更は行っていない。
- ブラウザではページ初回が空になり、再読込もタイムアウトした。
  後に既存画面は表示されたが、最新controlの操作受入は未確認。
  source review・contract・type-check・buildの合格と区別する。

既存の`anima_generation_optimization_test`内のtransport文字列censusは、
既に共通helperへ移された既存オプションについて`api.ts`内に4直接appendを要求し失敗する。
この既存失敗を含む実行は99件+3 subtests合格/1件失敗であり、全合格とは扱っていない。
古いsampling fixtureの`modules()`不足は、今回触る数値テスト2 filesで現行protocolへ揃えた。

生成品質の母集団評価、ownerによるUIの操作確認、学習loss改良の受入はこの記録の範囲外。
特定のnegative語をシステムが追加する処理は導入していない。

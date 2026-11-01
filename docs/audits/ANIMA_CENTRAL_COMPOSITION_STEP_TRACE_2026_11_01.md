# Anima 中央集中構図のstep追跡 — 2026-11-01

## 結論

private gallery caseの中央に小さい人物が描かれる現象を、同じ重み・prompt・seedで
全pixel一致まで再現した。この例の直接の分岐点は、CFG7.5・shift1・36stepの
最初のEuler区間、sigma1→0.972222である。

この最初の区間だけを3分割し、残り35区間を元のままにすると、合計38評価で
画面を大きく使う上半身構図になる。同じ38評価でも、最後の区間だけを3分割した
場合と一様38stepでは中央の小さい人物が残る。初期の積分刻みへの感度を示す
操作対照であり、「評価回数を2増やせば解決する」という結果ではない。

初期latentは全面Gaussian noiseで、途中の中央貼り付けや最終decodeによる縮小は
観測されない。今回の直接要因は、強いCFGを使った初回の粗い積分が、その後の
小さい構図へ軌道を分岐させることにある。Euler式の実装ミスや全seedに共通する
原因を確定した、という主張ではない。

## 再現条件と観測

- 元画像11747は896×1344、Euler/uniform、36step、CFG7.5、shift1、seed3945557795。
  最新11748はこの画像のupscaleであり、余白は元画像の時点から存在する。
- checkpointは`Anima_Original_UNet6F16C6F_CNN256_step_231006.safetensors`。
  SHA256は`35635385c60185233cb6218dc809d96af370a234613656a2a5876dda22a86592`。
  native16ch、6F/16C/6F、middle CNN256、partition OFF、pointwise fusion ON。
- 保存されたpositive/negative全体、attention native、embedded VAE、LoRAなし、
  NAG/Spectrum/FBCacheなし、VAE tilingなし、後処理0を保持した。
- 各step更新後のx_tと更新前の予測x0を保存し、同じembedded VAEで実decodeした。
  x_tは初期状態を含む37枚、予測x0は36枚。matrix previewではない。
- 最終画像は元画像と全pixel一致。callbackを付けない別生成も全pixel一致し、
  記録処理が結果を変えていないことを確認した。

予測x0では3〜6step目に小さい人物が現れ、その後はほぼ同じ大きさで細部が進む。
x_tは全面ノイズから始まり、12step前後からその人物が見え始める。
後半に完成画像全体を縮める変化はない。

## 区間を分けた比較

全て同じseed・prompt・CFG7.5・shift1で、表の区間またはstep数だけを変えた。
区間分割は独立probe内の診断用schedulerであり、公開APIの追加設定ではない。

| 評価回数・変更 | 観測した人物の配置 |
|---|---|
| 元の一様36 | 小さい人物が中央、上下に大きな余白 |
| 一様38 | 中央集中が残る |
| 最初の1区間だけ3分割、38評価 | 大きい上半身構図 |
| 最後の1区間だけ3分割、38評価 | 元とほぼ同じ小さい中央構図 |
| 最初の6区間だけ3分割、48評価 | 大きい上半身構図 |
| 最後の6区間だけ3分割、48評価 | 中央集中が残る |
| 一様108 | 大きい上半身構図 |

最初のcond予測・uncond予測・予測x0は、元36と最初の区間を分割した38で
それぞれbitwise一致する。sigma0.972222へ到達した時点では、1回更新と3回更新の
x_tにRMS0.034334、最大0.085359の差が生じる。再seedや重み変更による差ではない。

実samplerの関係は次の通り。

```text
v_cfg = v_uncond + CFG * (v_cond - v_uncond)
x_next = x_t + (sigma_next - sigma) * v_cfg
predicted_x0 = x_t - sigma * v_cfg
```

元36の初回幅は約0.027778、最初の区間を3分割すると約0.009259。
36step・shift3の初回幅も約0.009434で、同じく初期を細かくする。
元36の全stepで、保存した予測から再計算したEuler更新・予測x0との最大誤差は0。
latentは全stepで`[1,16,1,168,112]`を保持する。初期std0.999777、外周1.000054、
中央0.998950、zero fraction0。全21生成の最終latentは有限だった。

## 他の条件と切り分けの限界

| 元36から単独で変えた条件 | 結果 |
|---|---|
| pointwise fusion OFF | 元画像と全pixel一致 |
| shift1→3 | 大きい上半身構図 |
| CFG7.5→3.5 | 大きい上半身構図 |
| CFG7.5→1 | 大きい構図、描写は弱い |
| negative全体を空にする | 大きい上半身構図 |
| negativeから`sketch`だけを外す | 大きい上半身構図 |
| negativeから`hetero`または`off-topic`だけを外す | 中央集中が残る |
| positiveの俯瞰・仰向けタグを外す | ポーズは変わるが余白や中央集中は残る |

したがってnegativeとCFGもこの分岐に関与する。`sketch`が全モデル・全seedで
不適切だという意味ではない。また大きい構図でも背景の小さい人物・カード状の
重複は残るため、画質全体の合格とは扱わない。

TEとVAEを同じインスタンスに保ち、DiTだけを元の`anima-base-v1.0.safetensors`に
替えた比較でも、shift1と3で構図が大きく変わる。shift1では縦長の人物と暗い左右帯、
shift3では大きい上半身とカード状の背景が出る。保存したpositive/negativeのTE出力は
元checkpointの比較とbitwise一致する。ただしDiTの重みとtopologyを同時に替える
対照なので、U-net構造だけの寄与や学習データの原因を分離した証拠ではない。

今回の中央縮小については、まず既存のshift3・36stepで改善する実例が得られた。
一様108stepへの増加も改善したが、全seedでの再現率・最適step数・連続時間の解や
一般的なCFG上限は未測定。初期区間分割を自動適用する実装変更は行っていない。

## 証跡と実行境界

ignored evidenceは`local/anima-step-trace-20261101/`、画像とlatentは
`outputs/anima-step-trace-20261101/`。`receipt.json`、`comparison-receipt.json`、
`isolation-receipt.json`、`phase-receipt.json`と`final-results.json`に21生成を記録した。
`numerical-analysis.json`と`step-metrics.csv`が全stepの式・形状・初期区間対照を持つ。
`xt-sheet.png`と`x0-sheet.png`が元36の全step、`trajectory-selected.png`が抜粋、
`phase-comparison-labeled.png`が初期/末期の区間分割対照である。

実重みの独立processで共有のproduction loader/pipeline/sampler/VAEを実行した。
常駐backendの再起動・モデル切替・学習開始/停止・設定保存・gallery追加は行わず、
終了後のserver/model/component identity、学習非稼働、gallery最終11748を照合した。
ownerの`frontend/.package_hash`も変更していない。backend/frontendのsource変更はなく、
frontend検証は追加実行していない。7本のlocal probe scriptはcompile成功し、
GPU実行でproduction moduleの実importと実重みの動作を確認した。

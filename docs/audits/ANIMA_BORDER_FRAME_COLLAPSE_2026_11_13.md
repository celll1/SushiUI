# Anima run185 の枠（額縁）化と中央縮小 — 2026-11-13

対象: run185（`Anima_Original_UNet6F16C6F_CNN256`）で、黒または白の枠が画面の大きな面積を占め、
中央の小さい領域だけに描画される現象。原因の切り分けと、追加モデル評価なしの対策候補の比較。
本番コード・稼働run・既定値は変更していない。

## 結論

1. **今回の条件では、元のAnima重みではなく run185 の学習で悪化した。**
   同じprompt・seed・CFG5・45step・shift1・768×1344で、枠の発生は
   base 0/8、step0初期化 0/8、218514 0/8、242174 0/8、**281868 7/8**。
   hybrid U-Net変換と、11/2（242174）までの学習では発生していない。
2. 枠は**最初の評価（σ=1）のCFG後のclean予測で既に決まる**。
   `x0_cfg = x0_neg + g(x0_pos − x0_neg)` の外挿で、外周が飽和した一様色になり、被写体は細い中央の塊だけが残る。
   281868ではstep3に矩形の内枠が現れ、そのまま最終画像に残る。
3. 変化したのはpositiveではなく、**negativeおよび内容の弱い条件のσ=1 prior**。
   ユーザーのnegative（`worst quality, low quality, …`）の平均予測の外周輝度は
   base 129 → 242174 160 → 281868 209（768×1344）。暗いシーンを指定したpositiveは98前後で変わらない。
   空文字列や単独の品質タグも一様に約+20明るくなっており、特定タグの意味の変化ではない。
   negativeが白に近づくと、positiveの被写体領域でもnegativeより明るい部分が芯だけになる。
   このため外挿後は小さい芯が残り、周囲は黒へ飛ぶ。白背景promptでは符号が逆になり、白枠になる。
4. σ=1 priorの明るさ変化は、242174→281868の約4万stepで、それ以前の約24万stepの合計より大きい。
   この期間には、学習設計の変更（11/3 校正実験、11/4 partitionタイル学習のhalo 0化、11/7 stagewise、
   11/10 full-frame mix）とデータ拡張（約29.5万→約301万枚）が重なっている。
5. **データ構成は根本原因として扱わない。** 白背景の多いイラストとcaption dropout 0.1は一般的な学習条件であり、
   それで極端な枠が生じるなら、学習設計が頑健でないことを示す。拡張後のデータの標本推定
   （外周が明るい画像29.5%→35.4%、4辺が均一な画像4.4%→6.1%）は、変化の大きさに比べて小さい。
6. 校正実験のうち、CFG penaltyの損失は記録上約4e-5で、flow loss約0.14に対し無視できる。
   input jitterはσ=1で係数0になる。partitionタイル学習・stagewise・full-frame mixの寄与は、
   今回の測定では分離できていない。

## 元モデルについての仮説

「元のAnimaは縦横比を保った縮小＋余白埋めの拡張で学習した」という仮説を直接確かめる手段はない。
観測できたのは次の点である。

- base自体にも枠を作る傾向はある。private verification case（base、896×1344、CFG5.5、46step）は白い額縁の内側に描画されている。
  [先行の中央構図追跡](ANIMA_CENTRAL_COMPOSITION_STEP_TRACE_2026_11_01.md)でも、baseのshift1で暗い左右帯が出ている。
- baseもσ=1のCFG5で外周が黒に飽和する（night promptで外周輝度1.5）。それでも以後のstepで全面に描画できている。
- 281868は同じ飽和状態から矩形の内枠へ固定される。学習データには4辺が均一な画像
  （白キャンバス中央の小さいキャラ、漫画コマ、少数の黒枠）が約6%あり、`border`系タグが付いているのは一部だけである。

## 発生条件

- CFGが主要因である。281868・ユーザーpromptで、CFG5は7/8、CFG1は0/8。
- 暗いシーンでは黒枠、`white background`等では白枠になる。汎用の夜景promptでは枠にならない場合でも、
  281868はbaseより人物が明確に小さい（枠化の手前）。
- アスペクト比によらず、σ=1の外周飽和はCFG3以上で起きる。

## 生成側の対策候補（281868、CFG5、各8seed、追加model評価なし）

| 方式 | ユーザーprompt | 夜景prompt | 所見 |
|---|---:|---:|---|
| 対策なし | 7/8 | 人物が小さい | — |
| 既存の初期CFG追加更新制限（max_rms 0.025、σ≥0.9） | ほぼ解消 | 人物が小さいまま | private verification caseでは有効時にも枠が出ている |
| σ>0.9でCFG=1（guidance interval） | 0/8 | 0/8 | 構図はCFG1と同系統。一部seedで淡色・ポスター調 |
| σ>0.8でCFG=1 | 0/8 | 0/8 | 0.9と同様 |
| σ>0.8でCFG差分の低周波成分（8×8 pool）を除去 | 0/8 | 0/8 | 全面に描画される |
| negativeに`border, letterboxed`等を追記 | 0/8 | 白枠が新たに発生 | negative枝のpriorを変えるだけで、効果の向きが安定しない |

guidance intervalと低周波除去は、いずれも本検証ではprobe内のpatchとして実装した。本番APIにはない。
評価は目視と自動の枠判定で、画質・忠実度の母集団評価ではない。

## 学習側の対策候補（未実施）

データの修正ではなく、学習設計の側で解決する。末尾の追記の通り、実行経路ではなくterminal領域（σ≥0.9）の
更新がuncondのσ=1 priorを支配している。候補は次の3つで、いずれも未実装・未検証。

- terminalのnull・弱条件の予測を、基準モデル（baseまたはstep0）の予測へ正則化する。
- σ→1でloss重みを減衰させる。
- timestep分布をlogit-normalにする。

## 証跡

スクリプトと数値は`local/anima-border-frame-20261112/`
（`sweep.py`、`first_step_mean.py`、`neg_tag_prior.py`、`scan_dataset.py`、`*.jsonl`、`*.json`）。
生成画像・decodeしたx0・平均予測は`outputs/anima-border-frame-20261112/`。いずれもignored。
常駐backendとは別processで実行した。backendの再起動、model切替、gallery保存、学習の開始・停止は行っていない。

## 追記: 学習経路別の1次寄与（242174、32画像）

242174の重みで、null条件のσ=1 clean予測の外周輝度（latentからの線形輝度probe、R²0.975）の勾配と、
同じ画像・σ・noiseでの各学習経路のflow loss勾配の内積を取った（重みは更新していない）。
スクリプトは`attribution.py` / `attribution_report.py`、数値は`attribution_s242174.jsonl`。

- 実行経路の差は有意でない。σ0.9〜1帯のcondで、タイル（halo 0）−full = +2871±5065、stagewise−full = +1027±3233。
- 変化はσ≥0.9帯が支配する。stagewise経路でcond 0.9 / null 0.1とした1サンプルあたりの変化は、
  uniformで平均−2234・標準偏差11753で、二次モーメントの99.6%がσ≥0.9から来る。
  logit-normal（上流の既定）では標準偏差4511（96.8%）。min-SNR(5)型の重み`min(SNR,5)/(SNR+1)`では218（0.2%）。
  σ帯が4区分の粗い近似で、Adam8bitの前処理は含まない。
- 画像ごとにその画像の明るさの方向へ大きく押すため、uncondのσ=1 priorは直近のデータ流の平均を
  大きな歩幅で追うランダムウォークとなる。

参照実装との比較: sd-scriptsのAnima/FLUXの既定は`sigmoid`（logit-normal、σ=1ちょうどは出ない）、
diffusion-pipeの既定も`logit_normal`。v-pred＋zero terminal SNRの学習では、min-SNRやnoise予測相当の
重み付けでSNR→0の重みが0になる。run185はuniform[0,1]で重みなし、BF16への丸めでσ=1ちょうども出る。

## 追記: 重み空間での修復の検討（281868）

### 群単位の移植

242174のパラメータを群ごとに281868へ移植した。revert率は「242174→281868の出力変化のうち戻った割合」。
null・negativeはσ=1、condの副作用は実画像＋キャプションのσ0.2/0.5/0.8で測った（`transplant.py`）。

| 移植した群 | null | negative | condの副作用 |
|---|---:|---:|---:|
| t_embedder / adaLN / llm_adapter / cross_attn / final_layer | 0.00〜0.05 | 0.01〜0.05 | 0.01〜0.26 |
| fine blocks（両端12個） | 0.00 | −0.04 | 0.47 |
| middle blocks（6〜21） | 0.91 | 0.93 | 0.47 |
| middleのself_attnのみ / mlpのみ | 0.33 / 0.25 | 0.36 / 0.31 | 0.19 / 0.16 |

terminalの変化はmiddle regionのself_attn/MLPに分散しており、module単位の移植やmergeでは
効果と副作用の比が1.5〜2.5:1にとどまる。

### 出力基準の一回限りの較正

middle blockのself_attn/MLP（約8億パラメータ）だけを、AdamW lr 1e-6、1stepあたり4 probeで200step更新した（`calib.py`）。

- 戻す側：σ∈[0.9,1]の弱条件（空文字列、ユーザーのnegative、品質タグ等8種）の出力を、242174の出力へ合わせる。
- 保つ側：実画像36枚＋キャプションの全σでの出力を、281868の出力へ合わせる。

学習に使っていない画像12枚・弱条件4種での評価：terminalのrevert率0.94、condのrevert率0.08、
σ<0.9での281868からの二乗誤差は、242174との差の0.08倍。所要時間は約8分。

同じseed・CFG5での枠スイープ（各8seed）：ユーザーpromptで281868は7/8、較正後は0/8。
夜景・白背景のpromptでは、較正後の構図・人物は281868とほぼ同じだった。
評価はprompt3種のみで、母集団評価ではない。較正後のcheckpointはignoredの
`outputs/anima-border-frame-20261112/calib/calib_m1.safetensors`（fp32）。
backendやrun185には適用していない。

当初、較正後の差分をbf16で保存したため、約2e-4の更新が丸めで失われる状態だった。fp32で保存し直した。

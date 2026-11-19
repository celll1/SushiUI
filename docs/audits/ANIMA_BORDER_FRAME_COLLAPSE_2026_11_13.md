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

### 基準モデルの出力を目標にしない制約の比較

同じ較正の仕組み（middleのself_attn/MLP、200step）で、戻す側の目的だけを入れ替えた。枠スイープはCFG5・各8seed。

| 目的 | ユーザーprompt | 夜景 | 白背景 | condのrevert率 |
|---|---:|---:|---|---:|
| 242174の出力（m1） | 0/8 | 0/8 | 正常 | 0.08 |
| σ≥0.9の弱条件のclean予測を0へ収縮（s2） | 枠なし、過飽和 | 抽象化 | 背景が崩れる | 0.06 |
| 強弱条件のclean予測の差（8×8 pool）に上限hinge（p1） | 0/8 | 1/8 | 2/8で白背景にならない | 0.02 |

- 0への収縮では、弱条件の出力がほぼ0になり、CFGがpositiveの平均像を丸ごと増幅する。
- p1の上限は、242174での差の中央値0.1155を使った。281868での中央値は0.101で、差の大きさ自体は増えていない。
  変化したのは差の大きさではなく、弱条件の外周が明るくなるという方向である。
- σ∈[0.9,1]のnull枝の目標をcond予測（stop-grad）に替えると、外周指標の変化の標準偏差は59721→37548。
  この帯の勾配のばらつきは主に画像固有の信号であり、分散低減だけでは対策にならない（`rb_probe.py`）。

## 実装（2026-11-13）: 修復ツールと学習中のterminal制約

### 修復・監視ツール `tools/anima_terminal_repair.py`

- `repair`: 上記m1と同じ出力基準の一回限りの較正。参照checkpointの出力はprocess内で計算して破棄し、
  ファイルには保存しない。pooled middle regionのself_attn/MLPだけを更新し、新しいFP32 single fileへ書き出す。
  入力checkpointとrun directoryは変更しない。preserve画像はrun configのdataset、または`--dataset-id`から取る。
- `measure`: σ=1の弱条件（空文字列・品質タグ）の平均clean予測の外周/中央輝度と、
  指定promptと空文字列の低周波差を出力する（768×1344、8 noise）。

| checkpoint | 空文字列 外周/中央 | 品質タグ 外周/中央 | 暗い夜景promptとの差（pool 8） |
|---|---|---|---:|
| 242174 | 192 / 177 | 199 / 182 | 0.406 |
| 281868 | 214 / 191 | 218 / 193 | 0.514 |
| m1（修復後） | 193 / 178 | 196 / 180 | 0.408 |

### 学習: `anima_cfg_penalty_mode=terminal_lowfreq`

既存のCFG pair実験に追加したopt-inのモード。既定は従来の`displacement`。

- 対はσ≥`anima_cfg_penalty_sigma_min`の画像からだけ選ぶ。
- σ倍したclean予測の差（caption − 空文字列）を`anima_cfg_penalty_pool`でaverage poolし、
  RMSが`anima_cfg_penalty_gap_cap`を超えた分を二乗hingeで罰する。
- caption側はdetachし、空文字列側だけが勾配を受ける。重みはσ_minで0、σ=1で1の線形ランプ。
- partition/stagewiseでは、既存の全画面survey＋勾配replayを同じ式で使う。poolは各coreの内側で行う。
- 既存runのcontractは、新キーを既定値で補って照合する。resume時には、`terminal_lowfreq`への切り替えと、
  `terminal_lowfreq`でのCFG pair設定（重み・上限・q・pool・σ_min）の変更を許可する。
  それ以外の目的関数の変更は従来どおり拒否する。run185の保存済みcontractで確認した。
- 既知の制約: activation admissionはσの決定前にpair行数を見積もるため、terminalモードでは行数を多めに見積もる。

σ=1ちょうどでは、242174でも暗いpromptとの差が約0.41あり、既定の上限0.12を大きく超える。
学習中の上限・重みの適切な値は未検証で、長期学習での効果も未確認である。

### 比較レビュー

| 機能 | 旧実装 | 新実装 | 状態 |
|---|---|---|---|
| displacement penalty（非partition） | `penalty()` | 同一の呼び出し（mode分岐の既定側） | 同等 |
| displacement penalty（partition replay） | excess²/div、coefficient | ramp=1を掛けた同式 | 同等（数値同一） |
| pair選択 | 全σでBernoulli(q) | displacementは同一、terminalはσ条件を追加 | 同等＋追加 |
| `prepare_pairs`/`paired_loss`の呼び出し | sigma引数なし | sigmaは省略可能（terminalでは必須） | 後方互換 |
| resume contract | 完全一致 or stagewise移行 | 新キーの既定補完＋terminal切替を追加 | 互換 |
| metrics | extra_rms_* / rms_limit | displacementは同一、terminalは`anima_cfg_terminal_gap_*` | 同等＋追加 |

検証: 関連backendテスト193件（新規`anima_terminal_cfg_test.py`の6件を含む）合格、変更Pythonのcompileと実import、
OpenAPIのYAML読込、frontendのtype-check（0 diagnostics）・production build・contract test 154件が合格。
実学習でのterminalモードの実行は行っていない。

## run185への適用（2026-11-13）

- 元の`..._step_281868.safetensors`は、オーナーが`backup/`へ複製した。複製と元ファイルのバイト一致を確認した。
- `repair`を実行した（200step、run configのdatasetから48枚、追加の弱条件としてユーザーのnegative）。
  検証セットでterminalのrevert率0.85、condのrevert率0.05。
- run185はMLP制約（middle、半径0.005、基準242174）が有効である。修復後はmiddle MLP 32行列が境界の約2%外側にあったため、
  再開後の最初の更新と同じ射影を事前に適用した。射影後の最大距離は0.005で、元の281868と同じ。
- 射影後の版での確認：σ=1の空文字列の外周輝度は196（281868は214、242174は192）。
  CFG5の枠スイープはユーザーpromptで0/8（281868は7/8）。夜景・白背景のpromptは281868とほぼ同じ構図。
- この版でrun directoryの`..._step_281868.safetensors`を置き換えた。optimizerとstate.jsonは元のまま。
- run configを`PATCH /training/runs/185/config`で更新した（DBとYAMLファイルの両方）。変更点は
  `anima_cfg_penalty_mode: terminal_lowfreq`、`sigma_min 0.9`、`pool 8`、`gap_cap 0.12`の追加と、
  `anima_cfg_penalty_weight`の0.001→0.1。`anima_cfg_pair_probability`は0.25のまま
  （activation admissionがσの決定前にpair行数を見積もるため、qを上げると見積りが過大になる）。
- 更新後のYAMLを検証し、保存済みcontractとの照合でresumeが許可されることを確認した。学習の再開はしていない。
- 変更前のYAMLは`outputs/anima-border-frame-20261112/run185_config_before_terminal.yaml`に保存した。

## 再発の確認と再修復（2026-11-14）

run185を停止APIで停止し、停止時に保存されたstep 298148（修復から約1.6万step）を確認した。

| checkpoint | 空文字列 外周/中央 | 暗い夜景promptとの差 | ユーザーprompt CFG5の枠 |
|---|---|---:|---:|
| 修復直後（281868） | 196 / 180 | 0.409 | 0/8 |
| 298148 | 200 / 183 | 0.463 | 1/8（ほか2枚が全体に暗い） |
| 298148 再修復後 | 193 / 178 | 0.412 | 0/8 |

- 学習中のterminal低周波差は平均0.087〜0.096で、上限0.12を下回り、hingeはほとんど作用していなかった
  （penalty lossは約0.001）。差は修復直後の約0.087から約0.093へ上がっており、ずれの方向は捉えていた。
- 298148の元ファイルを`backup/`へ複製（バイト一致を確認）したうえで、同じ手順で修復し、MLP制約の射影を適用した。
  検証セットでterminalのrevert率0.69、condのrevert率0.05。夜景・白背景のpromptは修復前とほぼ同じ構図。
- 射影後の版でrun directoryの`..._step_298148.safetensors`を置き換えた。optimizerとstate.jsonは元のまま。
- `anima_cfg_penalty_gap_cap`を0.12→0.087に変更した（PATCHでDBとYAMLファイルの両方）。保存済みcontractとの照合でresumeは許可される。
- 学習の再開はオーナーが行う。

## terminal制約のgrad normスパイクとhingeの改修（2026-11-15）

### 原因

resume 42・43（`gap_cap` 0.12 / 0.087、二乗hinge）で、grad normの中央値（約0.8）とp90（約3）は変わらず、
最大値だけが以前の50〜250から600〜2500へ増えた。100を超えた99回のうち96回が対を含む更新で、
対を含む更新のgrad normの中央値は2.74（含まない更新は0.80）、penalty lossとの相関は0.90。
σ≈1で、低周波差が0.25〜0.57と上限を3〜6倍超えた対で起きている。原因は次の3点。

- σ=1付近では、健全な状態でも差が大きい。p90はσ0.9で0.085、σ1.0で0.333。上限を一定にすると、σ≈1のほぼ全ての対を罰する。
- 二乗hingeは超過分の二乗で増える。
- q·B（q=0.25）での正規化により、対の1サンプルあたりの重みは4倍になる。

`max_grad_norm 1.0`でクリップされるため、更新の大きさは保たれる。ただし対を含む約5%の更新では、
クリップ後の勾配の大半がpenaltyになり、その分flow lossの寄与が縮む。
315173（再修復から約1.7万step）では、σ=1の空文字列の外周輝度が193→152と逆向きに動いた（暗くなった）。
暗いpromptとの差は0.412→0.379、CFG5の枠スイープはユーザーpromptで1/8。

### 改修

- `anima_cfg_penalty_hinge`: `squared`（従来、既定）/ `huber`。huberは、相対超過eが`anima_cfg_penalty_huber_delta`まで
  e²、超えるとδ(2e−δ)。値と傾きが連続で、傾きは2δで頭打ちになる。
- `anima_cfg_penalty_gap_cap_terminal`: σ=1での上限。`gap_cap`（σ_minでの上限）から線形に補間する。0なら従来どおり一定。
- partitionのreplayは、行ごとの上限と傾きで同じ式を使う。全画面との値・勾配の一致をテストで確認した。
- 新キーは既存contractの既定値補完の対象にした。

### run185への設定（2026-11-15）

健全な状態（298148の再修復版）で、学習captionと空文字列の差（σ倍、8×8 pool、32枚）を測った。
p90はσ0.90で0.085、0.95で0.125、0.98で0.154、1.00で0.333。
これに合わせて、`gap_cap` 0.087→0.085、`gap_cap_terminal` 0.333、`hinge: huber`、`huber_delta: 1.0`を
PATCHで設定した（DBとYAMLファイルの両方）。重み0.1とq 0.25は変更していない。
315173の保存済みcontractとの照合でresumeは許可される。重みファイルは変更していない。
変更前のYAMLは`outputs/anima-border-frame-20261112/run185_config_before_huber.yaml`。

### 315173の修復とbackupの整理（2026-11-15）

- 315173を同じ手順で修復し、MLP制約の射影を適用した。検証セットでterminalのrevert率0.84、condのrevert率0.10。
  σ=1の空文字列の外周輝度は152→191、暗いpromptとの差は0.379→0.404。CFG5の枠スイープはユーザーpromptで1/8→0/8、
  夜景・白背景は元とほぼ同じ構図。
- この版をrun directoryの`..._step_315173.safetensors`へコピーした（`backup/`にも残す）。optimizerとstate.jsonは元のまま。
- HFリポジトリの整理: `backup/`はσ=1 priorが健全またはterminal修復済み、`backup_needfix/`は修復が必要な版。
  - `backup/`: 218514、242174（optimizer・state付き）、`..._281868_terminal_repaired.safetensors`（サーバー側でリネーム）。
  - `backup_needfix/`: 281868（optimizer・state付き）、289001（optimizer・state付き。空文字列 外周199、差0.45で要修復と判定）、
    298148、315173。
  - 全ファイルでローカルとリモートのSHA256・サイズの一致を確認した後、ローカルの修復前の版を削除した。
- ローカルの`backup/`に残した版: 218514、242174（optimizer・state付き）、281868・298148・315173の修復版
  （射影前、`_terminal_repaired`）と315173の射影後の版。

## σ帯ごとの勾配寄与（2026-11-15、315173修復版）

`attribution_bands.py`／`bands_report.py`、数値は`bands_s315173r.jsonl`。stagewise経路、学習画像32枚（各datasetから同数を標本化した集合で、
実際の混合比ではない）、σ帯12（0.1刻み＋0.9–0.95／0.95–0.99／0.99–1）× cond/null。σ=1の空文字列・ユーザーnegativeの
外周輝度に対する1サンプルの1次変化を、run185の頻度（一様σ、null 10%）で重み付けした。Adamの前処理は含まない。

| σ帯 | 損失 | grad norm中央値 | 分散寄与（空文字列） | 分散寄与（negative） |
|---|---:|---:|---:|---:|
| 0.0–0.9 合計 | 0.07–0.41 | 0.5–1.6 | 0.8% | 0.7% |
| 0.90–0.95 | 0.120 | 2.4 | 1.4% | 1.2% |
| 0.95–0.99 | 0.164 | 5.4 | 41.8% | 45.0% |
| 0.99–1.00 | 0.235 | 9.9（null 23.0） | 55.8% | 53.1% |

- 損失の増加はσ≈1で中盤の約3倍だが、1サンプルのgrad normは約10–40倍になる。損失の大きさに基づく重み付けでは、この集中に見合う減衰にならない。
- `max_grad_norm 1.0`はbatch（4枚）単位で掛かる。σ>0.95のサンプルを1枚以上含むbatchは1−0.95⁴≈18%で、その更新方向はほぼ当該サンプルで決まる。
  1サンプルずつノルム1にクリップした場合の上限評価でも、σ≥0.9の帯が分散の約7割を占める。
- 平均（ドリフト）の向きは、315173修復版・242174ともほぼ全帯で暗くなる方向で、242174→281868で実際に明るくなった推移を
  この単純な勾配の分析だけでは説明できない（分散、Adamの前処理、実際の混合比が候補）。

## 生成側: guidance interval（2026-11-16）

σ≈1のuncond予測は「全画像の平均」であり、条件付き予測との差を外挿する根拠がもともと弱い。
既存の生成オプションとguidance interval（Kynkäänniemi et al. 2024, arXiv:2404.07724）を、315173修復版・CFG5で比較した
（`outputs/anima-border-frame-20261112/grid_cfgmethods_{user_dark,night,white}.png`）。

| 方式 | ユーザーprompt（暗） | 備考 |
|---|---|---|
| constant CFG5 | seed 3・4に枠に近い構図 | |
| initial CFG update limit | constantとほぼ同一 | 暗いpromptでは条件差が小さく、上限に届かない |
| linear / cosine 1→5 | 枠なし、全体に低彩度 | 中盤のCFGも下がる |
| interval σ>0.95でCFG=1 | 枠なし | 中盤以降は通常のCFG5 |
| interval σ>0.90でCFG=1 | 枠なし、やや低彩度 | |

実装（opt-in、既定は無効）:

- `cfg_guidance_interval_enabled`（既定false）、`cfg_guidance_interval_sigma_max`（既定0.95、範囲(0, 1]）。
  絶対σが`sigma_max`を超えるstepではCFG=1とし、negative promptのforward（batched CFGを含む）を行わない。
  img2img・inpaintの部分denoiseでも絶対σで判定する。`sigma_max=1`は無効と同じ結果になる（テストで一致を確認）。
- Anima専用（txt2img・img2img・inpaint・outpaint・loop・学習中の定期サンプル）。他のarchで有効にするとAPIが拒否する。
  学習中の対話プレビューは別のサンプラーのため拒否する。
- 区間外のstepはCFG=1と同じ扱いで、style guidance・dynamic thresholding・initial update limitもそのstepでは掛からない。
- `/schema/guidance-preview`は区間外のstepを`cfg: 1`・`guidance_off: true`で返し、UIのグラフで灰色に表示する。
- PNG metadataとgalleryに保存し、galleryから各パネルへ復元する。

学習側の`terminal_lowfreq`制約は変更していない。

## 学習側: terminal帯の共通残差の除去（2026-11-16）

### 方針

σ=1の最適出力は E[x0|caption] で、uncondではその時点の学習データの平均になる。理想は「ありうる全画像の平均」だが、
個人のFFTのデータからはこれを推定できない。最も近いのは事前学習済みモデルの値なので、FFTではこの量を動かさない。

315173修復版のσ帯ごとの勾配寄与を行の種類で分けると、σ=1の空文字列priorの分散への寄与は、
σ≥0.95のcond行66%、null行32%、σ<0.95の全行2%（negativeは69%／29%／2%）。
null行のσ≈1を学習から外しても1/3程度しか防げない。cond行のσ≈1にはcaptionごとの構図という学ぶべき知識がある。

### 実装 `anima_terminal_mean_*`（opt-in、既定は無効）

- terminal帯（σ≥`sigma_min`、既定0.95、重みはσ=1へ線形に1まで）の全行（cond・null）の残差（target − 予測）を、
  bucket共通の`grid`×`grid`格子（既定16）へ面積平均し、忘却付きの重み付き最小二乗平均として保持する
  （horizonは重み²で数えたterminal行数、既定256）。
- 各行の目標から、この平均を双線形補間して重み付きで引く。caption間の差は変わらず、全行に共通する成分だけが消える。
  定常状態では、モデルの共通出力はその時点の値に留まる。
- 補正量は「蓄積量／horizon」なので、有効化直後は0から始まり、推定が埋まるにつれて大きくなる。
- 格子をbucket共通にした理由は統計量である。terminal行は1stepあたり約0.1行で、bucketごとの全解像度の推定では行が足りない。
- 全画面・tile・stagewiseの各経路で同じ目標と推定になる（テストでstitched oracleと一致を確認）。
  CFG pair・guidance targetは同じ目標を使う。reconstruction・crop-decode・guidance-target lossとの併用は拒否する
  （clean推定を直接教師にするため、除いた成分が戻る）。
- 状態は`state.json`の`anima_experiments.terminal_mean`に保存する（16ch・16×16で約4千値）。
  resumeでの有効化・変更・無効化を許可する。horizonの変更では推定平均を保ったまま換算し、gridの変更では推定をやり直す。
- metrics: `anima_terminal_mean_rms`（推定平均のRMS）、`anima_terminal_mean_fill`（蓄積量／horizon）。

追加のforwardはない。実学習での効果は未検証で、run185への適用はしていない。

### 結果: 共通残差の除去ではnull priorを保てなかった（2026-11-19）

315173修復版から再開し、7.5万step後の390000（fill ≈ 1、推定平均RMS ≈ 0.019）で測定した。

| checkpoint | 空文字列 外周/中央 | weak_0 外周 | 暗いpromptとの差 | 枠（ユーザーprompt） |
|---|---|---:|---:|---:|
| 315173修復版（開始点） | 191 / 177 | 196 | 0.404 | 1/8 |
| 390000 | 204 / 188 | 213 | 0.504 | 6/8 |

全行の残差平均は約9割がcond行で、その平均はほぼ0になる。そのため、null行に固有の押しは約1割しか打ち消せず、
cond行から重み共有で漏れる分は扱えていなかった。

### 学習側: null priorの保持 `anima_null_prior_*`（2026-11-20、opt-in）

- σ≥`sigma_min`（既定0.95）のnull行（caption dropoutの行とCFG pairの空caption側）は、flow lossにrampを掛けて外す（σ=1で0）。
- 同じnull予測からx0推定を16×16の共通格子へ面積平均し、有効化直後の最初の`reference_rows`行（rampで重み付け、既定64）で基準を確定・固定する。
  以降は忘却付き平均（`horizon` 128）と基準の差（ずれ）を求め、null行の予測をずれの分だけ戻す方向に勾配を与える。
  ずれが0なら勾配も0で、行ごとのばらつきは制約しない。cond行からの漏れは、結果としてのずれとして打ち消される。
- 追加のforwardはない。全画面・tile・stagewiseの各経路で同じ損失と推定になる（テストで確認）。`state.json`に保存し、resumeで変更できる。
  共通残差の除去とは併用できない。
- 基準は有効化した時点のモデルから取るため、390000を修復してから有効にした。

| checkpoint | 空文字列 外周/中央 | weak_0 外周 | 暗いpromptとの差 | 枠（ユーザーprompt） |
|---|---|---:|---:|---:|
| 390000修復版 | 191 / 177 | 194 | 0.377 | 1/8 |

修復は315173と同じ手順（200step、MLP制約への射影あり）で、terminalの戻り率0.66、condの変化0.06。
白背景のpromptは、修復前・修復後とも検出器が白背景を枠として数える（7/8）ため、判定には使っていない。
元の390000は`backup/`へ移した。run185は修復版から、共通残差の除去を無効・null priorの保持を有効にして再開した。

### 停止の原因: Windowsのcommit枯渇（2026-11-19）

392500で、終了コード0xC0000005（`c10.dll`のアクセス違反）により停止した。その2秒前に、Windowsが仮想メモリ（commit）の枯渇を記録している。
学習プロセスのcommitは約244 GB＋activation退避分（約10 GB）で、上限は334 GB（RAM 96 GB＋ページファイル）。
連続56時間の区間で初めて発生した（それまでの区間は17時間以下）。常駐分が何で増えたかは特定できていない。
`host_process_commit_gib`・`host_process_working_set_gib`・`host_system_commit_frac`を100stepごとに記録するようにした（fb27f5d25）。

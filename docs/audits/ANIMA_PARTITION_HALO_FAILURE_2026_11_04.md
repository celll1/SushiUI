# Anima 分割学習と分割生成の削減効果が失われる問題

確認日 2026年11月4日  対象コード `8c83a7834`

**状態はhalo方針を修正済み（「halo方針の修正」節）。GPU上の同条件VRAM・速度比較は後続の[仕様監査](ANIMA_PARTITION_SPEC_AUDIT_20261104.md#後続検証-分割だけを切り替えたgpu-ab)に記録した。実画像の品質は未評価。**
修正前は、CNN付きAnimaでhaloの自動拡張によって分割入力が全画面に戻り、分割によってactivationと計算量を削減するという目的を果たせない条件があった。
「遠方の情報をglobal adapterで補い、各領域の実計算を小さくする」というオーナーの設計意図を基準に、この挙動を実装上の問題として記録する。
「必要haloが大きいため削減できない」を、この方式の当然の仕様や解決済みの制約として扱わない。

## 設計の目的

高解像度画像を空間領域に分け、それぞれのモデル計算と保持するactivationを小さくする。
領域内の詳細は局所入力で処理し、領域を越えた構図や遠方の情報は、全画面から得たglobal adapterの要約で補う。
近接する境界情報のためにhaloを使う場合も、実入力を全画面へ戻して分割の利点を消さないことが目的に含まれる。

遠方の相互作用をすべて元の全画面計算どおりに再現するために、入力まで全画面へ戻す処理は、この目的に反する。
小さい入力と全体要約を組み合わせた近似の品質を、学習と生成の両方で確かめる必要がある。
CNNの近傍情報や境界処理は遠方情報の補完と区別して扱い、global adapterがあるという理由だけで無検証に省略しない。

## 現在の実装

Animaは入力latentを領域ごとに切り出し、各入力をモデル全体へ順番に通す。
各層でactivationを分割して隣接領域と交換する実行方式ではない。

1. 重ならないcoreを作る。coreは損失を計算し、生成結果を採用する領域で、全画面を一度ずつ覆う。
2. coreの周囲へhaloを加え、U-Netの累積倍率に合わせて入力座標を外側へ整列する。
3. 実入力の範囲をモデルへ渡す。各領域は同じ全画面noise、timestep、完全なテキスト条件と全画面上の位置座標を使う。
4. global adapterは同じ全画面のnoisy latentから要約を作り、各入力領域のpatch embeddingへ加算する。
5. 出力のcoreだけを損失または合成結果に使う。halo部分の出力は採用しない。

調査対象のglobal adapterはrank 64、summary token数16である。
これは遠方情報を低ランクの要約として届ける経路であり、adapter自身がモデルのactivationを分割するわけではない。
現在は`partition_box`がある場合に適用され、通常の非分割forwardでは使われない。

実装の根拠は、[学習プランとbackward](../../backend/core/models/anima/partition_training.py)、
[生成プランとexecutor](../../backend/core/models/anima/partition_generation.py)、
[global adapter](../../backend/core/models/anima/partition_global.py)、
[入力特徴への適用](../../backend/core/models/anima/anima_models.py)にある。

## haloが分割を打ち消す過程

[共有halo計算](../../backend/core/rewiring/hybrid_partition.py)は、pooling、拡大、境界CNN、local refiner、skipに加え、
compact CNN各段の局所依存範囲を累積する。
6 fine blocks、16 coarse blocks、6 fine blocksとCNN256、7個のlocal refinerを持つ対象構成では、
算出半径79を偶数へ丸め、**実効haloを80 source patch tokens**にする。
学習設定のhaloが0でも、この値まで入力が拡張される。

native Animaのsource patch間隔は16pxなので、80 tokensは各方向1,280px相当である。
16段のcompact CNNに対する現行コードの加算は合計64 fine-grid cellsで、同じ構成からcompact CNNの宣言だけを除いた計算値は半径15、偶数化後16となる。
この比較はhalo計算のCPU上の比較であり、CNNを削除したモデルの生成品質比較ではない。

**80は現行コードが採用する安全側の局所依存範囲であり、設計目的を満たす最小haloとして検証された値ではない。**
この計算から、遠方の生の入力をすべてのtileへ供給することがglobal adapter方式にも必須だとは結論できない。
また、有限のCNN haloを満たしても、分割attentionと全画面attentionの等価性は保証されない。
全段の局所依存を入力haloへ累積する方針と、小さな領域に全体要約を与える設計との整合が未解決である。

## 確認した入力サイズ

以下は同じ形状の合成入力で再現した幾何ケースである。個別画像、データセット名、source path、保存stepとの対応は公開しない。

| ケース | canvasの幅と高さ | 全画面のpatch grid | 全画面tokens | 学習のcore数 | 最大実入力tokens | 異なる実入力の数 |
|---|---|---|---:|---:|---:|---:|
| A | 1280×2048px | 80×128 | 10,240 | 2 | **10,240** | 1 |
| B | 1824×1248px | 114×78 | 8,892 | 2 | **8,892** | 1 |
| C | 1536×1536px | 96×96 | 9,216 | 2 | **9,216** | 1 |
| D | 2048×2048px | 128×128 | 16,384 | 4 | **16,384** | 1 |

分割判定の閾値は4,096 tokens、設定haloは0、実効haloは80である。
表は個別プランの値で、A・C・Dはseed 0、epoch 3、occurrence 0、分割比率の範囲0.35〜0.65で再現した。
分割位置によって一部の入力範囲や異なる入力の数は変わり得る。
ただし、上記canvasでは中央を含むcoreのhalo込み入力が全画面へ広がるため、分割位置を変えても最大実入力を全画面より小さくできない。

ケースBと同じ形状の保存メタデータは、幅672pxと1,152pxの2つのcoreを示す。
保存座標からhalo込みの入力を再構成すると、両方とも1824×1248pxになる。
対応する実行履歴のscalarも、core数2、最大入力8,892 tokens、異なる入力1組、実行入力8,892 tokensと一致する。
画像本体を表示せず、保存座標とtensor形状、およびDBのscalarを照合した。

学習は[同一入力の共有](SHARED_PARTITION_INPUT_EXECUTION_20261022.md)によって、同じ全画面を重複して計算することを避けている。
これは重複実行の削減であり、モデルへ渡す空間入力を小さくする改善ではない。
global adapterはこの経路でも適用されるが、当該条件の主モデルは全画面相当のactivationを必要とする。
入力グループ数は、CFGの条件付き／無条件行数やcheckpoint再計算回数とは別の数である。

## 学習と生成で異なる上限の意味

| 設定または経路 | 現在の扱い | 問題として現れる挙動 |
|---|---|---|
| 学習の`dit_partition_full_frame_max_tokens` | 全画面のtokensから1／2／4 coreを選ぶ閾値 | halo込み入力が閾値を超えても実行するため、分割扱いの全画面計算が成立する |
| 生成Autoの`max_target_tokens` | halo込み実入力が満たす上限 | 同じcanvasを学習できても、生成は入力上限違反で拒否する |
| 生成Manual | 指定coreへhaloを付けて実行する。Autoの入力上限は強制しない | 現在のexecutorは全画面に広がった入力をcoreごとに繰り返し実行し得る |

ケースAでは、Auto上限6,992に対し、現行halo方針による最小の最大実入力は10,240 tokensとなる。
そのため、frontendとbackendの拒否は現在の計算とは一致する。
ただし、それは分割による削減という要求を満たしたことを意味しない。

上限を10,240以上へ上げると、Autoは非分割forwardを選び、partition専用global adapterを使わなくなる。
Manualへ切り替えるとadapterを使う経路は実行できるが、最大実入力は全画面のままである。
どちらも、今回の要求を満たす根本修正にはならない。

## 表示と検証で見落とされた点

Training Monitorの「2 regions」と破線は、保存されたcore数とcore境界を示す。
halo込みの実入力が小さくなったことや、VRAM・計算量が削減されたことは示さない。
保存データにはcore座標がある一方、この表示だけでは実入力の広がりを判定できない。

従来の検証では、coreの完全被覆、global adapterの実行と勾配、数値の整合、同一入力の共有などを確認している。
しかし、小さいテストcanvasがhaloで全画面になる条件でも、これらの検証は成功する。
**実入力が縮小されることと、その結果として実際に計算量・VRAMが減ることを、別の必須条件として検証できていなかった。**
同一入力の共有による高速化や、早い段階での上限違反検出を、分割方式全体の目的達成と取り違えない。

## 実装履歴との対応

| 変更 | 確認した内容 |
|---|---|
| `464ac22bd` 2026年10月9日 | hybrid Animaの学習分割へ累積する畳み込みcontextを導入した |
| `6b62652f9` 2026年10月21日 | compact CNN各段に対するcontext加算を共有halo計算へ追加した |
| [2026年10月22日の同一入力共有監査](SHARED_PARTITION_INPUT_EXECUTION_20261022.md) | 全画面まで広がった同一入力の重複forward／backwardを減らした。プラン自体は変更していない |
| `d4ae471ff` 2026年11月4日 | 生成前の検査とfrontendへ実効halo・実入力上限を反映した。haloによる削減効果の消失は修正していない |

今回確認したhalo増大はMLP制約・CFGペナルティ・入力jitterより前のCNN対応に由来する。
これは[iteration速度調査](ANIMA_ITERATION_SPEED_20261103.md)で扱った追加行数、offload、batch構成などとは区別して扱う。
halo問題だけで、過去の速度低下すべてを説明したとはしない。

## 修正で満たすべき条件

以下は今回明確になった要求と未解決事項であり、実装済みの挙動ではない。
具体的なhalo値や新しい実行方式は、まだ選定していない。

- **遠方情報をglobal adapterで補う設計を保つ。** 全画面へ戻すこと、adapterを無効化すること、上限を全画面tokensまで引き上げることを、削減問題の解決としない。
- **局所contextの扱いを整理する。** 必要な境界処理、累積halo計算の過大評価の有無、CNN各段でのactivationの受け渡しや局所的なhaloなどを検討対象にする。小さいhaloが品質を保つとは未確認のまま断定しない。
- **学習と生成で実入力の契約を合わせる。** 閾値と実入力上限を区別し、core、halo、位置座標、全画面noise、global summaryの適用が対応することを確認する。
- **代表canvasで実入力と実測を両方確認する。** core数だけでなく、halo込みの最大入力が全画面より小さいことを必須とする。同じ重み・精度・条件・batchで、最大VRAM、実forward／backward回数、合計入力tokensと時間を測る。halo重複やadapterの全画面要約などの費用も含める。
- **比較時のglobal adapter適用を明示する。** 通常の非分割経路はadapterを使わないため、adapterありの全画面入力と小さい分割入力を比較する条件も用意し、方式の差とadapterの有無を混同しない。
- **品質と継続状態を保護する。** 全画面相当の入力で学習されていた重みが、小さい分割入力でも同じ品質を出すとは限らない。高解像度の境界、構図、細部をオーナーが比較し、既存の重みとnamed optimizer state、MLP／CFG／jitterの併用を保持する。設定や学習意味を無断で変更しない。
- **OOM再試行を通常の運用経路にしない。** 代表bucketとCFG追加行を含めて事前のメモリ見積もり・実測を確認し、正常な初回実行を基準にする。
- **表示で実態を確認できるようにする。** core数、実入力範囲、実効halo、最大・合計tokens、共有後の入力グループ数、global adapterの適用有無を区別する。旧保存に実入力情報がない場合は不明とし、core数から削減済みと推定しない。

共有halo計算は他architectureからも使われるため、Animaの結果だけを根拠に全モデルのhaloを一律に縮めない。

## halo方針の修正

オーナーの判断: haloは継ぎ目の不整合を抑えるためのもので、拡散過程で慣らされるなら小さくてよい。
生成では各stepで全tileが前stepの合成済み全画面latentから切り出されるため、halo部分には隣接tileの直前の結果が入り、継ぎ目はstepを重ねて慣らされる。
学習ではcoreだけが損失を持つ。遠方の情報はglobal adapterが補う。

- `resolved_partition_halo(configured, codec_radius=...)` は、設定haloとcodec bridgeの畳み込み半径（偶数丸め）の大きい方だけを返す。
  `convolution_halo()` の全段累積は加算せず、spec表示用の診断値として残す。
- Anima、Qwen-Image 2.1、Ming、Iris、MOSSの学習と生成に同じ方針を適用した。U-Net倍率への座標整列とcrop decode lossのmarginは従来どおり各呼び出し元で行う。
- MOSSのpartition recipeのhalo方針名をv2にした。保存recipeとの違いが`halo_policy`と`resolved_halo`だけの場合はresumeを許可する。
- 旧方針（入力が全画面になること、全画面計算との一致）を期待していたテストを、実入力が全画面より小さいこと、tileごとの独立計算との一致に書き換えた。

GPU上の最大VRAM・時間の比較と、実重みでの継ぎ目・構図の品質確認は未実施である。

## 確認範囲と残る検証

現行topologyと学習設定を読み取り、合成canvasのCPUプラン比較、保存メタデータの座標再構成、DB scalar照合、関連コードと履歴の確認を行った。
この調査はGPUや学習・生成を開始しておらず、実装、設定、重み、optimizer状態を変更していない。
個別の元データと生の検証結果は、無視対象の`local/`証跡に保持する。

関連する既存CPUテストは53件成功、1件失敗した。
失敗した`anima_partition_plan_test.py::test_activation_scope_separates_shared_and_sequential_inputs`は、
異なる順序付き入力形状でも同じscopeになるという期待値と、入力形状をscopeに含める実装が一致していない。
この時点では不整合が残っており、テスト全件成功とは報告しない。
後続の[仕様照合](ANIMA_PARTITION_SPEC_AUDIT_20261104.md)で、異なる入力形状のscopeを区別するよう期待値を修正し、関連110テストが成功した。実行アルゴリズムや学習設定は変更していない。

修正方式を実装した後のGPUメモリ削減、計算量と速度の改善、実重みでの品質、継続学習の適応は未検証である。
既存のCPU等価性試験や上限エラーの改善だけを根拠に、本件を完了扱いにしない。

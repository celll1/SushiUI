# Anima VAE swap後の細部精度：過学習検査前の調査整理

2026-10-18。run184の細部のボケ・ざらつきについて、既存の検証結果と未解決点を
整理する。本書の追加作業は記録の照合であり、新しい学習・生成実験は行っていない。
1枚過学習検査は未実施。各測定の条件・生データ・再現手順はリンク先の個別監査を参照する。

本書は検査前時点の記録を保持する。後続の実学習・生成比較は
[1画像へのFull FT検査](ANIMA_ONE_IMAGE_OVERFIT_20261018.md)を参照。

## 1. 解決したい問題

AnimaのVAEを元の16ch／縦横8倍圧縮からQwen-Image 2.1の64ch／縦横16倍圧縮へ
交換した構成で、キャラクター、構図、概形は学習され、良好な人物・風景も生成できる。
しかし原寸、とくに引きの人物の顔・髪・衣装などに、細線のぼけ、輪郭の角張り、
色面のモザイク状・JPEGノイズ状の乱れが残る。ここでいうartifactは見た目の記述であり、
JPEG保存が発生源だと特定した意味ではない。

問題は単なるswap直後の劣化だけでなく、**学習を継続した構成でも、細部精度が
期待する水準まで十分に改善したと確認できていないこと**である。
一方、「構造上いくら学習しても改善不能」「低Nでは細部を描けない」までは実証していない。
将来の学習で必ず消えると予測できる根拠も、現時点ではない。

元Anima＋元VAEの鮮明さは比較したい基準だが、学習履歴・caption・refinerの有無・
codecのnoise座標を揃えた長期対照学習はない。したがって、現象の全てをVAE swapだけの
因果効果としたり、通常の学習不足との責任割合を数値化したりはできない。

到達したい状態は、swap先VAEが表現できる細部を、通常の
`noisy latent + timestep + text`からの予測・生成経路で獲得すること。
教師を使った逆解や、既存出力を保つ構造変換だけを達成条件に置き換えない。

## 2. 対象の構成と比較条件

主な定量切り分けはrun184の**129000-step固定checkpoint**を使う。
SHA256は`e142f88294db794c5e5422cbd7c12fe7f475c0cb881396b43f44810bbb7298ca`。
102624-step backup、元Anima base、新規swap、途中で更新されるliveモデルとは区別する。
更新stepが同じでも構造・refiner・noise契約が異なる重みは同一条件とみなさない。

1024×1024、画像tokenのみを数えると次のようになる。DはDiT本体の幅である。

| 構成 | VAEと外部latent C×H×W | DiTのN / D | 意味 |
|---|---|---|---|
| 元Anima | 元VAE 16ch／8x、16×128×128 | 4096 / 2048 | latent patch2、28 block |
| run184の旧来swap | Qwen2.1 64ch／16x、64×64×64 | 1024 / 2048 | `target_native`、patch2、flat 28 block |
| N・D保持swap | 同じQwen2.1 native latent | 4096 / 2048 | v2 parent liftで内部hidden格子を展開 |
| N・D保持＋parent U-Net | 同じQwen2.1 native latent | 4096→1024→4096 / 2048 | 2 fine＋24 coarse＋2 fine blockの代表構成 |

元とswap先の外部latent要素数はこの例では共に262,144である。
空間圧縮率の上昇とchannel増加を、単純なlatent総要素数の減少と混同しない。
一方、旧来swapの主経路の`N×D`は元の1/4になる。
これが計算削減になることと、どの程度画質を制限するかは別の命題である。

run184は旧来の低N flat構成を継続し、**U-Net／SDXL-like／local latent refinerはoff**。
bridge内部は80ch（source相当16ch＋target全64chの経路）で、元の16chだけを経由する
構成ではない。実拡散状態はVAEが期待する64ch／16xのnative形式であり、
N・D保持でもVAEの外部H/Wを偽って元VAE格子にする方式は採用しない。

参照：[現行の格子契約](../guides/VAE_SWAP_SOURCE_GRID.md)、
[構造変換と継続検査](DIT_STRUCTURE_TRANSITION_20261018.md)。

## 3. 正しい学習経路と、今回検査している誤差

run184は通常のT2Iのflow velocity学習で、概略は次の通り。

```text
教師RGB → 凍結したswap先VAE → 正規化済みz = x_clean
x_sigma = (1 - sigma) * z + sigma * eps
v_hat = model_with_bridges(x_sigma, sigma, text)
v_target = eps - z
loss = mean((v_hat - v_target)^2)
z_hat = x_sigma - sigma * v_hat
```

最終prediction MSEの成分は**swap先64ch latentの各channel・各位置**であり、
元16ch latentやbridge内部80chの誤差を代用していない。
これは正規化されたlatent座標のMSEで、画像RGBのpixel MSEではない。
元VAEを生成途中のdecodeに使う経路でもない。

入力bridgeと出力bridgeは生成にも常に含まれ、DiTと共に学習対象となる。
VAEとtext encoderは凍結。noise priorと校正由来の補正bufferは固定される。
校正で元VAE／教師画像を使うことと、各学習forwardにその正解を渡すことは区別する。

現在のGaussian alignment v2では、入力・出力のnoise補正とも、現在の外部
`x_sigma`とsigmaからのWiener推定を使う。実noise `eps`や生成開始時のnoiseを
別入力として予測へ渡さない。通常T2Iに教師reference画像は追加されない。
`x_sigma`自身にclean成分が混じることは通常の拡散学習であり、リークではない。

保存設定はFull FT、FP32 weight／FP32 VAE、BF16 DiT compute、body LR7.5e-7、
bridge LR factor1、per-parameter clip factor8、uniform sigma [0,1]。
guidance loss、REPA、crop decode補助lossはoffである。
設定・登録の整合性と有限lossだけで、各経路の学習量や学習率の最適性は証明できない。

参照：[教師依存性の再監査](VAE_SWAP_TARGET_INDEPENDENCE_20261018.md)、
[両側noise推定の設計](../decisions/VAE_SWAP_NOISE_LEAK.md)。

## 4. ここまでで分かったこと

### 4.1 教師latent・実noiseへの依存は現行runの説明ではない

小型の実Animaコードで、同じ`x_sigma`を保ったままcleanとnoiseの組を変える反証検査を
行った。低N、N・D保持、U-Net、SDXL-likeなどで予測は同一、lossは教師に応じて変わる。
129000-step実bridgeでも、exposure noiseを反転・省略したときの変換結果の最大差は0。
別の元DiTの出力を通常学習時に教師入力として渡す経路も確認しなかった。

過去のrun176／177等で確認した旧noiseリークは実在し、修正の動機になっている。
ただしそれらの旧契約の劣化やloss値を、修正後run184の学習能力の直接証拠に流用しない。
コード・小型反証・実bridgeの検査範囲を超え、全codec組合せの長期学習を保証したものではない。

参照：[教師依存性の再監査](VAE_SWAP_TARGET_INDEPENDENCE_20261018.md)。

### 4.2 学習sampleの精度差は修正したが、artifactは残る

以前の学習sampleにはBF16でnoise／CFG／Euler stateを計算する差があった。
共通samplerをFP32 state／CFG／Eulerへ修正した結果、重み・noise・schedule等を
揃えた102624-step比較では、最終latentと保存前RGBがmatrix経路に完全一致した。
それでも元のPNGの原寸cropにも粒状感が残った。

縮小gridで良好に見えること、refiner ON/OFF、解像度依存shift、CPU/CUDA generator、
prompt、checkpointの更新step、attention backendの差を混同しない。
ユーザーが意図した最終WebP保存の損失は許容条件であり、今回のモデル誤差の主因としない。

参照：[sample経路の一致検査](ANIMA_TRAINING_SAMPLE_PARITY_20261017.md)。

### 4.3 推論stepを増やすだけでは一貫した解消がない

129000-step、3 characterの全身prompt、同じseed・初期noiseで、Euler40／80／160と、
40stepの最後の4区間だけを4分割した52stepを比較した。
clean細分化では序盤のlatentも完全一致させたが、細部の乱れはほぼ残る。
全区間のstepを増やすと構図等も変化し、鮮明さの単調な改善は確認できなかった。

これは積分刻みの検査であり、clean側を**追加学習**した結果ではない。
40stepが極端なclean領域を評価しないこと自体は事実だが、それだけを原因とする説明は
今回の比較では支持されない。別sampler・全seed・さらに狭いsigma帯域は未網羅。

参照：[推論刻み比較](ANIMA_CLEAN_SAMPLING_20261018.md)。

### 4.4 swap先VAE自体は、調べた教師の細部を保持できる

general教師3枚を両VAEで再構成した。以下は同じ前処理済み教師RGBを基準とするPSNR。
診断用前処理は1024角へのletterboxで、実runのtraining bucketの再現ではない。

| 教師 | 元VAE再構成 | Qwen2.1 VAE再構成 | 実モデルのsigma=.25単回推定 |
|---|---:|---:|---:|
| teacher-A | 35.33dB | 36.75dB | 21.91dB |
| teacher-B | 39.40dB | 40.29dB | 25.32dB |
| teacher-C | 32.79dB | 33.59dB | 22.64dB |

target VAEは細線・顔・衣装模様をよく保ち、posterior sampleとmodeのlatent MSEも
7.2e-10–3.1e-9だった。全指標で元VAEより良いという結果ではなく、teacher-CのSSIMは
元.9762、target .9686。VAEに再構成誤差がないという意味でもない。

教師由来の`x_sigma`を実モデルへ渡すと、sigma=.25の単回推定や.25→0の32step tailで
乱れが残る。CFG1でも起きるため、CFG3.5だけでは説明できない。
これらは**既知教師からの復元診断**であり、sigma=1からの純T2I生成ではない。

生成画像を同じtarget VAEで再encode/decodeしても粗い構造は残った。
全てのoff-manifold問題を除外する検査ではないが、decoderの一回の処理だけで
乱れが新たに発生するという説明とは整合しにくい。

参照：[VAE・bridge・denoise切り分け](ANIMA_ARTIFACT_ATTRIBUTION_20261018.md)。

### 4.5 bridgeのrank不足・出力headの必然的な細部欠落は支持されない

129000-stepの実bridgeを検査し、入力Aのdirect64ch部分に単射、出力Bのdirect64ch部分に
全射を保証する正の有限格子下限が得られた（それぞれ.183662／.737907）。
教師を使う逆解では入力情報・出力表現を高精度に復元できた。
単純な`B(A(z))`の誤差は、間に学習済みDiTを挟む本来の経路の不可逆損失を意味しない。

さらに、実際のLayerNorm／AdaLN／線形head／出力bridgeを固定したまま、
教師を表現する**LayerNorm直前hidden**を構成した。
3教師×sigma=.25／1の6条件で正規化制約を満たし、headの有効rankは320だった。

| 測定 | 結果 |
|---|---|
| FP32のvelocity MSE | 1.15–2.06e-11 |
| 同hiddenをBF16の実timestep／head／bridgeで評価 | velocity MSE 2.77–3.34e-4 |
| BF16画像とtarget VAE直接再構成とのPSNR | 41.83–56.05dB |
| sigma=.25、実DiTのvelocity MSE | .424224–.527475 |

これは「この固定出力経路では細部を表現するhiddenが存在しない」という説明への
反証である。**教師からhiddenを逆算したORACLE**で、DiT trunkは実行していない。
sigma=1でも純noiseから画像を生成した検査ではない。
実DiTがそのhiddenをtextとnoisy latentから学べるか、学習が容易かは未証明である。

過去のrun176で正規化headの自由hidden最適化が停滞した結果は、別checkpoint／別経路の
有限時間の検査だった。現在のrun184での構成的な解の存在を、その古い停滞結果で否定しない。
逆に、run184の6条件の解の存在を、他checkpoint・全画像の保証へ拡大しない。

参照：[実正規化head込みの容量検査](ANIMA_NORMALIZED_HEAD_CAPACITY_20261018.md)、
[以前のrun176の検査](ANIMA_OWNER176_BRIDGE_CAPACITY_2026-10.md)。

### 4.6 出力bridgeだけの補正やnoise残差の撤去では解消しない

他の2教師で出力Bの補正をfitし、除外した1教師で評価する検査では、sigma=.25の
velocity MSEが4.6–8.0%悪化した。sigma=.5では4–7%改善するため、Bが最適という証明でもない。
noise残差の撤去はsigma=.25で3.77–4.25倍悪化し、scalar gainの補正は0.27–0.62%改善に留まった。
このhold-outは追加fitに対するもの。評価教師自体はrun184の学習datasetに含まれる。

CPU／CUDA間のnoise priorのradial binに4位置の差も見つかった。
sigma=.25のclean差MSEは2.42–3.01e-7で、同じestimateを与えればheadのCPU照合は一致する。
出力演算のprecisionだけに差を帰属しない。全条件CUDAで揃えた容量検査でも、実DiTとの
精度差は残る。全DiTをFP32で学習・推論する対照を済ませた意味ではない。

bridgeが単射／全射でも、座標の条件の悪さ、priorの不正確さ、内部誤差の増幅、
勾配・学習率との相互作用は残り得る。bridgeを原因候補から全除外しない。

参照：[出力補正の対照](ANIMA_ARTIFACT_ATTRIBUTION_20261018.md)、
[device差の分離](ANIMA_NORMALIZED_HEAD_CAPACITY_20261018.md)。

### 4.7 N・D保持とU-Net化の成功は「細部が復活した」証拠ではない

過去の良好なportrait／landscape matrixの主要な基準は**102624-step学習済みswap**。
その重みをv2 parent liftでN・D保持へ変形し、parent U-Netやゼロ出力のSDXL-like moduleを
追加しても、元の生成を浮動小数点精度の範囲で保持できた。
SDXL-like追加前後の画像byte一致は、この特定の初期化・同条件比較での結果である。

初期の4子tokenは同じ親hiddenを複製したもの。初期予測を保つ機構なので、
Nを4倍にしただけで新しい細部情報を取り出したり、元の画質上限を押し上げたりはしない。
新経路の勾配や子の分化は確認したが、同条件の長期学習での画質優越は未検証。

元Anima baseから新規swapした上段と、102624-stepを変形した下段は別条件である。
新規swap単体から既にぼけがあり、N・Dを戻すだけでは元VAEの鮮明さを再現できなかった。
異なる非線形codec間の校正精度と、単なるrank／N／Dの一致は同じ問題ではない。

初期の比較には学習済みK128 refinerを含むものがある。取り外すと出力は変わる。
一方、後続の構造往復検査は全セルrefiner offで、元の低Nへ直後に戻した出力が完全一致した。
どちらもrefiner offの長期学習の良否や、N増加が不要という一般結論は証明しない。

参照：[新規swapとbackupの比較条件](ANIMA_FRESH_SWAP_BLUR_20261017.md)、
[token展開](VAE_SWAP_CODEC_REFINEMENT_20261017.md)、
[parent U-Net](VAE_SWAP_LIFT_UNET_20261017.md)、
[refiner offの構造往復](DIT_STRUCTURE_TRANSITION_20261018.md)。

### 4.8 不要な二重リサイズは見つからず、極端な拡大を主因とする証拠もない

実runの保存メタデータ154,304件からbucket分布を再現し、startup logと完全一致した。
元画像からbucketへLanczosで1回リサイズし、実コードで捕捉した3教師のVAE直前pixelは
直接1回処理した参照と差分0だった。途中で1024へ縮小して再拡大する処理や、
現行target-native latentを余分に拡縮する処理は確認しなかった。

保存寸法基準では片軸以上の拡大35.0%、1.25倍超16.9%、2倍超1.1%。
**35%の全てが極端な低解像度画像の拡大という意味ではない。**
極端な小画像の拡大例は存在するが、頻度・曝露回数・出力への影響を結ぶ実験はない。
ユーザーの指摘どおり、現在の持続的な細部劣化の主因とするには不十分である。

縦横比の変形、元画像の圧縮誤差、古い寸法メタデータは副次候補として残る。
259枚のheader確認では寸法不一致5枚、bucket変更0枚。全datasetの現物再検査ではない。
またrunnerのcrop／multi-resolution指定の転送漏れは既知の未修正点だが、
現在のrun184は元からresize／maxなので今回の条件差を作っていない。

参照：[学習画像の拡縮監査](ANIMA_TRAINING_RESIZE_20261018.md)。

## 5. 現在の判断と残る仮説

**調べた範囲では、VAEの再構成や固定出力head＋bridgeの表現範囲よりも、
入力bridge・座標／noise適応を含むDiTの学習済みdenoise経路に、次の切り分け対象がある。**
ただし「DiT単独が悪い」「単に学習stepが足りない」という原因特定ではない。

| 残る仮説・疑問 | まだ分かっていないこと |
|---|---|
| 入力bridge・固定noise priorとの相性 | 情報は残っても、DiTが読んで補償する問題が難しくなっていないか |
| 低Nによる処理能力・空間相互作用の不足 | N・D保持との学習量を揃えた対照で、細部精度や到達速度が改善するか |
| LR・clip・新規IOと本体の更新量 | 有限勾配／更新の有無を超え、細部に必要な更新を得ているか |
| 学習時刻の配分・lossの画像感度 | clean側追加学習やdecoderに敏感な誤差の扱いが有効か |
| caption・複数画像の条件付き不確実性 | textだけでは特定できない細部の平均化と、学習・実装上の不備をどこまで分けられるか |
| VAE encodeのtiling、compute精度など | 現在の実学習条件との組合せを一つずつ変えた対照で差が出るか |
| dataset品質と繰返し曝露 | 拡大・圧縮・画風の影響が、実際のconcept別更新でどれほどあるか |

129000-stepの主要画像診断は同じ1024-letterbox入力、full-canvas・非tiled decodeで
内部比較を揃えた。実trainingのresize bucket／bounded VAE encodeを完全に再現した
batchではない。この差を残したまま、全てのtraining前処理の健全性を宣言しない。
また、現runは既にuniform sigmaであり、旧runの低noise曝露不足の測定値をそのまま当てはめない。

## 6. 誤差指標と画像の読み方

同じ教師・noise・sigmaなら、clip等を挟む前のlatentでは厳密に
`MSE(z_hat, z) = sigma^2 * MSE(v_hat, eps-z)`である。
低sigmaで画像が良いことは、教師情報が入力に多く残ることでも説明できる。
低noise画像が良いだけで、noiseから細部を作る能力を証明しない。

複数画像を扱う通常学習では、非zero sigmaの正解noise／cleanは入力から一意とは限らない。
そのため、教師とのpixel差や単回PSNR差の全てを「学習不足」「artifact量」に換算しない。
純T2I生成には同じ配置の唯一の教師画像もないため、比較arm同士のPSNR／SSIMは
原則として出力の変化量であり、絶対的な画質順位ではない。

特に区別すべき検査は以下である。

| 検査 | 入力・教師の使用 | 言えること |
|---|---|---|
| VAE再構成 | 教師をencodeして直接decode | codecが再構成できる細部の一例 |
| 既知教師の単回denoise／tail | 教師を汚したx_sigmaを実モデルへ渡す | そのnoise水準からの復元・軌道の乱れ |
| head／bridge ORACLE | 教師から内部hiddenを求める | 固定出力経路の表現可能性 |
| sigma=1からの純T2I | noise・textのみ、教師によるhidden選択なし | 実際に使う生成能力 |
| N変更・U-Net初期化の比較 | 同じ既存重み・noise・textを変形前後で使用 | 変換による予測の保持・変化 |

sigma=.25の衣装matrixで実入力bridge＋全28 blockを通るのは「実DiT単回」の列。
その右のfree80ch／normalized-head ORACLE列は実DiT trunkを通らない。
sigma=1のhead ORACLE画像も、生成能力を示すT2I結果として扱わない。

## 7. 次の1枚過学習検査で確かめること（未実施）

目的は、新構造の提案ではなく、**同じ1画像に限定したときにも現在の学習経路で
細部の誤差を下げられないか**を調べること。これまでのhidden逆解と異なり、
通常forwardの`x_sigma・sigma・text`から実ネットワーク重みを更新して評価する。

少数画像だけの独立検証とし、全15万画像のcaption／20epoch batch計画を初期化しない。
元runのcheckpoint・optimizerを検証更新で上書きせず、run184の再開元を保護する。
拡大不要な十分大きいgeneral画像と固定bucketを選び、実trainingのVAE入力pixel・
正規化latent・posteriorの扱いを固定して記録する。まず構造を変えずに調べる。

同じ1画像でも学習noiseは更新し、評価には学習用と別の固定noiseを使う。
画像へのmemorizationを意図した検査であり、noiseまで一つに固定した解の暗記で
通常denoise能力を代用しない。sigma帯域ごとのvelocity／clean誤差、原寸face／衣装crop、
VAE直接再構成、複数seedの純T2Iを区別して記録する。
正確なsigma=0では入力がcleanでnoiseが特定できないため、velocity MSEゼロを要求しない。

| 結果 | 解釈 |
|---|---|
| 1枚では細部まで学べる | 少なくともその画像・構成では、通常の学習経路で到達できる。大datasetでの配分・競合・条件付け等を次に調べる |
| 既知教師denoiseは良くなるが純T2Iは粗い | 復元能力と高noiseからの生成軌道・条件付けを分けて調べる |
| lossは下がるが原寸artifactが残る | latent MSEの画像感度、encode／decode、noise帯域や残差の影響を確認する |
| 1枚でも停滞する | 最適化・数値・入力経路・構造の切り分けを進める。有限の学習予算での停滞だけでは構造的不可能とは断定しない |

到達の成否は教師RGBとVAE再構成との差も含めて判断し、全画像のloss平均だけで
細部改善を宣言しない。1枚で成功しても一般化やN・D保持の優越を証明したとは扱わない。

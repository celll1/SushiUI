# VAE差し替えフルFT（latent移行）設計

2026-10-17: 新規swapの既定値は元のN・Dを保つ可逆codec viewへ変更した。
現行の実装契約、動画・音声、U-Netの出力維持と計算量、refiner取り外しは
[Source-grid VAE swap](VAE_SWAP_SOURCE_GRID.md)を参照する。
以下のtarget-native受入・測定記録は旧方式の履歴であり、新規既定値の品質証明ではない。

本体のtoken数・hidden幅を維持して局所処理を追加する共通契約は
[architecture・codec非依存の局所latent精緻化枝](../decisions/LOCAL_LATENT_REFINER_DESIGN.md)に分離した。
[Anima接続例](../decisions/ANIMA_LOCAL_LATENT_REFINER_DESIGN.md)は共通契約の一適用である。
共通coreと初回Anima portはexperimental実装済み。品質受入は別gateとする。
既存VAE swapの受入範囲や、他architectureへのnoise-leak修正を変更するものではない。

## 現在の受け入れ範囲（2026-10-07照合）

所有者の最新指定に基づく配線・学習継続・初期出力検査は完了した。
Lensは静的検証のみ、ACEの別codec探索は対象外、動画品質は深追いしない。
置換直後の完全再現・追加学習による品質回復・全variant/optimizerのGPU試験は完了を主張しない。
以下の`quality_accepted=false`や古い画質ゲートの記録は保持するが、最新指定の受け入れを覆さない。

最終照合ではregistry17件を基準に、交換対象15 architectureのstep2以降の学習継続記録と
生成結果を確認した。Ming LayerのRGBA target/reference、固定buffer9件一致、bridge4件更新、
再校正なし復元も別途確認した。API応答とnative H3の実production denoise/decode試験を区別する。
対象記録のSHA256付き台帳はignored `local/verification/vae_swap_final_evidence.json`。
これは保存済み実行記録の照合であり、新しいGPU実行・品質回復学習ではない。
frontendはsource selector、arch別互換性、欠損sourceの保持、非同期scan取消、API型・送信、
初期化とbundle設定、生成エラー伝播を静的確認した。Chimeraの説明もRGB/RGBA契約へ揃えた。
owner frontend build/type-checkは未実施で、所有者の最終確認事項として残す。

17 training archの宣言と保存済み実行記録を照合した。以下は過去の実GPU試験を
保存JSON・再開ログで再確認した結果であり、この照合でGPU試験を再実行したものではない。
CPUのregistry宣言・resume・wave3 resume回帰は17件通過し、CUDA未初期化を確認した。
記録の再現scriptと集計はignored `local/verification/vae_swap_current_acceptance.*`。

| training arch | 交換の空間圧縮率（元→先） | Full継続の実記録 | 制約・未了 |
|---|---|---|---|
| SD1.5 | 8→16 | step2、optimizer689 | 短い機能試験。画質回復の追加学習は未実施 |
| SDXL | 8→16 | step2、optimizer1683 | 元から畳み込みU-Net。1024px実測で速度改善は確認できない |
| Z-Image | 8→16 | step2、optimizer525 | 長期品質/throughputは未検証 |
| Anima | 8→16 | step2、optimizer689 | 1024px・24枚のbuffer補充まで測定。長期品質は未検証 |
| Lens | CPUの交換/復元契約のみ | 公式全重みは未検証 | 所有者指定により静的検証で受け入れ。公式重みGPU/画質検証は完了条件から除外 |
| Ideogram4 | Qwen 2.1 codecへ交換 | step2、optimizer1060、両入力投影更新 | 公式FP8由来の実効BF16。高い置換直後の再現性は受け入れ条件にしない |
| MiniT2I | pixel 1→16 | step2、optimizer374 | native patchも変わるため圧縮率だけからtoken数を計算しない |
| Krea2 | 8→16 | step2、optimizer434 | 長期品質/throughputは未検証 |
| Qwen-Image 2.1 | 16→32（LTX codec） | step2、optimizer301 | 動画codecの時間軸契約も保持する。置換直後の完全再現は要求しない |
| Ming-Image 0.1 | Design/Layerとも8→16 | step2、Design523/Layer525 optimizer | LayerのRGBA/profile・再校正なし復元も記録。Designの速度比較は下記 |
| FLUX.2 | 8→16 | step2、optimizer173、head更新 | 公式klein-base-4B。別サイズ全てのGPU検証を意味しない |
| LTX-2.3 | 32→16（H3 codec） | step5まで継続 | 縮小率変更を確認する試験であり、token削減の向きではない。動画品質は深追いしない |
| MiniMax-H3 | 16→32（LTX codec） | step2、optimizer638 | 動画品質は深追いしない |
| ACE-Step | 時間hop1920→1920 | step2、optimizer480、bridge4件更新 | 同hop交換はtokenを減らさない。所有者指定により別codec探索・追加検証を打ち切り |
| SenseNova U1.5 | pixel 1→16 | step2、head更新 | patch32→交換側実効stride32。VAE交換だけでtoken削減とは言えない |
| SenseNova SDXL Chimera | 8→16 | step2、optimizer1688、bridge4件更新 | 公式由来warm-start、conditioning未整列。生成はノイズ状で概形保持未確認 |
| YuE2 | 対象外 | planner-onlyの明示拒否 | plannerに交換対象の学習codecがない。未配線の代用として扱わない |

optimizer件数は各試験の有効状態数であり、全parameterの勾配を保証する値ではない。
全decoder/encoder・全variantでの収束、または全組合せの速度改善をこの表から推論しない。
初期画質の比較・API生成・固定buffer一致の証拠は以下の各実験記録を参照する。
所有者指定によりLensの公式全重み試験は完了条件から除外した。
所有者指定によりACEの別codec探索・異なるhopの追加実重み試験も完了条件から除外した。
既存の交換配線・保存復元・U-net併用の検証結果は保持するが、同hop交換を軽量化として推奨しない。

ACEの追加codec候補 `stabilityai/stable-audio-open-1.0` と
`stabilityai/stable-audio-open-small` は、2026-10-07 12:23 UTCの取得で
現在のHub認証では設定ファイルがHTTP403 / GatedRepoErrorだった。
これは打ち切った探索の記録であり、追加の取得・アクセス情報を所有者へ要求しない。
同codecを別名にして縮小率変更の証拠にはしない。
現行ACE契約は48kHz stereoを要求するため、異なるsample rateのcodecでは実波形の
resamplingと時間座標の換算も必要になる。sample rate宣言の書換えだけでは対応しない。

### 2026-10-07: 軽量化目的の検証方針（以前の画質ゲートに優先）

目的はtoken数・attention計算と実測のメモリ/step時間を削減し、追加学習で出力品質を回復すること。
置換直後のnative出力の完全再現や最終画質は、実装受け入れの必須条件にしない。
paired_spatial等の初期化は残し、ランダム初期化の全面グレー出力より有用な初期値を狙う。
概形の保持は望ましい初期化評価であり、以前の「画質未合格」の記録だけで機能検証や学習を止めない。
ただしNaN/Inf、定義域や正規化の誤り、勾配欠落、保存/復元の不一致は修正する。

優先対象はMing Design・Anima・SDXLのU-net＋VAE swap。
この3系統では学習更新・再開・生成の配線、初期出力、token数、VRAM/DRAM、step時間を比較する。
既定U-netは2段・最深部4層を維持し、必要な場合だけ高解像度側の層配分を比較する。
SDXLはDiTではなく畳み込みU-Netなので、DiTのtoken削減によるattention高速化をそのまま当てはめず実測する。
Ideogram/Krea2等は共通機能の配線と保存復元・有限な学習更新を優先し、
置換直後の高い再現性を求める追加GPU画質検証は後回しにする。
動画VAEの画質も深追いしない。過去の測定は参考値として保持する。

想定する交換先はQwen 2.1の64ch・縦横16倍圧縮・RGBA VAE（ユーザーのchannel表記訂正を反映）。
VAEのchannel数と空間圧縮率を区別する。旧Qwen-Image系は16ch・縦横8倍圧縮・RGB。
同じ空間圧縮率のchannel変更だけではtoken数は減らない。
8倍から16倍圧縮への交換では同じpatch packingならtoken数が1/4になり、
全解像度self-attentionのスコア行列は理論上1/16になるが、全stepの速度/容量は別途測定する。

初期化方式の対応宣言は`core/training/vae_swap.py:VAE_SWAP_ALIGNMENT`に集約する。
登録済み18 training archのうち画像/動画16系統はpaired_spatial、ACE-Stepはpaired_temporal、
YuE2はplanner-onlyのため交換対象外。未宣言archのautoをzeroへ暗黙fallbackさせない。
`vae_swap_registry_contract_test.py`がARCH_REGISTRYとの一致を検証するため、
今後のarch追加では初期化/除外の宣言も必須になる。これは公式重みのGPU検証を代替しない。

APIのVAE swap advisoryも、Anima/LTX/Ideogram/SenseNovaの公式Full更新・再開記録に合わせる。
有限な更新・保存復元と、収束/画質回復・長期throughputの未検証を分けて表示する。
frontendの`trainingFeatureAdvisory`→Full設定欄のreason表示を静的確認した。
advisoryは設定の非表示/拒否には使わず、既存のmethod・互換性gateは維持する。

#### 公式重み検証に進めない条件の再確認

2026-10-07 11:21 UTC、上流READMEが案内する`microsoft/Lens`、`microsoft/Lens-Base`、
`microsoft/Lens-Turbo`を現在のHub認証で`model_info(files_metadata=True)`確認した。
3件ともHTTP404 / RepositoryNotFoundErrorで、revision・公式重みmanifestは取得できなかった。
private/権限不足と配布停止を区別できないため「モデル不存在」とは判断しない。
結果はignored `local/verification/lens_official_availability.json`に保持する。
所有者はLensを静的検証のみで受け入れると指定したため、追加の取得/GPU試験は要求しない。
小型LensのCPU検証を公式全重み検証済みとは表記しない。

ACE-Stepは公式1.5由来のDiT/TE/元codecが手元にある。交換契約を満たす別codecは下記ScragVAEを
確認・取得した。これは作者配布のcommunity fine-tuned VAEで、ACE-Step公式ベースVAEとは区別する。
元codecの同一重みを別名で読んでも交換検証にはしない。Chimeraは公式conditioning bootstrapの学習更新まで確認済みだが、
交換後のFull検証は以下のwarm-start経路で進める。除外されたLens/ACEの追加試験は完了の阻害条件にしない。

#### ACE-Stepの実codec交換先の確定

[ACE-Step上流v0.1.7](https://github.com/ace-step/ACE-Step-1.5/releases/tag/v0.1.7)が
対応を公表する[作者配布ScragVAE](https://huggingface.co/scragnog/Ace-Step-1.5-ScragVAE)を
revision `0547ba36ff72b94ca3db3fa9194a59899ca37e5c`で取得した。
configと674,821,856-byte safetensorsを保持し、weight SHA256は配布metadataと一致する
`fa4558a263b230fe480066f2b0c04a1a6fe2d05c0b64d0f432a43e8a8c0379c0`。
元codecと同じFP32へ揃えた比較で365 tensor（encoder183、decoder182）が異なり、単なる別名ではない。
両方とも64ch・48kHz stereo・hop1920のためtoken数は減らない。

実元codecと実ScragVAEを、合成chirp/倍音/包絡の8秒音声2件で3タップpaired_temporal校正し、
別の合成音声1件でdecodeを比較した。校正後のoutput latent RMSE=0.0980694、
input latent RMSE=0.104882、paired decodeとtarget再構成のwaveform RMSE=0.0114421。
入力音声とのRMSEはsource=0.0324790、target=0.0348460、paired=0.0362060。
GPU process 11.954秒、peak allocated 2.723GiB。音楽/歌唱の音質評価やFull学習の証拠とは区別する。
再現script・配布manifest・比較WAV・校正係数はignored `local/verification/ace_codec_sources/`。
実音源・dataset画像は使っていない。

公開TrainingRunCreateRequest→YAML/config変換→実FullParameterTrainerを通し、
手元のACE-Step 1.5 turbo浮動DiT/TE/元codecとScragVAEを接続した。
BF16・batch1・Adafactor・synthetic stereo8秒2件でstep1のloss=0.7124305、
校正後bridge4 parameter更新・1051 tensor保存が通過した。process44.985秒、peak7.964GiB。
step1からstep2へ再開し480 optimizer状態を復元、fresh0、loss=0.6438193、
bridge4 parameterの追加更新と保存を確認した。process40.203秒、peak8.123GiB。
保存前後のalignment record、凍結target codec365 tensor、boundary buffer5件はbit一致。
run/データセットDBは作らず、成果物はignored `local/verification/ace_scrag_full/`に保持する。
API生成用の成果物読込で500となり、単一safetensors入口からACE専用loaderへのdispatch欠落を発見した。
学習側の専用入口は通る一方、生成入口がSDのCLIP復元へfallbackしていた。
ACE分岐を追加し、公開ModelLoader入口をnative/net prefixの両方で検証した。
component source復元と合わせてCPU12件・subtest6件、compile/実importが通過した。
修正後の公開APIでstep2成果物を読込し、seed63・8秒・8step・CFG1で音声生成がHTTP200となった。
生成FLACは作業フォルダへ保持し、この実行だけのgallery登録・出力をDELETE APIで整理した。
実codec交換の機能確認であり、changed-hop codecの公式実重み検証や音楽/歌唱の品質回復、
長期throughputは未了。U-net併用の実重み結果は以下へ記録する。

同じ実DiT/ScragVAE・synthetic stereo8秒2件を使い、公開設定経路で既定2段deep4を併用した。
24層のouter区間は[4,20)、inner区間は[10,14)、時間縮小率は各2倍。
step1のloss=1.3426723、bridge4 parameter更新・保存が通過した。process41.000秒、peak7.964GiB。
step2再開のloss=1.0406158、480 optimizer状態復元・fresh0、bridge4 parameterの追加更新・保存を確認。
process39.531秒、peak8.123GiB。再開前後のtopologyは一致し、codec365 tensor・boundary buffer5件もbit一致。
再開時の全24層の実forward入力をhook観測し、8層が100 token、12層が50、最深部4層が25であることを確認。
このtoken数削減はU-netによるもので、同hopのScragVAE交換自体の軽量化とは区別する。
短い2更新のprocess時間は読込・校正・保存を含み、長期step/secや収束/音質回復の証拠にはしない。
再現script・JSON・成果物はignored `local/verification/ace_scrag_unet_full/`。
step2成果物の公開API読込で、保存topologyと応答のdit_rewiring_specが一致した。
同prompt・seed63・8秒・8step・CFG1で音声生成がHTTP200となり、48kHz stereo384,000 sampleが
有限であることを確認した。検証出力だけのgallery登録・sidecar/thumbnail/mediaをDELETE APIで整理し、
比較FLACは作業フォルダへ保持した。元のMingモデルを復元した。

#### Chimeraの実読込入口とRGBA交換

公式SenseNova UnderstandingとSDXL由来のbridge-stage step3から、正式builderでV3→V4の
warm-startを作った。trunk・時間埋め込み・conditioning bridgeを保持し、V3のradial head追加と
各段階のconv_out初期化をmanifestへ記録した。元VAEの統計は合成RGB2枚・128px・posterior modeで
測定した4成分平均とcentered second moment=1.0133816668510798を用い、仮の平均/分散を置かない。
conditioningはunaligned、alignment_passed=falseを保持する。移植元の意味を変える宣言改変ではなく、
既存の`chimera_allow_unaligned_scratch=true`が認めるwarm-start学習経路である。

実Full trainerで、Chimeraのload_componentsからVAE交換が呼ばれず設定が無視される漏れを発見した。
共通apply_latent_spaceを、prediction/stage契約の検証後・optimizer構築前へ接続した。
Chimera固有のRGB限定条件も、共通codec経路が扱えるRGB/RGBAへ揃えた。
RGB画像はopaque alphaでRGBA codecへ入る。新規読込からのbridge optimizer登録1件、
RGB/RGBAの校正・保存復元・continuationとpreflight49件、既存stage/Full契約35件が通過（1 skip）。
変更backendのcompile・CUDA未初期化の実import、OpenAPIの構文確認も通過した。

修正後の公式由来V4 warm-startを、公開request/config変換→実Full trainerで、
合成RGB2枚・128px・batch1・BF16・Adafactor・Qwen 2.1 64ch/16xへpaired_spatial交換した。
step1のloss=3.463146209716797、更新/保存/preflightが通過し、校正後の入力/出力bridgeのweight/bias
4 tensorがoptimizer更新で変化した。process 95.938秒、peak allocated 17.514GiB。
step1からの再開も成功し、1688 optimizer状態が復元され、freshは0だった。
保存済みcodec/bridgeからstep2へ継続し、loss=72.83879852294922、同じ4 tensorの更新・保存・preflightを確認した。
process 97.453秒、peak allocated 17.513GiB。conditioningは未整列のままで、
2回の有限な更新は収束・生成画質の証拠にはしない。
step2成果物を公開APIで読込し、256px・4step・CFG1・seed63・skip_galleryで生成がHTTP200になった。
出力は淡い色のノイズ状で、概形保持を確認できない。unaligned warm-startの機能検証として記録し、
収束や画質回復の証拠にはしない。再開前後のmanifestのalignment/flow統計と固定bridge/noise buffer9件は
bit一致し、projection weight/bias4件だけが更新された。
APIモデル情報にlatent_channels=4固定の漏れを発見し、保存codecのchannel数と共通identity foldへ変更した。
frontendのModelInfo型、ModelLoadSectionの交換VAE表示、LoRASelector/VaeOverrideSelectorの
channel互換性判定がこの情報を使うことを静的確認した。修正後のAPI再読込で64ch・
vae_struct_native=false・vae_identity_native=false・Qwen 2.1 provenanceを確認し、
共通生成identity経路のCPU回帰49件とcompile/実importも通過した。
frontend build/type-checkは所有者検証のまま。
成果物・JSON・再現scriptはignored `local/verification/chimera_official_swap_v4/`に保持する。

交換前の同V4 warm-startを同prompt・256px・4step・CFG1・seed63で生成すると、
旧APIは全面黒PNGをHTTP200で返した。Chimeraのdecodeにlatent/pixelの有限値検出を追加して
再実行したところ、latentは有限だがVAE出力が非有限であることを実GPUで確認した。
生成入口のFP16指定に対し、元SDXL codecの`force_upcast=true`をloaderが尊重していなかった。
FP16要求かつforce_upcast有効のcodecをFP32で保持し、安全なFP16 codecは変更しない。
修正後は同じnative生成がHTTP200・有限値検出通過となり、全面黒は解消した。
出力は色のあるノイズ状で、promptの概形は確認できない。交換後の淡いノイズ画像と比較しても、
未整列のnativeに意味のある概形がないため、VAE交換の概形保持を評価できる比較元ではない。
nativeは0更新、交換済み成果物は2更新であり、等しい学習重みの厳密な比較でもない。
新規7件を含むCPU45件が通過（既存条件による4 skip）、変更ファイルのcompile・実importも
CUDA未初期化で通過した。PNGのfinite判定だけをVAEの有限性の証拠にはしない。
失敗応答・修正後native生成・比較画像は同作業フォルダの`native_*`に保持する。
保存済み交換step2のAPI再読込・同条件生成もHTTP200となり、latent/pixelの有限値検出を
通過した。64ch/16x・Qwen出所・両native=falseのモデル情報も保持し、元Mingを復元した。

#### 優先対象の現在の証拠と残作業

| 対象 | 実重みの機能検証記録 | 次に確認すること |
|---|---|---|
| Ming Design | 公式浮動DiT、16ch/8x→64ch/16x＋2段/deep4。Full step 2保存、523 optimizer状態、固定noise係数bit一致を記録 | 26層swapとswap無しのコスト比較は下表で完了。長いbuffer補充と異なるoptimizer条件は未測定 |
| Anima | 公式DiT/TE、同じcodec交換＋2段/deep4。公開API step 1→2、689 optimizer状態、保存したcodec/構造で生成を確認 | 512/1024pxの比較と24枚・2回途中補充を確認。多様なcaptionを持つ長期runは未測定 |
| SDXL | 公式ベース、4ch/8x→64ch/16x。公開API step 1→2、1683 optimizer状態、追加channel重みの更新を確認 | 1024pxのコスト比較は下表で完了。改善なしの原因別profileは未実施。DiT再配線は追加しない |

2026-10-07に保存済みAnima/SDXLのstep 2応答・宣言とMingの公式step 2ログを再確認した。
実重み成果物の一部はsmoke整理済みであり、この再確認は新たな公式GPU実行ではない。
現行コードではMing縮小格子のforward/backward・可搬復元、共通Gaussian、SD sampler正規化の
CPU回帰88件が通過。Mingの公開Full trainer＋partition global adapter＋交換codecの
Design/Layer×native/swap 4条件も通過し、CUDA未初期化を確認した。
この4条件はDiT再配線のGPU試験ではなく、小型実modelによる別の併用経路の検証。
少数stepのfiniteな更新は収束保証ではない。旧節の未学習画質「未受入」は測定上の制約として残し、
上記の機能検証結果を無効化するゲートにはしない。

#### Animaの実Full学習コスト比較

同じ公式Anima DiT（SHA256 `bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e`）と
同じ公式Qwen3 TEで、RTX 6000 Ada・BF16・batch1・Adafactor stochastic rounding・
gradient checkpointing・block swap無しを比較した。公開request/config変換を経て実Full trainerを実行。
各構成8更新、最初の2更新を除外した中央値。データは合成図形8枚だけで、交換校正も合成2枚。
checkpoint保存だけを検証subclassで省き、forward/backwardから成功optimizer更新のbookkeepingまでを測った。
caption/latent encodingはその区間から除外し、学習全体時間には含めた。
swap bufferは全8枚を保持するので、長いrunの補充・offload費用はこの表に含めない。

| 解像度 | 構成 | 更新中央値（秒） | 通常比速度 | 学習更新peak allocated（GiB） | process peak RSS（GiB） | 学習全体（秒） |
|---|---|---:|---:|---:|---:|---:|
| 512 | 通常 | 0.8045 | 1.00x | 8.405 | 8.85 | 12.125 |
| 512 | 64ch/16x交換 | 0.8985 | 0.90x | 8.414 | 9.81 | 14.469 |
| 512 | 交換＋既定2段/deep4 | 0.9220 | 0.87x | 8.406 | 11.14 | 13.625 |
| 1024 | 通常 | 1.7890 | 1.00x | 8.801 | 8.10 | 20.063 |
| 1024 | 64ch/16x交換 | 0.9375 | 1.91x | 8.413 | 10.04 | 14.953 |
| 1024 | 交換＋既定2段/deep4 | 0.7110 | 2.52x | 8.413 | 9.86 | 12.875 |

1024pxでは最初のforwardの全28blockの実入力をhookで確認した。通常64×64、交換のみ32×32、
交換＋U-netは32×32（8層）/16×16（16層）/8×8（最深4層）。
全層token総和は114688→28672→12544、token数二乗の総和は469762048→29360128→9453568。
後者はself-attentionの計算規模の指標であり、Flash/SDPAの実メモリや全FLOPではない。
trainable parameter数は通常2,091,068,928、交換の両構成2,091,929,216。
U-net再配線は重みを減らさず、64ch交換の入出力層・bridgeで860,288 parameter増える。
512pxでは速度改善がなく、1024pxでは改善した。固定費の影響は考えられるが、この測定だけで原因を断定しない。

6構成48更新のlossは有限で、全processがexit0。source SHA一致、交換宣言一致、
各層格子、checkpoint書込無しをCPU auditで照合した。単発8更新のため収束・品質回復・長期throughputは未証明。
VRAM peakは学習更新区間、host RSSは読込・校正・encodingを含むprocess観測で、測定範囲が異なる。
結果と再現scriptはignored `local/verification/anima_training_cost/`と`anima_training_cost_probe.py`に保持。
専用DB run/datasetは作らず、終了後に元Ming LayerをAPIで復元した。
優先対象以外の高い初期再現性の追求は後回しにする。

#### Animaの途中buffer補充を含む比較

上記と同じ公式重みSHA・1024px・batch1・Adafactor・block swap無しで、
合成画像24枚、latent/text buffer各8件、caption 2種類を3構成で揃えた。
各24更新で途中補充を2回ずつ実行し、補充後も最後まで更新できた。
更新時間は先頭2更新を除外した中央値。学習全体は初回encoding・校正・途中補充・cleanup込みで、
モデル読込とcheckpoint I/Oは含まない。

| 構成 | 更新中央値（秒） | 補充前後の更新間隔（秒、2回） | 学習全体（秒） | 全体の通常比速度 | 初回forward以降peak allocated（GiB） | process peak RSS（GiB） |
|---|---:|---:|---:|---:|---:|---:|
| 通常16ch/8x | 1.727 | 3.454 / 3.313 | 54.906 | 1.00x | 8.808 | 8.18 |
| 64ch/16x交換 | 0.656 | 3.000 / 3.094 | 30.719 | 1.79x | 8.420 | 10.15 |
| 交換＋既定2段/deep4 | 0.672 | 2.985 / 3.140 | 30.375 | 1.81x | 8.414 | 10.17 |

更新間隔は前の成功optimizer更新終了から次のforward開始までで、
encodingだけの専用timerではなくoffload/restore・batch準備等も含む。
VRAM peakは初回forwardでresetした後の途中encodingも含む区間で、前節の8更新とは測定範囲が異なる。
今回もVAE交換の全体時間短縮は確認したが、交換のみからU-net併用の差は約1.1%で、
追加の速度改善を保証しない。前節の8更新との差から原因を断定しない。
captionが2種類の短い試験であり、多様なcaption・長期run・保存込みthroughputや収束は未検証。

全72更新がfinite、3 processはexit0。CPU auditで合成24画像のhash一致、source SHA、
公開requestの共通設定、交換宣言、全28層の初回格子、latent形状、6回の途中補充、保存I/O無しを照合した。
result/logと再現scriptはignored `local/verification/anima_training_cost/1024/refill24_buffer8/`、
`image_training_cost_probe.py`、`anima_refill_audit.py`に保持する。専用DB run/datasetは作っていない。

#### SDXLの実Full学習コスト比較

公式SDXL base revision `462165984030d82259a11f4367a4eed129e94a7b`の全重みを使った。
測定前に6,938,078,334 bytes・SHA256
`31e35c80fc4829d14f90153f4c74cd59c90b779f6afe05a74cd6120b893f7e5b`が配布provenanceと一致した。
Anima比較と同じRTX 6000 Ada・1024px・batch1・BF16・Adafactor stochastic rounding・
gradient checkpointing・block swap無し・合成8枚で、公開config変換を経た実Full trainerを使った。
各8更新、先頭2更新を除外。checkpoint I/Oのみ省いた測定で、交換校正は合成2枚。

| 構成 | 更新中央値（秒） | 学習更新peak allocated（GiB） | process peak RSS（GiB） | 学習全体（秒） |
|---|---:|---:|---:|---:|
| 通常4ch/8x | 1.1090 | 11.169 | 14.44 | 15.641 |
| Qwen 2.1の64ch/16xへ交換 | 1.1010 | 11.203 | 14.35 | 17.891 |

約0.7%の更新時間差では速度改善を主張しない。VRAM削減も確認できず、
encoding・校正込みの学習全体は交換側が長かった。
実入力をhookで確認すると、latentは4ch/128×128→64ch/64×64、
down0/down1/down2/midの空間格子は128/64/32/32→64/32/16/16。
up側も対応する格子へ縮小しており、交換先の縮小率は配線済み。
SDXLはnative U-Netであり、DiTのresidual再配線を追加した試験ではない。
trainable parameter数は2,567,463,684→2,567,883,200で、419,516増えた。
格子縮小はparameter削減を意味せず、今回のFull設定ではstep速度/VRAMの効果が出なかった。
固定費が原因である可能性はあるが、原因別profileの証拠はまだない。

16更新のlossが有限で、両processはexit0。CPU auditでsource SHA・交換宣言・全7block格子・
保存I/O無しを照合した。8枚がswap bufferに収まる単発試験で、長期runや品質回復は未証明。
VRAMは更新区間のpeak、host RSSは読込・校正・encodingを含む観測である。
Animaとの基本条件は揃えたが、conditioning長はAnima512/SDXL77で、予測形式も異なる。
結果はignored `local/verification/sdxl_training_cost/`、scriptは`image_training_cost_probe.py`に保持。
DB run/datasetは作らず、完了後にAPI経由で元Ming Layerへ戻した。

#### Ming Designの実Full学習コスト比較

公式package revision `208087ada1486931692c1896f38d4cd16ff3df82`の52,881,456,709 bytesを確認した。
全manifest fileのSHAを計算し、LFS重みは配布SHAと一致。3構成で同一packageを使用した。
最後の構成では、直前にSHA照合済みでサイズ/mtimeが変わらない17重みの確認を再利用し、
小さい設定fileは再hashした。未量子化の公式DiTをFull trainerへ渡し、量子化展開は行っていない。
RTX 6000 Ada・1024px・batch1・BF16・Adafactor stochastic rounding・gradient checkpointing、
26層block swap・ring2・pin無しを3構成で揃えた。Anima/SDXLのswap無しとは区別する。
合成8枚、交換校正も合成2枚、各8更新、最初の2更新を中央値から除外。
公開config変換と実Full trainerを使い、checkpoint I/Oだけを省いた。

| 構成 | 更新中央値（秒） | 通常比速度 | 学習更新peak allocated（GiB） | encoder phase peak（GiB） | process peak RSS（GiB） | 学習全体（秒） |
|---|---:|---:|---:|---:|---:|---:|
| 通常16ch/8x | 6.3360 | 1.00x | 6.430 | 34.05 | 49.69 | 94.828 |
| Qwen 2.1の64ch/16xへ交換 | 3.5855 | 1.77x | 4.827 | 34.05 | 51.41 | 71.625 |
| 交換＋既定2段/deep4 | 3.2425 | 1.95x | 4.718 | 34.05 | 51.28 | 63.360 |

最初のforwardの全30層の実joint streamをhookで確認した。通常4448 token、交換のみ1376 token。
交換＋U-netは1376（8層）/608（18層）/416（最深4層）で、各層のcaption側352 tokenは残る。
全層token総和は133440→41280→23616、二乗総和は593541120→56801280→22493184。
これはjoint attentionの規模の指標で、全FLOPや実attentionメモリ量ではない。
trainable parameter数は6,154,901,056→6,156,449,664。交換の両構成は同数で、U-net化で重みは減らない。
交換のみからU-net併用への追加速度改善は約10%、通常比では約1.95倍。

24更新のlossは有限で、全processがexit0。CPU auditでsource一致・交換宣言・全層token・
caption prefix不変・checkpoint I/O無しを照合した。8枚がbufferに収まる単発測定で、
長期run・収束・品質回復の証拠にはしない。
学習更新のVRAMが4.72GiBでも、caption encodingは約34GiBを要する。
conditioner phase終了時にはallocatedが約33.94→0.69GiBへ下がり、component退避も確認した。
小さい学習更新peakだけを必要GPU容量として提示しない。host RSSは読込・校正・encodingを含む。
結果はignored `local/verification/ming_image_01_training_cost/1024/blocks26/`、
scriptは`image_training_cost_probe.py`と`ming_training_cost_audit.py`に保持。
DB run/datasetは作らず、完了後にAPI経由で元Ming Layerを復元した。
26層結果とblock swap無しの結果を区別する。後者の追加測定は次節に記録する。

#### Ming Designのblock swap無し比較

同じ公式package・合成8枚・1024px・batch1・Adafactor・gradient checkpointingで、
block swapだけを0にした3構成を各8更新測定した。先頭2更新を除外した中央値。
全構成でconductor無し、最初のforward前に全trainable ParameterがCUDA上にあることを確認した。

| 構成 | 更新中央値（秒） | 通常比速度 | 学習更新peak allocated（GiB） | encodingを含む更新前peak（GiB） | process peak RSS（GiB） | 学習全体（秒） |
|---|---:|---:|---:|---:|---:|---:|
| 通常16ch/8x | 5.2420 | 1.00x | 24.542 | 33.367 | 49.25 | 82.625 |
| Qwen 2.1の64ch/16xへ交換 | 2.0630 | 2.54x | 23.758 | 33.367 | 49.82 | 54.875 |
| 交換＋既定2段/deep4 | 1.7730 | 2.96x | 23.757 | 33.367 | 49.77 | 52.421 |

U-net併用は26層swap時の3.2425秒から約45%短縮した。
交換のみからU-net併用への追加短縮は約14%。この条件では48GiB GPUに全DiTを常駐でき、
転送を省く選択が成立した。ただし更新peakは26層swap時の4.718GiBから23.757GiBへ増える。
encoding等を含む更新前peakは約33.37GiBで、更新peakだけを必要容量として扱わない。
Adam系optimizer、より大きいbucketやbatch、長いbuffer補充への適用は別途確認する。
ユーザーrunやblock swapの既定値は変更しない。

24更新のlossは有限で全processがexit0。CPU auditで公式source・交換宣言・全30層の格子・
caption prefix・parameter数・保存I/O無しを照合した。格子とparameter数は前節と同じ。
少数更新のため収束や品質回復は未証明。専用DB run/datasetは作らなかった。
結果はignored `local/verification/ming_image_01_training_cost/1024/`に保持する。

Status: **P0〜P8 実装済み**。P8（SenseNova の pixel → latent）は §10.6 の受け入れ条件を
実重みで測定して満たしたため（測定値は §10.6 末尾）、ゲートを解除し
`TRAINING_FEATURE_ADVISORY["sensenova"]["vae_swap"] = "experimental"` に移した。
LoRA 系での拒否は他 arch と同様に残る。
フェーズごとの到達点は §11 の表を参照。

### 2026-10-07: 現在の対応範囲

Ideogram4の公式FP8 package（`ideogram-ai/ideogram-4-fp8`、revision
`ee79a7237b519f1402ceacf952f30c8a31ec5073`）を取得し、DiT両branch・TE・VAEの
全4重みファイル（27,526,985,054 bytes）のSHAを配布manifestと照合した。
`tools/convert_ideogram4_full_base.py`は各DiTの211個のrow-scaled FP8行列を、
native fallbackと同じ`weight.to(bf16) * scale.to(bf16)`でplain Parameter用に展開する。
各branchは約17.284GiB、CPU変換35.203/39.079秒、観測peak RSS約1.10GiB。
両branchそれぞれ9,279,288,448要素の全tensorが参照値と完全一致し、原本SHAも一致した。
これは公式FP8の実効値であり、量子化前の原本BF16精度の復元ではない。
provenanceにsource SHAと`recovered_unquantized_original=false`を保存する。
plain loaderはmeta構築・strict assignで不要な全モデルFP32初期化を避ける。
FP32 CPUではmapped offsetに依存するGEMM丸め差を避けるためaligned storageへcopyする。
変換拒否・native forward一致・学習勾配・Full保存復元・VAE swap・U-netのCPU回帰26件と
変更backendのcompile/実import（CUDA未初期化）が通過した。
修正後、公式両DiT・公式TEを実Full trainerへ読み込み、合成RGB2枚でQwen 2.1 VAE
（32ch/8x→64ch/16x）と既定2段U-net（最深4層）を併用して1更新・4分割保存した。
学習対象は両branch計18.56B、32block swap・ring2・pin無し・BF16 Adafactor fused。
両branchの入力projection更新を確認し、所要130.766秒、peak allocated34.573GiB。
optimizer/stateと校正済みbridge・U-netを保存した。再開・生成画質はこの1更新の証明に含めない。
公式全重みを使う交換後の生成画質の受け入れはまだ未了。
検証資産はignored `local/verification/ideogram_official/`に保持する。
公式34層の両branchをplain loaderでCPU実読込し、各9,279,288,448 parameterが
BF16・trainable、meta残留とFP8 moduleが無いことを確認した。TE/tokenizer/VAE/schedulerを
原本から保持した検証packageのpreflightも通過した。CPU実読込はGPU更新の証明とは扱わない。
公式両DiTのFull検証で、交換後のtoken格子を学習ループが元の16px strideで計算する漏れを
発見した。Qwen 2.1 codecは16x圧縮に2x2 packingが加わるためstride32が必要で、
256pxの64tokenへ16x16格子を渡すと最初のforward前に拒否されていた。
packed batch格子とLens/Ideogramのcache形状検証を、交換後wiringの圧縮率に従うよう修正した。
実codecの縮小率変更・縦長バッチ・cache token数・Full保存復元のCPU回帰6件、
変更backendのcompile/実import（CUDA未初期化）が通過した。
実Full checkpointの再開では、Ideogram判定後に専用loaderへ渡す分岐がなく、
SD/SDXLのsafe_openが分割index JSONを読んで失敗する漏れも発見した。
専用component loaderへ接続し、単一・分割checkpoint両形式のdispatch回帰を追加した。
格子・codec artifact・Full所有権・再開dispatchのCPU回帰は計8件通過。
修正後に公式Full step 1から再開し、1060 optimizer tensorを新規0で復元してstep 2を保存した。
再開後も両入力projectionが更新され、所要188.250秒、peak allocated34.573GiB。
保存後の全1060 optimizer stateはstep 2で、4shardの1306キーがindexのweight_mapと完全一致する。
校正宣言・U-net spec/hashはstep 1と一致し、stateのglobal_stepも2。
検証画像は合成図形のみ。初期値の画質や学習による画質回復をこの2更新で受け入れない。
Full成果物と監査結果はignored `local/verification/ideogram_official_full/`に保持する。
公式全重みのAPI生成検証で、専用loaderが`declared_vae`だけを返し、共有モデル情報が読む
`vae_identity`を返さない漏れを発見した。交換codecは復元済みでも`/models/current`が
nativeの32chを表示し、交換VAE warningやadapter互換性に必要なidentityが欠けていた。
専用loaderへidentity factsを追加し、実codec artifactと共有表示/preview/互換性のCPU回帰50件、
compile/実import（CUDA未初期化）が通過。API実読込で64ch・hash・出所・両native=falseを確認した。
frontendのModelInfo型、StartupContext、ModelLoadSectionの交換VAE表示経路を静的確認した。
owner build/typecheckは未実施。本変更は既存response fieldsの復元で、API parameter/defaultは変更しない。

公式FP8実効BF16のnativeとFull step 2の交換＋既定U-netを、赤い玩具車の同じprompt、
512px・28step・CFG4・seed63・両DiT32block swapでAPI生成した。両要求はHTTP200で完了し、
nativeは車体・タイヤ・台面を認識できたが、交換＋U-netは紫色の斑点へ崩れて車の概形を保てない。
所要123.672/93.015秒。この1組の比較を一般的なthroughput保証とは扱わない。
このcheckpointの校正は合成2枚で、40枚general校正やU-net無しの対照とは区別する。
API結果と画像はignored `api_native_quality_*` / `api_swap_unet_quality_*`へ保存し、
検証galleryを整理して元MingをAPI経由で復元した。交換側の画質は未合格を維持する。
U-netだけを外す対照は、indexだけの書き換えではshard宣言との不一致としてpreflightが拒否した。
拒否を弱めず、4shardのheaderとindexのU-net宣言を揃えて除いた独立対照をCPUで作成した。
元checkpointと全tensor payloadのSHAが一致し、VAE/bridge/学習済みDiT重みは同じまま。
CPU構築109.594秒。対照も同条件API生成がHTTP200で完了し、105.281秒で紫色の斑点状に崩れた。
従って今回の失敗はU-netだけでは説明できない。元checkpointと対照は変更せず保持し、
比較図をignored `local/verification/ideogram_official_full/quality_comparison.png`へ保存した。
対照の自身のgalleryを整理し、元Mingの復元を確認した。

次の校正比較用に、既存matrixのIdeogram→Qwen 2.1係数をCPUでpreflightした。
校正40項目の現在のrating:generalとpath一致、held-out項目の除外をAPIで再確認した。
matrixに用いたsource VAEのconfigが公式原本と一致し、重みSHA
`925ce3a08e8759174667f5e89384ba2b54dd81a87b7379dadb68a1a87b70b052`も公式配布値と一致した。
縮小率・channel・正規化・packing契約とkernel shapeが交換checkpointと一致し、係数は有限。
画像の再読込・再encodeは行っていない。このpreflightは係数の再利用条件の確認であり、
40枚係数での生成品質やnoise分布補正の成功はまだ未検証。

LTX公式nativeと交換済みFull step 5を、同一prompt/seed 63・384px・73frame・
24fps・30step・CFG3で比較した。nativeは赤い玩具車を認識できるposterを生成したが、
交換＋既定2段U-netは青い格子状に崩れ、車の概形を保てなかった。
両API要求はHTTP200、所要231.375/366.266秒。後者のpeak allocated/reservedは
36.969/44.559GiB。低stepだけが画質劣化の原因とはいえず、交換側の画質未合格を維持する。
nativeのposter確認を全frameの品質保証とは扱わない。両検証後に自身のgallery出力を整理し、
API再起動で元Mingを復元した。動画と応答はignored `local/verification/ltx_official_full/`の
`api_native_quality_media_0.*`と`api_swap_quality_media_0.*`に保持する。

Chimeraの新規paired_spatial交換は、共有SDXL初期化が選んだGaussian policyを実行境界にも適用する。
入力は`A x + alpha(t) b + sigma(t) delta(noise)`、出力velocityは従来のaffine写像に
`sigma'(t) residual(noise)`を加える。v1は`1-t`、v2/v3/v4は既存のendpoint-observable
noise係数を使う。polar系はこの項を時間driftへ加え、v4のdestruction座標の微分を掛けない。
これはpolar経路を線形経路へ置き換えるものではなく、既存のdirection/radius再構成を維持する。
txt2imgの実初期noise、img2img/inpaintの実drawと学習noiseを共通の露出scopeへ渡し、
CFGで同一露出を展開する。旧checkpointのpolicyは保持し、必要なnoiseが欠けた直接forwardは拒否する。
独立conv/時間微分参照、FP32/BF16実U-Net、Full adapter保存とoptimizer続行、
txt2img/img2img/inpaintの実draw一致、例外後のscope解除を含むCPU回帰301件が通過した。
14件skipにはchannel減少時の非対応Gaussian条件と既存optional条件を含む。
変更backendのcompile/実importはCUDA未初期化で通過。frontendのpolicy説明と既存API型・
defaults・編集保存経路は静的確認のみで、owner build/typecheckは未実施。
公式sourceからのChimera bootstrapのFull学習・画質検証はまだ未了。
取得済みのSenseNova原本revision `9feeeab8a2792514d109cd34589342a2cc1d4ab2`と
SDXL原本revision `462165984030d82259a11f4367a4eed129e94a7b`から、公開builderで
transplant bootstrapを構築し、原本content hashと全artifact headerのpreflightを通過した。
U-Netは2,567,463,684 parameter。CPU構築とpreflightは147.8秒、CUDA未初期化。
ignored `local/verification/chimera_official/bootstrap`に保持する。条件付けbridgeは未学習で、
transplantのdiffusion学習はheld-out alignmentを満たすまで拒否される。
このbootstrapの構築成功を、swap Full学習や生成画質の受け入れに置き換えない。
公式bootstrapの交換前bridge_alignを、公開request→config→実Full trainerで合成RGB2枚・
caption2件から1更新し、directory保存後の再開で2更新目を確認した。optimizerは35 tensorが
新規0で復元。bridgeの28.68M parameterが学習対象で、UnderstandingとU-Netは凍結を維持する。
所要111.2秒/108.6秒、peak allocated VRAM 24.181/24.185GiB（別APIプロセス分を含まない）。
bridge_alignでのVAE交換は段階契約により拒否されるため、この検証には交換を適用していない。
hidden cosineは-0.0275/-0.0117で、低いnormalized hidden MSEをalignmentの成功と見なさない。
未学習bridgeの状態はunalignedのまま保持する。held-out判定、交換後のU-Net Full学習と画質は残る。

この公式検証ではbridgeが更新されてもgradient normが0と表示される集計漏れを発見した。
共有Full集計は既知のrootに加えoptimizer所有parameterをcomponent付きで拾い、共有rootの重複を除く。
追加architectureの独立moduleにも適用され、adapter分類がある場合はその分類を優先する。
Chimera/future module、SenseNova、LoRA、fused、step-overheadのCPU回帰56件が通過した。
修正後に公式step2から35 optimizer tensorを新規0で再開し、step3のbridge更新・保存が通過した。
gradient normはtotal/conditioningとも1.3367、凍結U-Netは0。step3は113.8秒、peak24.185GiB。
全3checkpointのU-Net 1,680 tensorとVAE 248 tensorは、bootstrapをexport dtypeへcastした値と
全要素一致し、bridge学習が凍結tensorを更新していないことを確認した。

held-out alignmentの準備で、teacher padding maskがbridge lossへ渡されていない漏れを発見した。
SDXL donorの両tokenizerから実token maskのunionを取り、固定77行のteacher maskとしてcollateする。
hidden normalized MSE、RMS MSE、hidden cosineを実tokenだけで集計する。pooled lossは従来通り。
明示maskがない旧auxの演算は維持し、不正shape/dtypeや空maskは拒否する。
paddingだけの一致でhidden cosineが良く見えない独立参照、paddingへのzero gradient、
producer/tokenizer unionとcollateを含むChimera CPU回帰221件が通過した（14 skip）。
変更moduleのcompile/実importはCUDA未初期化で通過。公開API parameter/defaultは変更していない。
公式UnderstandingとSDXL CLIP teacherで、合成caption 48 train/12 validation/12 held-outを
事前固定し、固定seed・1200更新のbridge検証を実施した。実画像は使わない。
teacher再encodeの最大差は0、BF16 autocastのhidden/pooled NRMSE上限は0.002465/0.005170。
loss係数は学習captionだけの各項の初期平均から1.5214e-5/0.0010979と測定して固定した。
最終held-outのBF16 hidden cosine平均0.3371・pooled平均0.6696、hidden RMS relative上限0.1421、
pooled NRMSE上限0.7992だった。FP32でもほぼ同じで、dtype差ではなく未見captionへのalignmentが未達。
事前のcosine平均0.9・最小0.8、hidden RMS 0.15、pooled NRMSE 0.25の全基準は満たさず、
checkpointはunalignedを維持する。少数templateのloss減少でtransplantの学習gateを解除しない。
追加のconditioning学習・held-out受入、VAE交換後の公式Chimera Full学習と画質は残る。

公式Ming Designの固定revision `208087ada1486931692c1896f38d4cd16ff3df82` の全BF16
componentを取得し、合成画像2枚で実Full trainerの1更新→保存→再開→2更新を確認した。
16ch/8xからQwen 2.1の64ch/16xへのpaired_spatial交換、Gaussian補正、2段U-netを併用し、
523 optimizer stateを新規0で復元した。固定Gaussian buffer 5個は保存間でbit一致する。
INT8からのmaterializeや既存runの重みではなく、公式の浮動小数点DiTを使用した。
これは機能検証であり、Mingの画質受入は未完。

公式Ming Layerもrevision `9fabca8b62a67f1f53a957d46389c00451c11e52` の35ファイルを
取得・検証した。Designと同じsafetensorsはSHA照合後に再利用し、原本は変更しない。
RGBA合成データ2件を、補助canvas（loss重み0）＋2 layer（各重み1）と参照1枚の
sidecarで実dataset loaderへ通した。公式浮動DiTから同じ64ch/16x交換と最深4層の
2段U-netを併用し、実Full trainerの1更新→保存→再開→2更新が通過した。
525 optimizer stateを新規0で復元し、固定Gaussian buffer 5個はbit一致する。
所要103.2秒/170.2秒。交換先の実契約はRGBA入力4chで、RGB交換先のopaque alphaとは異なる。
保存step2のbundleも生成APIから64ch・Layer profileとして読み込み、256px・2stepの
合成参照img2imgが補助canvas＋2 layerのRGBAを返した。Gallery行は作成せず、専用出力だけ整理した。
MLLM 15,283、connector 338、projection 8、VAE 238 tensorの保存shard bytesはstep1/2で同一。
DiTの最初のquery weightは1,633,416要素が変わり、平均絶対更新は3.6012e-5だった。
これは機能検証であり、レイヤ分離・alphaの画質受入は残る。

Layer検証では、保存前の全component CPU退避で空きRAMが3.24→1.35GiBへ減り、
検証用memory guardが保存を停止した。DiTのCPU退避は約2.71GiBで、保存後のstate量は
DiT 11.47GiB、conditioner 35.04GiB、VAE 0.63GiB（state_dictのalias重複を含む）。
2GiB shardでも再現したためshard縮小は撤回した。main生成modelを検証中だけ未読込にし、
空きRAM約56GiBを確保すると保存・再開が完了した。起動設定は元のbytesへ復元した。
この運用回避をcheckpoint常駐設計の改善やWindows heap残留の解消とは見なさない。

Layerの512px・12step・CFG2・参照1枚・2 layerを、別のgeneral画像40枚の校正と
held-out general画像1枚（2 seed）で通常/U-net/交換/併用の4条件で比較した。
所要は通常25.98/26.61秒、U-net17.81/18.03秒、交換9.86/9.95秒、併用8.03/8.03秒。
target tokenは3,072→768で、peak allocatedは通常/U-net18.02GiB、交換/併用22.30GiB。
交換単独は人物の概形を残すが背景・alphaが崩れ、U-net条件はほぼ単色で概形を失うため未達。
通常のseed63は人物/背景を分離するが、seed64は小物だけが別layerになる差もある。
これは不透明general画像の校正であり、native Layerのcutout分布を検証していない。

学習時の校正もprimary完成画像だけを選び、教師RGBA layerを落としていた漏れを修正した。
preflight recordからloss重みが正のtargetを先に集め、参照画像を加えてdeduplicateし、
既存の画像数上限と決定的subsetで選ぶ。Designとrecordを持たない直接校正は従来経路を維持する。
校正ループの入力を合成encoderで観測し、透明cutout、不透明参照、zero-weight教師の除外、
最小/十分な画像数上限のcoverageを検証するVAE/Gaussian/dataset CPU回帰99件が通過した。
compile/実importはCUDA未初期化で通過。既存checkpointの係数は再校正しない。
修正後も同じ公式Layer全重みで新規Full 1更新→保存→再開→2更新を検証した。
preflightの正重みRGBA教師4枚と参照2枚の計6枚が実校正に入り、所要114.4秒/152.1秒。
525 optimizer stateを新規0で復元し、再開では再校正されない。
固定buffer 9個（Gaussian 5個を含む）はbit一致し、学習対象の入出力projection 4個は
再開後の更新で変化する。実ログ・係数比較は `local/verification/ming_official_layer_rgba_full/`
に保持する。合成画像による機能検証であり、実画像の画質受入とは分ける。

続いてheld-out general評価画像を除いた別のgeneral 8枚を、同じ公式未交換Layer modelで
分解した。正重みteacher layer 16枚＋不透明参照8枚を修正後の校正選択経路へ渡し、
512px・12step・CFG2・seed63/64の交換単独/2段U-net併用を比較した。
通常生成の既存4結果は再利用した。不透明40枚との比較は校正画像数も異なる。
交換単独は人物の概形を残し、seed63 layer1のalpha<16の割合は9.91%、
seed64 layer2は98.39%となり、以前の黒っぽい背景は一部改善した。
ただしseed63は両layerに人物が重複し、seed64の小物も復元されず、分離の画質受入は未達。
U-net条件は交換前から概形を失い、新校正でもほぼ単色のまま。交換単独10.00/9.98秒、
併用8.00/8.02秒で、target tokenは768、peak allocatedは22.30GiBだった。
比較図と全結果は `local/verification/ming_layer_rgba_quality/` に保持する。
この比較の係数は検証用であり、本番へ固定配布しない。公式原本は変更せず、生成modelは復帰済み。

GPU検証で、block swap初期化時に常駐層だけがCUDAへ移り、外側IOがCPUに残る配置を
校正前のdevice確認が拒否する不具合を修正した。配置の判定からconductor所有の全main層を除き、
実際の移動では常駐層も移し、swap対象のCPU masterは維持する。
CPU回帰39件と小型実CUDAで初期配置・CPU/GPU移動・master storage保持を確認した。
実画像は使わず、公式重みはignored `local/verification/ming_official_design`へ保持する。
検証checkpointは終了後に削除し、小さな診断・係数だけ`ming_official_full_results`へ残した。

保存済みMingを生成APIで読込む際のlatent channel固定値も修正した。
交換先codecの由来を復元し、共有identity処理へ渡してchannel数・圧縮率・正規化と
VAE交換warningを反映する。tinyのcaption幅も維持し、Design/LayerのFull bundleを含むCPU回帰47件が通過。
生成APIが操作するtiling制御は共有`NormalizedFrameVAE`からinner codecへ委譲した。
実AutoencoderKLのtiled/untiled decodeを独立oracleと照合し、共有codec/Ming生成のCPU回帰82件が通過した。
公式重みから2更新した交換U-net bundleも生成APIから読込み、256px・2stepの推論/decodeが成功した。
モデル情報は64ch・VAE交換済みを示し、既存frontend型/交換warning表示の経路を静的確認した。
これは画質の評価ではない。元のMing Layer選択へ戻し、専用smokeのcheckpoint・出力を整理した。
dataset/run/gallery DB行はこの検証では作成していない。

公式Ming Designの1024px・12step・CFG1を、3 prompt×2 seedで通常/U-net/交換/併用の
4条件と、元解像度24層を残す狭い2段U-netで比較した。校正画像40枚は使用直前にdataset itemの
rating=generalとpathを照合した。256pxと512px校正を比較し、実画像・係数・生成画像はgitへ含めない。
受入基準は完全復元ではなく概形・配置・主要色の保持とするが、単色や色の塊だけでは合格にしない。
交換単独では本やブロックを認識できる例がある一方、標準U-net併用では概形を失う例があり未達。
512px校正だけでは解消せず、狭いU-netも輪郭の改善と引換えに配置・対象の変更が残るため既定値に採用しない。
通常生成自体にもpromptと異なる対象や役割名の文字が出るため、同じ3 promptのchat/raw/構造化入力で
通常/交換を18枚比較した。rawや構造化だけでは解消せず、交換後に対象が変わる例もあるため画質は未達。
本番の入力形式は変更しない。固定source revisionの公式関数を同じ依存版・ロード済みcomponentへ適用し、
3 promptのconditioning 2 stream（6条件）とDiT予測t=0.99/0.5/0.01（9条件）がbit一致した。
公式pipeline/forwardでの1024px・12step・seed63のRGBA bytesも通常生成と一致した。
これは今回変更したwrapper/関数の差を否定する対照であり、旧Transformers環境の公式standaloneとの
同等性や、MLLMの互換化・初期化の全体を証明するものではない。元のprompt追従と交換の画質は未達のまま。
channel数が異なると同じseedでも初期noiseは一致しない。これはpixel単位の復元一致試験ではない。

最初の比較ではcaption phaseの未使用CUDAキャッシュが残り、VRAM約48GiB・空きRAM約9GiBで
U-net生成が大幅に遅延した。Ming生成のphase境界で全componentをCPUへ退避した後に
未使用キャッシュを解放する。CPU処理と未初期化CUDAには触れない。CPU回帰35件、compileと
実import、実CUDAで未使用予約86MiB→0の解放を確認した。
解放条件を揃えた512px校正の6例平均は、通常11.68秒/U-net6.17秒/交換4.12秒/併用2.98秒、
狭いU-netは通常10.38秒/交換3.77秒。計測はcondition encoding・model loadを除き、decodeを含む。
速度の成功を画質受入には使わない。専用DB/run/gallery行は作成していない。

校正設定panelのfrontend固定arch一覧からH3が漏れていたため、VAE source selectorと同じ
backendの`vae_swap` capabilityによる表示条件へ統一した。H3にもpaired_spatial初期化・
校正画像/clip数・target校正解像度が表示され、LTXと同じbundled RGB codec/DiT条件を示す。
対応architectureの追加時もpanelの固定一覧を更新する必要はない。
API型・defaults・request serialization・編集復元・非対応archへの切替時のsource解除を静的確認した。
公開parameterは追加せず、backend capabilityと既存`PARAM_KEYS`を使う。owner build/typecheck・実UI受入は未実施。

Ming Design/Layerの新規paired_spatial交換も、targetの空間縮小率が強くchannel数がsource以上なら
`gaussian_row_orthogonal_v1`を選ぶ。native時間`1-σ`に合わせ、入力へ`σ`補正、
出力へ`x0_minus_eps`符号のnoise residualを適用する。参照入力はclean affine写像のままとし、
native headが追加で返す参照frameのnoiseはゼロにする。LayerのF軸は独立画像として維持する。
学習・定期sampleと生成のCFG、U-net、partition/global adapter、single/multi style、
Reference Guideへ実露出noiseを渡す。guideの混合重みはnoiseにも適用し、Layerの補助canvasを除外する。
生成時の初期noiseはvendor pipelineの実drawを捕捉し、frame-major順序を保ってCFGへ展開する。
未追跡のstochastic/別schedulerはGaussian checkpointだけで拒否し、例外・cancel時はnoise scopeを解除する。
既存checkpointのpolicyとchannel減少のlegacy演算は維持する。

実Full trainer検証で既存のMing交換にも初期化順序の不具合を発見した。
component loaderは最終`trainer.arch`の作成前に実行されるため、交換時はlocal handlerを解決する。
最終handlerの生成でも交換VAEからwiringを解決し、24channel・16x・32pixel整列幅を保持する。
小型実DiT/VAEの学習・投影oracle・Design/Layer・FP32/BF16・U-net・CFG・style/guide・
partition/global・校正・保存復元・cancelの29条件が通過した。
API request→config生成→実Full trainerの校正・MNT2/累積2・partition4/global/guidance・
native bundle保存/読込もDesign/Layerで通過した。固定Gaussian bufferは保存復元でbit一致する。
MNT2・CFG dropout・guidance・保留gradient付きの途中再開も、CPUのtensor配置を揃えたfixtureで
非中断学習とnoise/caption/予測・parameter・optimizer stateがbit一致する2条件が通過した。
通常のCPUロード配置ではGEMM丸めによる予測差が最大3.6e-7あり、配置を跨ぐbit一致は保証しない。
旧経路・公開Full・全Ming再開条件を含む最終CPU回帰207件、追加の2参照common_concept style2件が通過。
変更backendのcompile/importもCUDA未初期化で通過した。
frontendの既定policy説明へMingを追加し、既存API型・default・編集/保存経路を静的確認した。
owner frontend build/typecheck、Layerの公式全重み交換Full学習、両profileの画質受入は残る。
このCPU回帰では実画像・GPU・API runを使わず、ignored `local/verification/ming_gaussian_*`へ診断を保持した。

画質の受入は完全な復元ではなく、概形・主要色を一定水準で保持することを目安とする。
これは変換行列・空間畳み込み・noise補正の改善を省く理由にはしない。
H3→LTXの色block主体の未学習出力はこの水準を満たさず、画質未受入を維持する。
その後のowner指示により、動画VAE交換の画質は深追いしない。
この結果は制約として残し、以降は動画の配線・保存復元・学習/生成の機能検証を優先する。

FLUX.2のGaussian補正は、共通投影境界・学習・定期sample・生成backendへ配線した。
native forward、block swapの直接投影、CFG/NAG、参照prefix/suffix、KV抽出/再利用で
target tokenだけの実noiseを渡す。clean参照にはゼロnoiseを使い、非ゼロ参照時刻は
参照noiseを受け取る契約がないため拒否する。contextは例外時も解除し、legacy演算は維持する。
Gaussian学習はflow/velocity、sampleはdeterministic flowに限定し、未追跡のVP/stochasticを拒否する。
CFG+NAGでtext batchが3行、modulationが2行となる既存不一致も修正し、
text/single modulationを同じNAG順序へ展開した。Gaussian/legacy双方のCFG/NAGで確認した。
定期sampleの参照encodeはnormalize import漏れを修正し、参照tokenをscheduler更新・decode対象から除外した。
参照は毎step固定入力へ追加し、生成対象だけを更新・decodeする。
実小型DiTの投影oracle・FP32/BF16・native/swap/U-net・CFG/NAG・KV・保存復元29件、
U-net等を加えた実行では41件が通過し、追加の合成参照付きsample2条件、実学習opsの
標準/混合精度×block swap4条件も通過した。backend compile/importはCUDA未初期化で通過。
直接noise keyword・EMAコピーの独立性・KV失敗時context解除の追加2条件も通過した。
生成backendのtxt2img/img2img/inpaintもtargetの固定露出noiseを渡す。
Image-Edit参照はcleanのまま毎step追加し、single/multi style captureには各参照自身のnoiseを渡す。
inpaintの保持領域は既存の次σへの再加noiseと最終clean復元を維持する。
新規paired_spatial交換はtargetの空間縮小率が強くchannel数がsource以上なら
Gaussianを既定選択する。既存checkpointのpolicyとchannel減少のlegacy演算は維持する。
小型実DiTによる通常/CFGの生成3経路、style guidanceとsingle/multi style、
学習・投影・校正・保存復元をまとめたCPU回帰46件が通過した。
追加の参照あり/なし×通常/CFG×生成3経路とstyle4条件（計16件）も通過。
single/sharded×FP32/BF16×channel増減の校正・保存復元8条件では、既定policyの選択と
Gaussian固定bufferのbit一致、固定係数のFP32維持、channel減少時のlegacy維持を確認した。
frontendの説明へFLUX.2を追加し、既存API型・default・編集復元/保存経路を静的確認した。
上記CPU回帰では実画像・GPU・API runを使わず、ignored `local/verification/flux2_gaussian_*`へ診断を保持する。
公式`black-forest-labs/FLUX.2-klein-base-4B`の固定revision
`a3b4f4849157f664bdbc776fd7453c2783562f4d`の未量子化BF16 DiTで、合成画像2枚を使い、
32ch/8x→Qwen 2.1の64ch/16x、paired_spatial/Gaussian/2段U-netの実Full trainerを確認した。
1更新→保存→再開→2更新が成功し、173 optimizer stateを新規0で復元した。
出力headの重み更新と固定Gaussian buffer 5個の保存間bit一致も確認した。
保存済みbundleの生成API読込で、FLUX.2だけ共有VAE情報の反映が抜けていたため修正した。
関連CPU回帰56件、compileとCUDA未初期化の実importが通過し、API再起動後は64ch・交換VAEの
由来とwarning・2段U-net構造が復元され、256px・2stepの推論/decodeも成功した。
frontendの既存ModelInfo型・交換warning/チャネル表示経路を静的確認した。
元のMing Layer選択へ戻し、専用checkpoint・optimizer・outputsを整理した。
DB run/dataset/gallery行は作成していない。公式sourceはignored `flux2_official_base4b`、
小さな診断・変換係数は`flux2_official_full`へ保持する。
これは機能検証であり、owner frontend build/typecheckとFLUX.2の画質受入は残る。

同じ公式BF16 DiTで、1024px・50step・CFG4、3 prompt（狐と青い本／果物2個／青い車）×
2 seedを通常・2段U-net・交換・併用の4条件、計24枚で比較した。
校正40枚は使用直前にrating=generalとpathを照合し、512pxでpaired_spatial/Gaussianを校正した。
交換単独の6例は対象を識別でき、概形・配置・主要色を残すが、粒状・格子状の劣化と
姿勢・画風・洋梨の形の変化が残る。詳細品質の受入や同一seedのpixel復元は主張しない。
標準U-net併用では両seedの狐と本の概形が大きく崩れ、未達とする。
通常VAEのU-net対照にも本の配置・車の形の劣化があり、交換単独の問題と混同しない。

target token数は4096→1024。6例平均の生成関数全体は通常56.33秒／U-net37.01秒／
交換19.58秒／併用14.44秒、CUDA peak allocatedは順に8.39／8.69／13.87／13.87GiB。
これはcaption・phase移動・decodeを含み、先行条件でprompt cacheが温まるため、
純粋なattention速度比として扱わない。target VAEの違いでピークVRAMは増えた。
比較PNG・係数・目視診断はignored `local/verification/flux2_official_quality`に保持し、gitには含めない。
DB run/dataset/gallery行は作成せず、APIのMing Layer選択は維持した。
独立検証プロセスの終了後はbackend RSS4.65GiB、空きRAM59.52GiBを確認した。
FLUXの交換単独について限定的な概形保持の証拠を得たが、U-net併用と全アーキテクチャの受入は未完。

追加で元解像度19層・半解像度2層・最深部4層の狭い2段FLUX U-netを、同じ3 prompt×2 seedの
通常VAE／交換VAEで12枚比較した。generalだけで校正した保存済み係数を再利用した。
交換併用でも6例の対象を識別でき、標準併用から改善したが、耳・本の配置・果物の形・余分な車輪と
格子状の劣化が残る。既定presetは変更せず、詳細品質の受入も主張しない。
生成関数全体の6例平均は通常47.16秒／交換17.48秒で、比較時のprompt cache条件の注意は同じ。
診断はignored `flux2_official_quality/narrow_visual_review.json`、比較PNGは同じdirectoryに保持する。

公式`MiniT2I/MiniT2I` revision `5b4da2870d1554992670d1005567e9d55b1b37bb`のB/16全浮動小数点重みと、
公式`google/flan-t5-large` revision `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a`を取得し、サイズとSHA256を照合した。
合成画像2枚を使い、RGB pixel（3ch/1x/patch16）からQwen 2.1（64ch/16x/patch2）へのpaired_spatial交換と
標準2段U-netを併用した実Full trainerの1更新→保存→再開→2更新、出力head更新を確認した。
374 optimizer stateを復元した。ログには5 start freshが出るが、前後とも保存stateは374で、
現行forwardが使用しないt_embedderの4 parameterとpooled_embedderの1 parameterにはstateがない。
全trainable parameterにoptimizer stateがある、あるいは学習勾配が届くという主張はしない。
保存済みbundleを生成APIから読み、64ch・交換VAE・2段U-netを復元して256px・2stepの推論/decodeが成功した。
元のMing Layer選択へ戻した。この小さい生成は機能検証であり、画質比較とは分ける。

最初のFull学習で、FP32 optimizer masterのRMSNorm weightがBF16 activationをFP32へ昇格し、
Q/KとVのdtype不一致が発生した。RMSNorm出力を入力dtypeへ戻し、通常/U-net×autocastの
小型実forward/backward 4条件で再現失敗→通過を確認した。関連MiniT2I CPU回帰79件と
compile・CUDA未初期化の実importが通過し、その後の公式Full/API検証も成功した。
新しいAPI parameterやdefaultは追加していない。実画像は使わず、sourceと診断はignored `local/verification`に保持する。

その後、同じ公式B/16・FLAN-T5全重みで512px・100step・CFG2.5の画質比較を行った。
狐/本・果物・車×seed63/64×通常/標準2段U-net/交換/交換併用の24枚を確認した。
通常は対象を識別でき、未学習U-netはぼけと構図変化がある。交換側12枚は格子模様となり概形の受入を満たさない。
target token数は1024→256だが、生成関数全体の平均は通常5.58秒／交換5.91秒、
交換併用6.05秒だった。TE・phase移動・decode・cache条件を含み、attention単体の速度を表さない。
Qwen VAEの追加で観測CUDA peak allocatedは通常0.685GiB／交換4.423GiBになった。

general40枚の校正係数を再利用し、RGB側の行直交noise、gain 0.125、noiseゼロを各6枚比較した。
さらにgeneralのratingとpathを画像を開く直前に再確認し、縮小RGB patchから公式patch特徴の
平均poolへのridge線形回帰を行い、同じnoise3条件×6枚を比較した。追加36枚も対象を識別できない。
これらはignored prototypeであり、本番のpolicy・既定値・学習済みcheckpointを変更していない。
合成生成画像3枚のclean codec対照ではRGB→交換VAEでも対象と主要色を識別できるため、
出側3×3変換だけで全生成の模様化を説明することはできない。
公式入側patch投影の実rankは128、RGB patch16→2の集約後は12だった。
次の候補はRGB側だけでなくpatch特徴側のnoise共分散を保持する補正であり、原因確定や品質回復済みとはしない。
公式[mmdit.py](https://github.com/Hope7Happiness/minit2i-torch/blob/main/diffusers/mmdit.py)も
joint blockとfinal layerがvecを使わないため、この調査では独自のtimestep演算を足していない。
全60枚の記録、比較PNG、clean codec対照、係数はignored `minit2i_official_quality`に保持する。
検証processは正常終了し、APIはMing Layerのまま待機、backend RSS 4.65GiB・空きRAM約58.19GiBを確認した。

続けて、公式pixel patch投影の`W W^T`を交換先64ch×patch2のnoiseから再現する
固定投影を作り、実patch埋め込み直後で既存noiseとの差分だけを加えた。
等倍・半分・clean patch回帰併用・標準2段U-net併用を各6枚、共通component版を6枚の計30枚で確認した。
等倍とcomponent版では格子模様から狐/本・リンゴ・青い車の識別まで改善するが、
洋ナシの欠落、切れた構図、ぼけが残る。半分は模様化し、U-net併用は大きく崩れる。
全面的な品質受入とはしない。component版の生成関数全体は平均4.74秒、token数は256のままである。
追加の実画像・学習run・gallery DBは使わず、全90枚と係数をignored directoryに保持する。

`components/patch_noise_alignment.py`へ凍結FP32の共通補正を切り出した。
private RNGで直交基底を作り、sourceの共分散とcapture時のnoise写像を保存する。
縮小先のpatch次元が不足する場合は近似rankと共分散誤差を記録し、完全保存と主張しない。
clean境界・勾配・非正方形格子・保存復元・不正state・global RNG非消費のCPU検証が通過した。
その後、新規MiniT2I pixel→VAE交換へ自動設置し、paired校正完了時に係数を固定する本番配線を追加した。
宣言metadataの`patch_noise`からsingle-file復元時に同じmoduleを構築し、
学習の各露出、通常/img2img/inpaintとsingle/multi参照の個別noise、定期sampleの生成loopへ接続した。
ContextVarのscopeでCFG/NAG/NegPipのbatch展開とcancel/例外後の解除を扱う。
既存checkpointは宣言がないため従来の演算を維持する。
diffusers directory形式もalignment宣言から校正moduleを構築し、全shardの宣言一致を確認する。
外部codecのlocator/hashを解決してから読み込み、宣言が欠ける交換artifactは拒否する。

静的確認で、MiniT2IのNAG/NegPipが外側modelを迂回してraw MMJiTを呼び、
既存paired_spatial入出力変換を落としていた点を修正した。両wrapperはmodel境界を呼ぶ。
縮小先channelが元より少ない実tiny modelでCFG有無と両guidance/併用を検証した。
既存U-net+guidanceの明示的refusalは維持し、例外後もactive flagを解除する。
compile・CUDA未初期化の実import、新規/既存Gaussian・MiniT2I境界の76件が通過した。
style参照のraw-net呼出しも外側model境界へ変更し、各captureのscopeにその参照noiseを渡す。
single/multi styleの実tiny forward、metadata復元と学習勾配、3生成mode、例外解除を含む
65件のCPU回帰と変更backendのcompile・CUDA未初期化の実importが通過した。
検証終了後はAPI待機/Ming Layer、backend RSS 4.65GiB・空きRAM約58.47GiBだった。

自動設置を含む公式B/16全重みの実Full trainerを合成画像2枚で再検証した。
1更新→保存→再開→2更新で出力headが更新され、374 optimizer stateを復元した。
固定patch noise buffer 7個はstep1/2でbit一致し、浮動小数点係数はFP32を保持した。
保存済みbundleをAPIから読み、64ch・交換VAE・標準2段U-netを復元し、256px/2step生成が成功した。
これは学習・復元の機能検証であり、追加学習による画質回復の検証ではない。
今回のFull smoke checkpoint/optimizerだけを削除し、係数・JSON・生成診断と公式元重みは保持した。

本番生成経路でも512px・100step・CFG2.5、3 prompt×2 seedを通常/標準U-net各6枚で比較した。
保存済みgeneral-only校正係数を再利用し、新たな実画像は使用していない。
通常swapでは狐/青い本、リンゴ、青い車が概形として読める一方、梨の欠落・構図・細部の崩れが残った。
標準U-net併用では本の欠落や色塊化が強く、全ケースの概形保持という画質条件は未達である。
生成全体の平均は通常5.22秒、U-net4.72秒（text encoding・decodeを含むためattention単体の比較ではない）。
比較図は未追跡の`local/verification/minit2i_official_quality/production_comparison_{63,64}.png`に保持した。
検証process終了後はAPI待機/Ming Layer、backend RSS 4.65GiB・空きRAM57.83GiBだった。
この回復は検証processの終了とAPI再起動後の確認であり、モデル切替時のnative RAM残留の根治とはしない。

directory復元追加後、dense/U-net・single/shardedと宣言不一致拒否、実VAE locator復元を含む
70件のCPU回帰とcompile・CUDA未初期化の実importが通過した。
公式B/16全重みでも、交換Qwen VAEを自己記述可能な別directoryへ書き出して参照し、
標準2段U-net・64ch/16倍codec・固定patch係数をdirectoryから復元した。
全stateと保存前後のGPU予測はbit一致した。検証用DiT重み約492MiBは成功後に削除した。

SenseNovaは配布元`sensenova/SenseNova-U1.5-8B-MoT`のrevision
`9feeeab8a2792514d109cd34589342a2cc1d4ab2`、BF16の8 shardを取得し、サイズとSHA256を照合した。
全1,116 tensorのdtype/shapeをnative treeと照合し、bare-key index＋sibling config/tokenizerの
読込を追加した。native BF16の588 decoder Linearを量子化せずFull学習へ渡し、Qwen 2.1 VAE
64ch/16x＋標準2段U-netとの併用で1更新→9 shard保存→再開→2更新を確認した。
再開はoptimizer 567 tensorを復元、0 fresh、元BF16の凍結understanding halfをtensor一致で検証した。
保存済みbundleの公開API読込・256px/2step生成も成功し、元Ming Layer選択へ戻してAPI再起動後に解放を確認した。
CPU回帰243件＋12 subtest、compile・CUDA未初期化の実import、OpenAPI構文が通過した。
明示int8 exportはnative BF16の学習・凍結両halfを量子化し、live weightを変更しないこともCPU検証した。

公式全重みの512px/50step/CFG4、狐・果物・車×2seedを、通常・標準U-net・交換・併用の4条件、
全24枚で比較した。通常6枚は対象を識別できたが、native U-netは強いぼけと縞、交換denseは
黒白の格子がpromptをまたいで優勢、併用は暗い色block/縞となり、画質は未受入。
生成全体の6例平均は21.11/21.63/18.21/17.84秒、ピークallocatedは32.96/32.96/34.13/34.13GiBだった。
初回準備・caption・decodeを含み、通常とU-netの初回費用が異なるため、attention単体の高速化率とはしない。
比較図・係数・ログはignored `local/verification/sensenova_official_quality`に保持し、画像をgitへ含めない。
検証用step1/2 checkpointとoptimizer計66.67GiBは、alignment係数・metadata・state・API結果を保持して整理した。
公式元重みは保持する。学習/復元の機能受入と画質未達を分け、pixel入力Convのnoise共分散と
resolution noise scaleを次の候補検証対象とする。

追加の入力Conv noise共分散補正を公式全重みで試作した。元の1024×768投影の共分散から
交換先64ch×2×2で保持可能な上位256成分を取り、calibrated bridge＋縮小したConvが与える
noise応答との差を入力embeddingで補正する。元covariance全体の完全復元ではない。
target noise scaleを維持して元noise gainを補う候補と、resolution noise scaleを元pixelモデル相当へ
戻す候補を、各3prompt×2seedで比較した。両候補の全12枚で狐と青い本、赤いリンゴと黄色い洋梨、
青い車を識別できた。ぼけ・細部欠落・色/構図の差が残り、追加学習していない。
これはU-netなしの候補試験に限る概形回復であり、本番配線・save/resume・U-net併用の受入ではない。
校正は既存general40枚の係数を再利用し、新しい画像は生成prompt由来のみ。
比較図は同directoryの`noise_comparison_{63,64}.png`に保持した。

target scale維持のnoise補正と標準2段U-netの併用も同じ6条件で確認したが、
淡い縦縞・色blockが優勢となり、対象を識別できず画質未受入である。
比較図は`patch_unet_comparison_{63,64}.png`に保持した。検証process終了後の空きRAMは58.50GiB。
高解像度層を多く残す候補は別のtopologyとして比較し、標準presetを変更しない。
outer `[28,40)`・inner `[34,38)`の狭い2段も6枚を比較した。元解像度30層を保持するが、
狐/車はほぼ白地、果物は赤黄のblockとなり、概形保持は未達だった。
`patch_narrow_comparison_{63,64}.png`に全6枚を保持する。生成平均23.28秒・peak allocated34.13GiBで、
初回準備・caption・decodeを含む。層数配分だけで併用画質が回復するという仮説は支持しない。

SenseNovaの新規pixel→VAE交換にも本番noise補正を配線した。元入力Convの共分散はgainなしで保存し、各露出の
元pixel gridと交換先latent gridについて同じresolution/dynamic設定・上限から求めた
noise scaleの比を、GELU直前の入力embeddingのdesired noise応答だけへ掛ける。
512pxで得た比2を固定しない。共通`PatchNoiseAlignment.correct`は画像ごとの正の有限gainを
受け取れる。省略時のMiniT2I演算と保存係数は維持する。
gainの独立投影oracle、露出ごとの倍率、勾配、無効値拒否と既存MiniT2I配線を含むCPU回帰28件、
compile・CUDA未初期化の実importが通過した。
元token幅を`patch_noise_source_stride`としてmetadataに保持し、ロード時に投影の幅・patchと照合する。
Full学習とtxt2img/img2img/inpaintは各露出のscaled noiseを明示的に渡す。
CFGは補正済みembeddingを再利用し、style単独/複数参照はそれぞれの固定noiseを渡す。
本番には一時forward hook・sampler関数差替え・共有noise状態を持たせない。
新規pixel交換だけに適用し、既存の補正なしcheckpointやlatent→latent交換の演算は維持する。
実小型ViTの独立投影oracle・FP32/BF16・B2・gain/上限、実train_step、生成3経路、
CFG共有・参照noise・例外、U-net/refiner・保存復元を含むCPU回帰204件が通過した。
既存LoRA、packed batch、参照、Full契約とBF16 base、定期sampleを加えた最終回帰も
472件＋12 subtestが通過し、compile・CUDA未初期化の実importが通過した。

本番生成経路でも同じ公式全BF16重み・512px/50step/CFG4・3prompt×2seedの6枚を比較し、
狐/青い本、赤いリンゴ/黄色い洋梨、青い車を識別できた。試作と同程度の概形回復で、ぼけと細部欠落は残る。
U-net併用の画質未達をこの結果で解除しない。比較図は`patch_production_comparison_{63,64}.png`に保持した。
生成平均22.61秒、peak allocated34.13GiBで、初回準備・caption・decodeを含む。
校正は既存general40枚の係数を再利用し、DiTの追加学習はしていない。
別の合成2枚では公開request/config→実Full trainerの1更新→保存→再開→2更新も通過した。
Qwen 2.1の64ch/16x・標準2段U-netを併用し、optimizer567件を復元、新規0、固定patch buffer7個がbit一致した。
保存bundleの公開API読込と256px/2step生成はHTTP200だった。この2更新は画質受入には使わない。
専用checkpoint/optimizer66.68GiBは成功後に整理し、元公式重み・係数・JSON・診断画像を保持した。
run/dataset/gallery DB行は作成していない。frontendは説明追加と既存型・保存経路の静的確認のみ。
APIでMing Layerへ戻した後もRSS38.9GiBが残ったため、待機確認後にAPI再起動で解放した。
再起動後のAPI RSSは4.65GiBでMing Layer・学習停止・生成待機を確認した。
モデル切替時のnative RAM残留の根治とはしない。

Lensの新規paired_spatial交換も、targetの空間縮小率が強くchannel数がsource以上なら
`gaussian_row_orthogonal_v1`を選ぶ。学習の実露出noise、通常生成・img2img・inpaint、
CFG/NAGのbatch展開、single/multi style各参照の個別noiseを入力/velocity出力へ渡す。
定期sampleは同じ生成loopを使う。既存checkpointは保存policyを維持する。
Lensの学習時刻をσへ修正した。元の実装はσ×1000を渡していたが、native timestep embeddingが
内部で1000倍するため生成と1000倍異なっていた。空間bridgeもσを再び1000で割らず、そのまま使う。
Gaussian経路では未追跡のflow stochastic samplingを拒否し、legacyの選択肢は維持する。
Spectrum設定省略時のNone処理と、cancel/例外時のNAG/NegPip/cache解除も修正した。
inpaintのkeep領域はscheduler.step後の次σで再加noiseし、最終stepではclean参照に戻す。
以前は現在σで合成していたため、次forwardのbridgeが受け取るσとkeep領域の状態がずれていた。
実小型Lensのdense/2段U-net・FP32/BF16、学習・生成・CFG/NAG/style・cancel等57件が通過。
追加のsingle/sharded×FP32/BF16保存復元4条件も通過し、Gaussian固定bufferはbit一致した。
keep領域の各forwardσと最終clean復元を確認するoracle追加後、新規Lens回帰17件も通過した。
policyの縮小率/channel増減境界とstyle guidanceの追加forwardを7条件で追加確認した。
変更backendのcompile/importはCUDA未初期化で通過。実画像・GPU・既存runは使っていない。
frontendの説明対象へLensを追加し、既存API型・default/保存経路を静的確認した。owner build/typecheckは未実施。
[公式README](https://github.com/dxqb/Lens)が案内する`microsoft/Lens`は、現在の環境からHub APIが
404を返し、公式重みを取得できていない。公開/権限のどちらが原因かは断定しない。
公式全重みのswap学習・再開・画質受入は未検証として残す。

SD1.5/SDXLのGaussian補正は、共通pairのVP入力・prediction演算と学習・通常生成境界まで実装した。
入力は`alpha*A(x0)+alpha*b+sigma*Q(noise)`、epsilon出力は固定noise補空間残差、
VP v出力は`alpha`倍の残差、x0出力は通常のaffine写像。flow vは既存の符号規約を維持する。
学習は実露出noise・実schedulerのalpha/sigmaを渡し、標準/混合精度、epsilon/v/sampleで検証する。
SDの新規paired_spatial交換はtargetの空間縮小率が強く、channel数がsource以上なら
`gaussian_row_orthogonal_v1`を既定選択する。同縮小率・channel減少と既存checkpointは旧policyを維持する。
選択変更後の学習/演算回帰93件、縮小率8/16×channel増減×SD1.5/SDXLの実校正・
single/sharded保存復元8条件が通過。既存の強圧縮legacy宣言もBF16ロードで保持し、
Gaussian固定係数はbit一致する2条件が通過した。変更backendのcompile/importも通過。
frontendの既存説明文をSDにも表示し、API型・初期化選択・保存経路を静的確認した。
公開parameter/default値は変更していない。owner frontend build/typecheckは未実施。
生成側では初期noise、
ancestral更新、CFG/NAGのbatch展開、style別noise、guide/inpaint混合を追跡する。
単に最初のnoiseを全stepで使うだけでは、追加されたstochastic noiseとの整合性を満たさない。
この段階のCPU演算・学習回帰を、SDのGaussian生成・公式全重みGPU受入の代わりにはしない。
共有Gaussian、SD sampling、Qwen/Krea/Anima/Z-Image回帰176件と、修正後のSD保存復元1件が通過。
後者は固定補正bufferがBF16ロード後もbit一致することを確認した。変更したbackendの
`py_compile`と実importも通過し、CUDA contextは未作成。実画像は使用していない。

SD生成の追加noise追跡には`SDNoiseTrajectory`を追加した。schedulerを別に複製し、
clean=0のnoise-only履歴を同じstep乱数で更新する。generatorの状態は複製し、
本体の乱数を二重に消費しない。DDIM（eta=0.7）、DDPM、Euler ancestral、KDPM2 ancestral、
SDE DPM++を含む実schedulerで、既知cleanを持つ合成oracleとnoise分解を照合した。
追跡・拒否テスト31件、既存SD sampling回帰34件が通過。backend compile/importも通過。
`sampling_boundary`の一時sessionからtxt2img/img2img/通常inpaintへ接続した。
CFG/NAGのbatch展開、single/multi style参照の個別noise、guide/inpaintのnoise-only state混合を配線。
ancestral generatorが指定されない場合は初期noise生成後のgeneratorを複製し、
生成session専用に使う。global RNGを巻き戻さず、本体stepと追跡へ同じ乱数を渡す。
小型実U-Net/VAEによる生成・cancel回帰76件、追跡/参照noise/RNG/混合等37件が通過。
後者にはhook cleanupの回帰1件を含む。変更backendのcompile/importも通過し、CUDA未初期化。
outpaintのnoise-initはkeep/generate領域を同じ式で合成し、time-travel jumpには本体と同じ新noiseを
一回だけ消費して追跡stateも再加noiseする。Euler系はscheduler位置も巻き戻す。
B3参照は初期noiseと現在の露出noiseをmaskで混合し、最終境界pinは追跡noiseも同じkeep重みで消す。
通常の非Gaussian outpaintの算術/RNGは維持する。outpaintを含む初回回帰139件、追加の
明示/既定generator・DDIM/DDPM生成確認16件が通過。公式重みでのoutpaint GPU検証は残る。
PNDMのv-predictionは合成oracleで約0.014の分解誤差があり、この追跡方式では拒否する。
clip/thresholding・learned variance・churn・per-token timestepも現段階では拒否する。
Flowの`stochastic_sampling`は実装がgeneratorを無視するため拒否し、無条件に同じ乱数と見なさない。
これらの拒否は追跡クラス内だけの契約で、既存の非Gaussian生成の選択肢を変更しない。

新SD Gaussian生成経路は、公式SD1.5/SDXL全U-Net・CLIPとQwen公式VAEでGPU検証した。
既存general40枚のnative-teacher-grid校正係数を再利用し、現在のrating/pathをAPIで再確認した。
実画像の追加読込はない。このGPU検証時点では未選択だった新policyを試験モデルへ宣言し、保存係数から固定noise補正を
captureした。入力/出力の数値monkeypatchは使わず、実`custom_sampling_loop`を通した。
C4/8x→C64/16x、1024px・24steps・CFG6、Euler/Euler ancestral、3prompt×seed63/64の各12枚。
latent gridは64×64（4096 cells）。SDのnative U-Netを使い、追加DiT U-net化は適用していない。
SD1.5は狐・果物・青い車の概形と主要色を12枚で確認したが、洋梨の描き分け・個数・本の色は
全seedで一致せず、blur/格子texture/一部の色artifactがある。細部品質や完全復元の受入ではない。
SDXLはseed63で概形を保つ一方、seed64は全3prompt/両samplerで強い縞が残り、画質は未受入。
元の公式SDXL U-Net/VAEでも512px・Euler・24steps・CFG6で同じ64×64投影noiseと通常C4 noiseを
3prompt×2seedで比較した（12枚）。投影seed64は元VAE出力にも強い縞があり、通常noiseでも
一部構図が反復した。交換decodeだけの問題とはいえない。今回の元codec対照のsize条件は512pxで、
交換生成の1024px条件とは異なる。以前のDDIM/size条件1024px対照（下記）でも同じ現象を確認済み。
同一latent gridの元モデル対照を踏まえ、低解像度backboneでの概形安定性も含めて改善を続ける。
生成時間はSD1.5 1.062〜1.438秒、SDXL 1.766〜2.203秒（decode込み、componentsはGPU常駐）。
比較する同条件の元codec計測はないため速度向上率は主張しない。画像/script/ログはignored
`local/verification/sd15_gaussian_production_quality/`、`sdxl_gaussian_production_quality/`、
`sdxl_gaussian_native_control/`にのみ置いた。DB run/dataset/galleryは作成せず、試験process終了と
GPU解放を確認。APIのMing Layer選択・training inactive・generation idleも維持した。

新規交換の既定policyも、公式SD1.5/SDXL全重みで公開API Full学習step1→保存→step2再開を検証した。
合成図形2枚・256px・BF16・Adafactor stochastic roundingを使用し、実画像は使っていない。
C4/8x→C64/16x宣言と交換codecを復元し、有効optimizer状態はSD1.5が689個、SDXLが1683個、
全counterが1→2へ継続した。epsilonで使わないoutput bridge biasだけは状態を持たず、
固定noise補正bufferはoptimizer対象外。5個のbufferは保存・再開でbit一致し、行直交係数はFP32を保持した。
追加channelのnative入力/出力重みは両モデルで非ゼロへ更新され、SDXLではstep1→2の変化も確認した。
保存checkpointの公開API読込・生成も両モデルで成功し、元のMing Layer選択へ戻した。
step2 lossはSD1.5が0.06386、SDXLが0.03838。2stepの合成図形試験は機能検証であり、画質回復の受入ではない。
診断記録はignored `local/verification/sd15_gaussian_full_api_results/`、
`sdxl_gaussian_full_api_results/`に保持する。専用smokeのrun/datasetはDBから削除し、
絶対パスを照合した自作dataset・checkpoint・生成出力もdiskから整理した。

画質の受入は概形・主要配色が一定程度復元できることを目安とする。完全復元を要求しないが、
変換行列・空間畳み込み・noise補正を省略する理由にはしない。色の塊へ崩れるH3→LTXや、
seedによって強い縞が残るSDXLは未受入として改善を続ける。

Z-Imageの新規paired_spatial交換では、targetの空間縮小率が強く、channel数がsource以上なら
`gaussian_row_orthogonal_v1`を選ぶ。校正した3×3入力/出力kernelと、中心行列のSVD行直交射影を
固定FP32 bufferとして保存する。各露出の実noiseを入力へ補正し、出力velocityに元headが
表せないnoise残差を補う。学習・定期sample・txt2img/img2img/inpaint・CFG/NAG/style参照へ配線した。
bufferはoptimizer対象外。既存checkpointは宣言されたpolicyを維持し、再校正や自動変更をしない。
SD1.5/SDXLは上記の部分配線段階。他の未配線architectureも残り、全architectureの画質受入を意味しない。

Qwen 2.1も同じ新規交換条件で固定Gaussian補正を選ぶ。生成対象のtarget-token noiseを
入力/出力へ渡し、cleanな参照画像tokenは補正しない。通常/partition学習、guidance lossのnull条件、
global adapter、生成CFG、KV cache、style参照へ配線した。guide混合後はnoiseも同じ比率で混ぜる。
partitionは領域noiseを切り出し、global adapterへ全画像noiseを渡す。旧policyは維持する。
公式全DiT・TEと、現在のgeneral ratingを再確認した既存40枚由来の係数で、本番pipelineの
3prompt×2seed（63/64）を生成した。試験用の数値monkeypatchや実画像の追加読込はない。
C64/16x→LTX C128/32x、1024px・24steps・CFG1・U-netなし、target tokenは1024。
狐/青い本、赤いリンゴ/黄色い洋梨は概形・色を保ち、青い車も識別できるが輪郭の重像が強い。
6出力で強いblur/格子状textureは残る。完全復元・細部品質・U-net併用の画質受入ではない。
比較画像/scriptはignored `local/verification/qwen_gaussian_production_quality/`のみ。
新policyの公式Full学習・保存再開は専用合成2枚、2段/deep4 U-netで検証した。
step1保存→step2再開が両方exit0で完走し、301 optimizer状態がすべてcounter1→2、fresh 0。
固定補正の5 bufferがbit一致し、codec宣言・U-net構造も維持された。白色射影の行直交性と
FP32係数も保存後に確認した。lossは2.142110→9.872595で、少数stepの機能確認であり、
収束や追加学習による画質回復を証明しない。詳細training DBを保持して検証した。
保存sharded indexのAPI読込でC128・2段/deep4を復元し、256px・2steps・CFG1の生成HTTP200を確認。
専用run/datasetのDB・diskと一時生成PNGを整理し、選択モデルをMing Layerへ戻した。
optimizer・固定係数・ログ・詳細DB・生成画像はignored
`local/verification/qwen_gaussian_api_full_results/`のみ。
交換VAEのlive preview非対応警告は残る。固定FP32係数のBF16 artifact保存復元と、通常/partition・global adapter・
CFG/style/guide/cacheの境界はCPU回帰で確認した。公開parameter/defaultは変更していない。
関連回帰は171件pass、CUDA専用2件skip。compileとCUDA未初期化の実importも通過した。
frontendは既存VAE交換フォーム・型/API・保存復元の静的確認を行い、補正の適用範囲説明へ
Qwenを追加した。ownerのfrontend build/type-checkは未実施。

Animaも同じ新規交換条件で固定Gaussian補正を選ぶ。padding-mask channelは補正対象外で、
eps_minus_x0の出力残差符号を使う。学習・定期sample・CFG・txt2img/img2img/inpaint・
style参照の実noiseを明示的に渡し、従来checkpointのpolicyは変更しない。
公式Anima全DiT・公式TEと、現在のgeneral ratingを再確認した既存40枚由来の校正係数で、
本番補正による3prompt×2seed（63/64）を生成した。新たな実画像読込や試験用monkeypatchはない。
C16/8x→C64/16x、1024px・24steps・CFG4・U-netなし。6出力がfinite/decodeまで完走し、
狐/青い本、赤いリンゴ/黄色い洋梨、青い車/黒い車輪の主要対象・色・概形を認識できた。
ぼけ、輪郭の格子状の乱れ、小さな色異常は残る。元の等出力サイズとの完全復元や、
U-net併用・追加学習の画質受入ではない。tokenは1024、denoise観測2.906〜4.234秒で、
読込・校正・decodeを含むthroughputではない。画像・比較scriptはignored
`local/verification/anima_gaussian_production_quality/`のみ。CPU回帰34件とcompile・
CUDA未初期化の実importが通過し、BF16 loaderでの固定係数bit一致も確認した。
frontend説明と既存型/APIを静的確認し、新しい公開parameter/defaultはない。
新policyの公式Full学習・保存再開は専用合成2枚・2段/deep4 U-netで検証した。
step1保存→step2再開がexit0で完走し、689 optimizer状態がすべてcounter1→2、fresh 0。
固定補正の全bufferがbit一致し、codec宣言・U-net構造も維持された。
lossは1.954564→2.315892。少数stepの機能確認で、学習による画質回復の証拠ではない。
詳細training DBも保持して検証した。保存した単一safetensorsを生成APIへ読み込み、
C64・2段/deep4を復元し、256px・2steps・CFG1の生成HTTP200を確認。
交換VAEのlive preview非対応警告は残る。専用run/datasetのDB・diskを整理し、
選択モデルをMing Layerへ戻した。optimizer・診断・生成画像はignored
`local/verification/anima_gaussian_api_full_results/`のみ。

Kreaも同じ新規交換条件で固定Gaussian補正を選び、packed tokenを元のpixel順へ展開して補正する。
共通packed-image境界はouter/inner双方のchannel順を検証し、同じnoise gridを要求する。
学習と共通定期sample/生成loop、CFG、txt2img/img2img/inpaint、各style参照の実noiseを渡す。
公式13B DiTと既存公式TE conditioning、general40から得た校正係数を再利用した本番生成では、
1024px・24steps・CFG4・seed63の狐/青い本、赤いリンゴ/黄色い洋梨、青い車/黒い車輪の
3条件がfinite/decodeまで完走した。試験用monkeypatchは使わず、新しい実画像読込もない。
3条件で主要対象・色・概形を認識できたが、ぼけ・輪郭の格子状の乱れ・狐の本上部の色異常は残る。
U-netなし、1seedの限定的な概形回復確認で、U-net併用や追加学習の画質受入ではない。
tokenは1024、denoise観測28.328〜29.172秒。画像等はignored
`local/verification/krea_gaussian_production_quality/`のみ。CPU回帰97件とcompile・
CUDA未初期化の実importが通過。frontend説明の対象と既存型/APIを静的確認し、公開parameter追加はない。
共通packed変更に対するFlux2/Lens/Ideogramの既存CPU回帰も42件通過。
IdeogramのCUDA専用5件はこのCPU実行ではskipし、GPU受入の代わりにはしていない。
新policyの公式Full学習・保存再開は専用合成2枚・2段/deep4 U-netで検証した。
修正後の元公式重みからのstep1→2がexit0で完走し、434 optimizer状態がすべてcounter1→2、
fresh 0。固定補正の全bufferがbit一致し、codec宣言・U-net構造も維持された。
lossは0.491757→1.175464。少数stepの機能確認で、収束や画質回復の受入ではない。
詳細training DBも保持した。保存したsharded indexを生成APIへ読み込み、C64・2段/deep4を復元。
256px・2steps・CFG1の生成はHTTP200で完了した。交換VAEのlive preview非対応警告は残る。
この生成読込のTEは既存hub fallbackを使用した。画質比較側は元公式TE由来conditioningを使用した。
その後、Full保存へversion付き`krea2_companions`を追加した。loaderで解決したTE・tokenizerの
local pathまたはhub IDとscheduler configを保持し、生成・再開とも保存宣言を優先する。
local参照のconfig消失は重み読込前に拒否し、hubへ黙って切り替えない。参照は重みの同梱や
hash検証ではなく、元packageの保持が必要。hub由来ならネットワーク/cache依存は残る。
宣言のない旧checkpointは既存補完を維持する。単一/分割保存・再保存・schedulerの非標準設定・
欠損/不正宣言の拒否をCPUで検証した。参照追加後も公式全重みから専用合成2枚でFull学習
step1→保存→step2再開をGPUで再試験し、両方exit0、434 optimizer状態がcounter1→2、fresh 0で継続した。
Gaussian固定bufferはbit一致し、C64/16xと2段/deep4 U-net構造も保持した。
`krea2_companions`のlocal TE/tokenizer参照とscheduler configは再保存後も一致し、
scheduler全項目を元公式packageと照合した。再開ログでも保存したlocal tokenizer参照の使用を確認した。
新sharded checkpointの公開API読込・256px/2steps/CFG1生成もHTTP200で完了した。
この試験は機能受入であり、追加学習による画質回復の受入ではない。診断はignored
`local/verification/krea_companion_api_full_results/`に保持する。
専用run/datasetのDB・diskを整理し、選択モデルをMing Layerへ戻した。
参照追加前のoptimizer・診断・生成画像はignored `local/verification/krea_gaussian_api_full_results/`に保持する。
初回step1→2の機能試験は完走したが、dense loaderが固定FP32係数もBF16へ丸めていたため
buffer一致を満たさず不合格とした。dense/quantized双方の読込後に元stateから係数を厳密復元し、
BF16 loaderのbit一致をCPU回帰へ追加。初回診断をignored localへ残し、専用DB/diskを整理して
元公式重みから再試験して上記の一致を確認した。全architectureの受入済みとは扱わない。

公式全成分・合成2枚・C16/8x→C64/16x・2段/deep4の公開API Full試験は
step1保存→step2再開がexit0。525 optimizer状態がcounter1→2、fresh 0で、補正係数は
全bufferがbit一致し、宣言・元成分参照・U-net構造も再保存で維持された。
lossは1.060921→1.495516。少数stepの機能確認で、画質回復の証拠ではない。
詳細training DBも保持して検証した。保存したsharded indexの生成API読込・256px/2steps/CFG1は
HTTP200で完了。専用run/datasetをDB・diskから整理し、選択モデルをMing Layerへ戻した。
診断結果はignored `local/verification/zimage_gaussian_api_full_results/`のみ。

Z-Image学習wrapperの時刻も修正した。training argumentはnoise fraction σで、native modelが
受け取る時刻は1−σ。推論と同じ向きへ揃えた。CPU回帰44件、compileとCUDA未初期化の
実importが通過。frontendの説明・型/API送信・既存初期化selectorを静的確認した。
新しい公開parameter/defaultはなく、ownerのfrontend build/type-checkは未実施。
既存general40校正で、画質比較時の行直交化＋残差補正と本番補正をCPU比較し、
σ=0/0.1/0.5/1で入力/出力がbit一致した。本番経路の多prompt検証結果は後述。

公式非蒸留[Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image)全成分18ファイルを
`local/verification/zimage_base_weights/`へ取得した。revisionは
`04cc4abb7c5069926f75c9bfde9ef43d49423021`、総20,538,488,559 bytes。
DiT/TE/VAEの全6重みファイルは公式LFS SHA-256と照合済み。
CUDA未初期化で全成分をCPU読込し、DiT 6,154,908,736、TE 4,022,468,096、
VAE 83,819,683 parameters、30 main層・caption幅2560・scheduler shift=6を確認。
未実装だった公式Diffusersディレクトリ読込を既存SushiUI transformerへ接続した。
shardを厳密に読み、VAE channel/caption幅の不一致と未対応SigLIP条件を拒否する。
新しいpackage由来Full saveは`zimage_base_directory`を保存し、同じ成分を復元する。
参照した公式packageの保持が必要で、消失時は拒否する。旧checkpointのhub補完は維持する。
GPU初回Full試験でQ/KだけFP32へ昇格しVとdtypeが違う不具合を修正し、Q/KをVのdtypeへ揃えた。
初回/再開の成分代入を共通化し、元公式重みから再試験した。合成2枚、Qwen VAE
C16/8x→C64/16x・paired_spatial・既定2段/deep4でstep1保存→step2再開がexit0で完走。
525 optimizer状態がすべてcounter1→2へ進み、freshは0。校正済みbridge、VAE宣言、
2段/deep4構造、元成分ディレクトリが再保存でも維持された。lossは2.995311→6.226767、
step2 GradNormは209.415627。少数stepの機能確認で、収束・画質の受入ではない。
step2のsharded indexを生成APIに読み込み、type=zimage・latent_channels=64・2段構造を確認。
256px・2steps・CFG1・seed63の生成はHTTP200で完了した。交換VAEのpreview非対応警告は残る。
旧step2による保持数整理との衝突を避ける試験出力のリセットで詳細DBも削除したため、
この再試験の詳細メトリクスDB記録は未検証。checkpoint/optimizer・run status・logで確認した。
CPU回帰19件、compile・CUDA未初期化の実importが通過。frontendのsource type/path送信を静的確認し、
APIパラメータ追加はない。使用済み専用run/datasetはDB・diskから整理し、選択モデルはMing Layerへ戻した。
診断・optimizer・生成PNGはignored `local/verification/zimage_api_full_results/`のみ。画質比較は後述。

Z-Imageの未学習画質比較は、本番caption/denoise/decode経路・公式全成分で実行した。
現在のgeneral ratingを再確認した40枚を本番Full trainerの校正hookへ渡し、
source encode40回は256px、target encode40回は512pxであることを入力shapeで確認。
生成は28steps・CFG4・scheduler固定shift6、狐/青い本・赤いリンゴ/黄色い洋梨・青い車の3prompt。
seed63で元codec1024px、通常paired、SVD行直交Gaussian＋velocity残差補正、
さらに3×3出力kernelの64反復逆写像（ridge=1e-5）を使う候補、
射影Gaussianと内部latent64×64を揃えた元codec512pxを比較した。
交換候補はいずれも1024pxで、元の画像token4096に対して1024を使う。
通常pairedは3promptとも紫のノイズ状に崩れた。行直交化＋残差補正と反復逆写像候補では、
3promptすべてで対象・色・概形を認識できた。ぼけ、輪郭の格子状の乱れ、局所的な色異常は残る。
同じ内部グリッドの元codecは補正後と近い頭身・構図で、車の画面外への切れも一致した。
等出力サイズの元codecとの構図差は、codec変換だけに帰属できない。
反復逆写像の明確な画質優位は確認できず、狐の目に緑の色異常も残った。
同じ狐に既定2段/deep4 U-netを併用するとavg/RMS双方で顔・耳・手・本の輪郭が強く乱れた。
17生成がfinite/decodeまで完走。denoise観測は元codec約43.5〜45.9秒、
交換U-netなし約9.5〜10.1秒、U-net併用約5.0秒。読込・校正・decode込みの速度ではない。
同じ校正kernelを使ったseed64も17生成がexit0で完走し、合計34出力を検証した。
両seedのkernel全tensorがbit一致、各画像shape・token数・固定shift6をCPUで確認。
seed64でも通常pairedは3promptとも紫のノイズ状に崩れた。両補正候補は3promptすべてで
主要対象・色・概形を認識でき、同じ内部グリッドの元codecと近い構図になった。
seed64の反復逆写像は狐の姿勢・本の開き方を変え、局所的な輪郭は改善したが、
3prompt/2seedを通じた明確な鮮明さの優位までは確認できない。
既定2段/deep4 U-netはseed64でも顔・耳・本・手に強い重複輪郭が残り、併用画質は未受入。
U-netなしの3prompt/2seedに限る概形回復を確認した。この比較は本番配線前の候補試験で、
後続のZ-Image本番補正は上記のとおり数値一致を確認した。追加学習の画質回復は未検証。
専用DB run/datasetは作成せず、画像・kernel・conditioning・比較scriptは
ignored `local/verification/zimage_official_quality/`等にのみ保持する。

後続の本番Gaussian配線でも、公式全成分と既存general40校正・conditioningを再利用し、
同じ3prompt/2seedの交換単独6生成＋狐の既定2段/deep4併用2生成を検証した。
候補用flow_state/flow_velocityのmonkey patchは使わず、現在の本番denoise/decodeを通した。
1024px・28steps・CFG4・固定shift6で全8生成がfinite/decodeまで完走し、target tokenは1024。
交換単独のdenoiseは9.20〜9.66秒、併用は4.70/4.84秒（読込・校正・decodeを除く）。
交換単独は6枚すべてで主要対象・色・概形を認識でき、blur、局所色異常、車の見切れは残る。
旧候補とのRGB画素MAEは1.70〜34.70/255で、seed64の狐は姿勢が変わるため生成bit一致ではない。
併用は両seedで顔・耳・手・本の重複輪郭が強く、画質未受入。追加学習による回復も未検証。
比較図・全結果はignored `local/verification/zimage_production_quality/`に保持する。
専用DB run/datasetは作らず、mainのMing Layer選択は維持した。

公式Krea全DiT・公式Qwen3-VL TEで、Qwen 2.1 VAEへの交換生成を比較した。
現在のgeneral ratingを再確認した40枚で本番Full trainerの校正hookを実行し、
teacherのencode入力40回がB×3×1×256×256であること、target crop512、ready bridgeを確認。
C16/8x→C64/16x、生成は1024px・24steps・CFG4・seed63で狐/青い本、赤いリンゴ/黄色い洋梨、
青い車/黒い車輪の3promptを使った。元codecの3条件と交換codecの11条件がdecodeまで完走。
通常paired変換は単色へ崩れた。中心行列をSVD行直交化したGaussianとvelocity residualを
合わせる候補、および出力3×3 kernelの64反復逆写像（ridge=1e-5）を併用する候補では、
3promptで主要な対象・色・配置を認識できた。ぼけ・格子状の細部・局所的な色異常は残る。
反復逆写像は狐の色異常を一部減らしたが、3条件を通じた鮮明さの明確な優位は確認していない。
同じ狐で既定2段U-netを併用するとavg/RMS双方で顔・手・本の形が大きく崩れ、併用画質は未受入。
U-netなしの3prompt/1seedの候補比較に限る結果であり、本番noise policyは切り替えない。
学習更新・checkpoint保存復元は既存の公開API step1→2→3の機能受入であり、今回の比較は追加学習しない。
画像tokenは4096→1024。今回のdenoise観測は元codec約93.4〜97.5秒、交換・U-netなし約28.9〜30.4秒、
狐のU-net併用約18.9秒。読込・校正・decodeを含む時間や汎用throughputの受入ではない。
画像・校正kernel・条件embeddings・比較scriptはignored localのみ。専用DB run/datasetは作成していない。

次のSDXL実重み検証のため、[Stability AI公式ベース](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)の
`sd_xl_base_1.0.safetensors`を検証用D: `local/verification/sdxl_base_weights/`へ取得した。
revisionは`462165984030d82259a11f4367a4eed129e94a7b`、サイズ6,938,078,334 bytes、
SHA-256は`31e35c80fc4829d14f90153f4c74cd59c90b779f6afe05a74cd6120b893f7e5b`でLFS hashと一致。
共通model判定がsdxl、2515 tensor、label embeddingが1280×2816であることを
CUDA未初期化で確認した。

この公式SDXLベースで、合成図形2枚のみを使った公開API Full学習step1→保存→step2再開→
生成を検証した。C4/8x→Qwen 2.1 VAE C64/16x、paired_spatial校正2枚・256px、
BF16・Adafactor・batch1。入力/出力bridgeのcalibrated=trueと交換VAEの同梱を保存headerで確認。
optimizerの1,683状態がすべてstep1からstep2へ進み、復元logも1,683 restoredを示した。
fresh 1件はepsilon学習で使わない出力bridge biasで、step1/2双方の非更新名が一致する。
lossは1.26342→0.20328、GradNormは2.244891→0.710323。少数stepの機能確認に限る。
step2の単一safetensorsを生成APIへ読み込み、model type=sdxl・latent_channels=64、
256px・2steps・seed63の生成HTTP200を確認した。生成画質や追加学習の収束は未受入。
SDXLは元からU-netであり、DiTの2段U-net化を追加した検証ではない。
専用run/datasetのDBとdiskは整理済み。小さな診断記録・optimizer・生成PNGはignored localの
`local/verification/sdxl_api_swap_results/`へ保持し、選択モデルは元のMing Layerへ戻した。

SDXLの未学習画質も、general ratingをAPIで再確認した40枚による本番校正hookで比較した。
teacher入力40回は256px、交換VAE入力40回は512pxで、両方の実encode shapeを記録した。
公式全重み・両CLIP encoder、DDIM epsilon・24steps・CFG6・1024pxで、狐/青い本、
リンゴ/洋梨、青い車の3promptをseed63/64の2通り、元codec/paired/white/CGで計24枚生成。
通常pairedは両seedで紫の単色に崩れた。SVD行直交化Gaussianとepsilon residualを合わせる候補、
および3×3出力kernelの64反復逆写像（ridge=1e-5）を加える候補は、seed63で主要対象と色が残る。
元画像との個数・配置は一致せず、ぼけと格子模様がある。seed64では両候補に強い縦縞が残り、
狐・本・果物・車の輪郭も不安定で、2seedを通じた画質回復は未受入。本番noise policyは変更しない。
seed64の追加確認では、samplerが実際に作る初期latentと補正用Gaussianのshape/dtype/値を
9生成すべてで完全一致と確認した。固定noiseの取り違えでは説明できないが、縦縞の原因は未確定。
標準Diffusers SDXL decodeはmean/stdを4ch固定でreshapeするため、そのままの呼出しは失敗した。
比較では最終latentを取り出し、正規化を所有する交換VAE facadeでdecodeした。本番APIのcustom
samplingは別経路で、上記の保存checkpoint生成は正常終了している。追加学習は行っていない。
画像・校正kernel・比較scriptはignored `local/verification/sdxl_official_quality/`のみ。
専用DB run/datasetは作らず、元のAPI選択モデルを変えていない。

SDXL seed64の縦縞は追加対照で切り分けた。white/CGの最終latentを3×3出力kernelの
部分空間へ128反復で射影し、残余を50%/100%除いてdecodeしても縦縞は残った（18枚）。
逆写像したnative C4 latentを公式SDXL VAEで512px decodeしても縦縞がある（6枚）。
さらに同じSVD行直交化C4初期Gaussianを、bridgeのない元SDXLへ直接渡した512px生成でも
3promptすべてに縦縞が出た。original/target size条件512pxの対照と、交換生成に揃えた
1024px条件の対照の双方で確認した（計6枚）。交換VAE decodeや最終残余だけの問題ではなく、
同じ初期noise・native 64×64格子での元モデル生成も寄与する。ただし原因の内訳は未確定であり、
この対照は交換方式の画質受入を意味しない。追加学習・本番noise policyの切替は行っていない。
今後の比較では、従来の元codec・同じ出力pixel寸法の対照に加え、元モデルの内部token格子と
条件付け寸法を交換生成に合わせ、投影した同じGaussianを渡す対照も用意する。
今回の画像・最終latent・scriptはignored `sdxl_official_quality/native_teacher_grid/projection_seed_64/`へ保持。

現在のKrea全3shardも、公式`krea/Krea-2-Raw`の配布metadataと全SHA-256を再照合した。
revision `6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603`の各transformer shardと完全一致。
provenanceと検証logはignored localへ保持し、元M:の重みは変更していない。

動画校正の時間補間にもsource/targetの`VideoCodecContract`を渡すよう、H3/LTXを配線した。
単なるlatent番号の補間ではなく、各codecのpixel-frame範囲の中心でteacherを線形補間する。
両clockのpixel clip長の不一致、片側だけのclock、宣言とclockのchannel/stride不一致を拒否する。
端点外は外挿せずclampし、first-frameは維持する。runtimeの動画格子・位置・schedulerは変更しない。
source/target clockが同じ場合は時間補間せず、保存済みready bridgeは再校正しない。
H3/LTX/独立frameの両方向clockと保存復元のCPU回帰42件、compileとCUDA未初期化の
実importが通過した。H3の復元forward比較はtrain/evalを揃え、既存の許容誤差を維持した。

公式H3が生成した狐動画と合成の動く図形1clipで校正し、別の位相の合成clipで評価した。
実codecの入力はH3 128px/LTX 256px、73frame、latentはC24×22×8×8対C128×10×8×8。
3×3校正のheld-out latent MSEは一様補間0.11397、clock補間0.11050、
未clipの正規化decoder出力に対するPSNRは23.98対24.63dBとなった。
図形の残像とぼけは残り、独立した実動画の汎用画質受入ではない。
同じCPU thread数8では本番校正の全8 state tensorがGPU試作の保存値とbit一致した。
異なるthread数4ではFP64集計/solve順序によるFP32 kernelの微小差（最大約2.3e-10）を観測した。
この検証は生成動画・合成画像だけを使い、新しい実dataset画像は使用していない。
校正kernel・clip latent・生成結果はignored localにのみ保持する。

上のmoving clock kernelで、公式H3 DiT・同じ狐prompt/seed63・73frame/256px・U-netなしの
生成も比較した。直交Gaussian/clean再写像、および出力3×3 kernelの64反復正則化逆写像
（ridge=1e-5）によるinput整合の両候補が31更新とdecodeを完走したが、どちらも狐の概形を
認識できず画質は未受入。既存2更新済みaligned bundleのbridgeを差し替えた試作であり、
Full再学習後の画質や純粋な未更新baseの比較ではない。生成時noise/逆写像policyは切り替えない。
校正処理のclock配線のみ本番へ反映し、H3→LTXの生成回復は引き続き未完として扱う。

H3/LTXの新規paired_spatial校正にも、共有`calibration_source_side`を配線した。
交換先の空間縮小率が大きい場合はteacher画像・clipを先に縮めてencodeし、
target画像サイズとruntime token gridは維持する。時間軸の既存clock/補間は変更しない。
保存済みready bridgeの再開は再校正しない。H3の16x→32xとLTXの32x→64xを
小型実codecで検証し、H3/LTXの校正・保存復元・キャンセル・時間軸のCPU回帰37件、
変更Pythonのcompile、CUDA未初期化の実importが通過した。

公式H3/LTX codecでもgeneral ratingを再確認した40枚で3×3校正した。
H3 teacherを256px、LTX targetを512pxでencodeすると両者の空間格子は16×16となる。
73frameの静止clipの時間格子は22対10で、因果first-frameを保つ既存補間を使った。
同じ未使用general画像2枚のPSNR（LTX codec単体再構成に対する値）は
従来の16.74/19.15dBから17.14/19.40dBとなった。評価数が少なく改善も小幅であり、
動画DiTの画質回復や動くclipの受入を示す値ではない。
この直接codec比較はridge=1e-3、production校正は既存の1e-2を維持する。
校正画像・kernel・評価出力はignored localにのみ保持する。

公式H3 dense DiTと公式BF16 caption条件でも、上のteacher格子校正と中心行列の
直交Gaussian補正・clean予測の再写像を組み合わせて比較した。49層block swap、
U-netなし、73frame・256px・seed63・32指定steps（31 denoise更新）でdecodeまで完走したが、
出力は色の塊と格子状の崩れがあり、狐の概形を認識できず画質は未受入。
この試験は既存の2更新済みaligned bundleを使い、bridgeのみ再校正したため、厳密な
未更新DiT同士の比較ではない。静止画像clipによる校正で、動くclipの分布は未検証。
noise候補は本番に切り替えない。次の検証では静止校正と時間軸の整合を分けて調べる。

LTX側の公式全重み検証に向け、Lightricks/LTX-2.3の未量子化dev原本
`ltx-2.3-22b-dev.safetensors`（46,149,344,974 bytes）の取得を完了した。
revisionは`3c6a4e66e5d0a684231950b9c74dd4ded7b6fadc`に固定し、公式LFS SHA
`7ab7225325bc403448ea84b6db2269811a880e5118cd2ee2b6282a93d585016f`との一致を確認した。
成分config/TE/codec等は`diffusers/LTX-2.3-Diffusers`のrevision
`8eee8edcf067e838b843f926ec4d4cc9b2be1aaf`、42ファイル/56,989,593,945 bytesを取得し、全ファイルのサイズとSHAを照合した。
重複connectorの単一ファイルと変換済みDiT shardは取得せず、DiTはdev原本から変換する。
取得先はignored `local/verification/ltx_official_original/`と`ltx_official_converted/`。
成分取得時の記録には`transformer_pending=true`が残るが、以下の原本変換記録が後続の完了証拠となる。
現venvで公式configの全DiT（18,988,838,144 parameters/4,186 tensor）とconnector
（3,172,227,584 parameters/262 tensor）をmeta構築でき、CUDA未初期化を確認した。
これは実重みのロード・学習・生成を証明しない。公式converterはcommit
`82e309a2b1b1748e0148efd65743a27092c59dcd`の検証用コピーを保持するが、
未導入の2.5用クラスもimportするため、そのまま実行せず2.3用依存を分離して確認する。
固定source SHAを検査してから、2.3 DiT変換に必要な9定義だけを分離する検証driverを作成した。
公式成分configとの全設定一致、audio/video時刻埋め込みのキー変換、CUDA未初期化が通過した。
原本変換では公式SHAの再確認、浮動dtypeのみの受入、4,186キーのstrict assign load、
BF16/5GB shard保存を行い、8 shardへの変換を完了した。driverはignored
`local/verification/ltx_dev_convert.py`に保持する。独立した検証で全4,186 tensor・
18,988,838,144要素が原本のBF16 castとbit一致し、全262 connector tensor・
3,172,227,584要素もdev原本と一致した。原本のFP32 bit保持を意味しない。
証拠は`dev_tensor_verification.json`と`connector_dev_verification.json`。
公式全重みの実Full保存再開・生成のGPU検証は未完。
LTX→H3のFull試験では、既存`official/vae`ディレクトリの欠損shardを公開preflightが拒否した。
完全な既存FP16 H3 VAEを専用ローダーで設定付きパッケージへ変換し、共通resolverで
24ch・空間/16・時間stride 4を確認して再試験する。これは空間tokenが増える方向の機能検証である。
再試験では公式全DiTの実読込、H3 codec交換、U-net適用、46層CPU master/2 GPU slotの
構築と合成73frame動画2本のcaption・latent buffer充填まで通過した。構築時の空きRAMは
18.45GiBだったが、最初のstepで3GiB未満が3秒続き、検証用監視がプロセスを終了した。
逆伝搬・optimizer更新・保存再開は未検証。試験終了後、通常のMingモデルをAPI再起動で復元した。
LTXの凍結Gemmaとconnectorは現状CPU移動後もtrainer/pipelineに保持されるため、
次の試験では凍結成分の保持とmutable block swapのstep時割当を計測する。原因をTEだけとは断定しない。
成分移動前後・各block前後の追加計測では、forward前の空きRAM15.79GiB/RSS45.52GiBから、
20層通過時に空き1.39GiB/RSS59.99GiBへ変化した。一方private memoryは95.20→95.55GiBで、
増加の大半は新しいprivate割当ではなくworking setの増加だった。停止時のmain threadは
`LayerOffloadConductor._prefetch_neighbor`→`MutableLruTransferEngine._submit_load`の
CPU masterからGPU slotへの`copy_`内にいた。RAM計測とスタックはignored
`ltx_official_full/memory_trace.jsonl`・`memory_abort_stack.txt`に保持する。
encode後に凍結TE/connectorをmetaへ解放する検証用候補も試したが、空きRAMの回復は約1.66GiBで、
24層通過後に同じ監視終了となった。従って解放候補は本番採用しない。CPU masterのページ保持・
転送時working set・凍結成分の残存所有者の切り分けが残る。Full更新や保存の成功とは扱わない。
所有者調査で、encode後のTEはCPU BF16で24,374,650,080 bytes、connectorはGPU BF16で
6,344,455,168 bytesと確認した。meta解放後に古いParameterへの参照は残らなかった。
未使用pinned host cacheの解放候補でもRAM不足は改善せず、本番のencode境界には追加しない。
公式成分原本の11 TE shardを別CPUプロセスでBF16へ変換し、全1,065 tensor・
12,187,325,040要素を原本BF16 castと照合した。検証用パッケージは
ignored `ltx_official_bf16_text_encoder/`。原本や量子化形式は変更していない。
通常のTransformersロードでは同dtypeでもTEがprivate allocationになったため、検証用
meta/strict assign loaderで現venvのGemmaキー移行と共有embeddingを復元した。
全24,374,650,080 bytesがWindowsのfile-mapped領域にあることをCPUで確認した。
GPU転送完了後、凍結TE/connectorの30,719,105,248 bytesだけを`VirtualUnlock`で
working setから退避する候補ではforward前の空きRAMが36.93GiBまで回復し、全48層を通過した。
この操作はデータの破棄ではない（[Microsoft仕様](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualunlock)）。
凍結成分のCPU backing復元・working set退避は検証用候補で、本番のstagingへの配線は未完。
その試験で、U-net経路のblock入力をkwargsのみで渡すためfull backward hookが
checkpoint再計算より先に発火する不具合を検出した。入力2streamを位置引数へ変更し、
実小型AVモデルで全blockの再計算→backward完了の順序を確認した（CPU 44 test・26 subtest、
py_compile・CUDA未初期化の実import通過）。失敗時は5 parameterだけ更新された非再開可能な状態で、
通常checkpointは作成されなかった。未完成salvage shardは検証ログを残して整理した。
修正後、公式全DiT重み・H3 VAE・default 2段階U-netでFull step 1の更新と保存、
同checkpointからstep 2の再encode・更新・保存・cleanupを確認した。合成動画2本のみを使用し、
step 1は160.953秒、再開processは172.375秒（いずれもload/saveを含みiter速度ではない）。
named optimizerは2,885件を復元した。残り1,305件にはstep 2保存時にもmomentsがなく、
音声657件、modality間attention576件、そのgate/modulation72件である。video-onlyの
`isolate_modalities=True`経路ではこれらは更新対象の勾配を受けない。
再開時に再校正せず、保存されたbridge宣言・calibratedフラグを維持し、3 projection tensorは
追加stepで変化した。旧step 1の大きなモデルshardは小さな係数・state証跡を残して整理し、step 2を保持する。
この交換方向は/32→/16でtoken数が増えるため高速化検証ではない。生成品質は未受け入れ。
同dtypeのGemma safetensorsをmeta/strict assignで読む経路をLTX本番loaderへ追加した。
小型実Gemmaで重み・logits完全一致、共有embedding・公式旧キー移行・欠損/不正index拒否を
CPU 6 testで確認した。新loaderで公式BF16 TE全24,374,650,080 bytesがfile-mapped領域にあり、
CUDA未初期化であることも確認した。dtype変換が必要な原本は従来loaderを使うため、
原本からのBF16 backing準備とGPU往復の本番統合は引き続き必要である。
凍結成分のGPU往復は共通`memory_management/frozen_backing.py`へ移し、LTX trainingの
TE/connectorで使用する。CPU Parameter storageを保持してGPUからの巨大な再コピーを避け、
runtime rotary bufferは現在値をCPUへ戻す。構造・dtype変更、Parameter交換、requires_gradや
gradがある場合は退避を拒否し、学習済み値を古いbackingで上書きしない。
Windowsでは転送完了後にcontiguous file-mapped CPU範囲だけをworking setから退避する。
校正、共通encoder refill、sampleのfinally、cleanupから同じ退避経路を使い、他architectureへは
自動適用しない。CPU 16 testで欠損・変更拒否、mapped/private範囲の内容保持、
sample失敗時の退避、既存LTX校正/再開を確認した（構文検証・実importも通過）。
追加のcleanupテストでbacking所有者の解放も確認した。
公式BF16 TEを検証用component overrideで指定し、stagingの検証用置換を外したFull再開では、
caption encode後の空きRAMが17.87→46.55GiBへ回復した。Full step 2から3への更新・保存・
cleanupまで正常終了した（process 191.156秒、load/saveを含む）。原本FP32 TEからのbacking準備と
本番API生成の検証はまだ必要である。
公式FP32 Gemma componentからBF16 backingを準備する経路もLTX本番loaderへ追加した。
`settings.cache_dir/ltx2_text_encoder/<content-sha>/`へ最大64MiBのsource/cast chunkで書き、
全tensorを原本BF16 castと照合してからatomicに公開する。原本は編集せず、file lockで
複数processの同時変換を直列化する。config/indexと全source/outputファイルのSHAを記録し、
再利用時にも全SHAを確認するため、内容変更や途中失敗を通常モデルとして読まない。
公式11 TE shard・1,065 tensor・12,187,325,040要素、24,374,650,080 tensor bytesで
一致を確認し、新mapped loaderで復元した。source SHAはdownload済み公式manifestとも一致した。
初回CPU processは142.719秒、再利用の全SHA確認は60.891秒で、再変換・output書換えはない。
これは約24.4GBのモデル補助ファイルであり、dataset cacheではない。強い内容照合のため、
再利用でもload待ち時間は残る。GPU未使用で、生成品質やiter速度の成功とは扱わない。
CPU 18 test通過・file symlink作成権限による1 skip（小型実Gemmaの重み/logits一致、
整数/空tensor・shard index、原本保持、再利用・破損/容量不足/途中失敗拒否、並行処理を含む）、
構文検証・CUDA未初期化の実importを確認した。以後のGPU/API検証はcomponent overrideを使わず
この本番経路で行う。cacheは削除後に同じ原本から再作成できる。
TEの検証用overrideを外した本番loaderで、公式原本からFull step 3→4の更新・保存・
cleanupまで確認した（process 261.313秒、load/save・SHA確認を含む）。アライン宣言・
calibratedフラグを維持し、4 projection tensorが追加stepで変化した。最新step 4を保持する。
追加の標準Transformers比較で、mapped loaderの全module `.to(dtype)`が非永続RoPE
bufferまでBF16に丸める差を検出した。Parameterとその他のfloating bufferのみdtypeを合わせ、
Gemma3RotaryEmbeddingのbufferはnative FP32を保持する。小型実Gemmaの標準
`from_pretrained(dtype=bf16)`と全bufferのdtype/値、29 token logitsが完全一致した。
公式TEでもRoPE 4 bufferの値・FP32精度、embedding scaleのBF16、全ParameterのBF16を
CPUで確認した。cacheに保存する重みは変更不要。step 4のGPU試験はこの修正前なので、
修正後のGPU/API確認と生成品質は未完として扱う。
生成側も、通常のAccelerate CpuOffloadの`init_hook`によるGPU→CPUコピーを、凍結
TE/connectorのbacking復元へ置き換える。pipeline instanceのenableメソッドを包むため、
Diffusersが生成終了時にoffload hookを作り直しても同じ処理を再装着する。transformerや
codecのnative hook、実行device、前成分のoffload順序は維持する。offload設置失敗時の
whole-pipeline CUDA配置fallbackは削除した。
txt2vid・img2vid・vidoutpaintのfinallyでも同じbackingを退避し、例外/中断時のTE残留を避ける。
実AccelerateのCPU hookで再装着・Parameter storage再利用・forwardを確認し、生成例外の
共通cleanupもCPUで確認した。RoPE/cache/offloadのCPU検証は30通過・1 symlink権限skip、
追加cleanup検証2通過、構文検証・CUDA未初期化の実import通過。実GPU/APIの生成・
キャンセル・再生成は未検証なので、このCPU結果で生成品質の受け入れとはしない。

RoPE修正後の本番loaderで、公式Full checkpointのstep 4→5をGPU再開し、
更新・保存・cleanupまで確認した（process 253.016秒、load/save・SHA確認を含む）。
保存stateはglobal_step=5、epoch=2、batch_idx=1。入力/出力bridgeのweight・biasの
4 tensorが変化し、アライン宣言・calibratedフラグと2段階U-net構造は保持された。
これは合成動画による学習機能検証であり、交換後の生成画質の合格ではない。
最新step 5を保持し、生成APIの読込・連続生成・cleanupを別途検証する。
step 5をAPIで読み込み、24ch・16x/4x圧縮・H3 chunk時計・2段階U-netを復元した。
合成prompt、128px・73frame・24fps・2step・CFG1・46block swapで2回生成し、
動画を保存した。所要118.538/130.293秒。自身のgallery行と出力は証拠コピー後に削除し、
API再起動で元のMingモデルを復元した。低stepの出力は概形を認識できず、画質未合格。
キャンセル要求は最初の生成完了と重なったため、キャンセル成功の証拠とは扱わない。
2回目のallocator peakはallocated 59.859GiB/reserved 61.029GiBとなり、物理VRAM容量を
超える割当とホストRAM圧迫を確認した。native `maybe_free_model_hooks`がoffloadを再装着し、
除外transformerをwhole-GPUへ戻すため、次回TE配置と重なる経路が残っていた。
再装着後にH2D-only offloaderの部分配置を再適用し、既存CPU masterへweight/sidecarを
戻してからdevice配置する修正を追加した。CPU回帰23件、構文検証・CUDA無し実import通過。
修正後の連続生成GPU確認は未完。初回のwhole-GPU staging自体はまだ省略していない。
同じ公式step 5・同じ要求で修正後の連続生成を実施し、2回ともHTTP200で完走した。
2回目のallocated peakは59.859→36.867GiB、reservedは61.029→38.053GiBに低下した。
所要は130.293→87.063秒（初回は134.796秒）。これは1組の測定で一般的な速度保証ではない。
修正前後の4動画はCPUでdecodeした全73frame・128×128・RGB各pixelが完全一致した。
15秒間隔のhost観測では最小空き5.285GiB、2回目後半は約24GiB、API再起動中は66.246GiB。
初回のより短いpeakや全native host retentionの解消を、このsamplingだけで保証しない。
検証galleryを削除し、API再起動後の元Mingモデル復元を確認した。生成画質未合格は維持する。

SD1.5→Qwen 2.1 VAEの未学習生成を、一般ratingを再確認した40枚で校正して比較した。
Full trainerの実encode入力はteacherが256px、targetが512pxで各40枚となり、
交換後のnative gridで3×3 paired_spatialをfitした。生成は1024px、DDIM epsilon、
CFG6、24steps、seed63で狐・果物・青い車の3promptを比較した。
通常のpaired変換は単色へ崩れたが、inputの中心行列を直交化した固定Gaussianと
output側のGaussian residualを合わせる候補では狐・果物・車の概形を認識できた。
64反復の正則化逆写像も試したが、明確な改善はなく、車の色・形が変わった。
通常codec側の生成とも対象の数・配置が異なり、果物promptの洋梨は維持できていない。
従って3prompt・1seedの候補比較であり、汎用的な画質受入や本番noise policyの切替ではない。
校正画像・kernel・生成比較・実験scriptはignored localにのみ保持し、commitしない。

この比較で標準Diffusers SD pipelineがdecodeへ渡す`generator`をQwen codecが拒否する
共有wrapperの不具合を修正した。offload decoratorが隠すnative signatureも確認し、
非対応codecでは引数を除き、明示対応またはnative **kwargsでは同じgeneratorを維持する。
image/frame facadeのdecorated/非decorated codecで引数とRNG stateを回帰検証し、
実Qwen codecの9回の交換生成/decodeも完走した。API/default/checkpoint形式は変更しない。

SD1.5公開ベース重み（以下の配布hashを照合したミラー）で、合成図形2枚のみを使い、
Qwen 2.1 VAEへのpaired_spatial校正・Full更新・保存・中epoch再開・生成をAPI検証した。
最初の実重み試験で、共有loaderがSDXLを先に試すため、DiffusersがSD1.5を
第2conditioner/tokenizerのないSDXLとして読み込み、caption encodingと保存が失敗した。
単一ファイルの構造を共通ModelLoaderで判定してから該当pipelineだけを呼ぶよう修正した。
正しいSDXLの読込失敗もSD1.5へfallbackして隠さず、そのまま報告する。
CPU回帰43件（誤pipelineの成功、破損XLの拒否、SDのspatial境界・保存復元）、
compileとCUDA未初期化の実importを確認した。

修正後はSD15FullParameterAdapterを選び、C4/8x→C64/16x、校正済みbridgeとcodec同梱の
step 1保存からstep 2へ再開した。689個の有効optimizer stateを復元し、保存後の全counterが2、
global_step=2、宣言の一致、returncode 0を確認。freshと表示された1個はepsilon予測が使わない
output bridgeのclean biasで、step 1/2とも同じparameterだけがstateを持たない。
GradNormは3.237422→1.826769、lossは1.349133→0.212161。保存された1128 tensorには
凍結TE・codecも含み、1,320,741,376という保存要素数は学習parameter数ではない。
保存済みstep 2を生成APIで読み、64channelと交換codecの情報、256px・2stepsの生成/decodeと
HTTP 200を確認した。2枚の合成校正・2更新の機能試験であり、画質回復の受入ではない。
生成APIは交換codecの互換性注意とlive preview非対応の注意を返す。
frontendのModelInfoは数値channelを受け入れる既存契約を静的確認済みで、ownerのbuild/type-checkは未実行。
使用済み専用run/datasetと検証出力をDB・diskから整理し、検証前のMing Layerモデル選択へ戻した。
診断ログ・optimizer/state・合成生成画像はignored localだけに保持する。

公式dense H3のAPI Full再開検証を追加した。元H3が生成した狐動画73frameと合成無音trackだけを
使い、LTX交換codec・2段U-net・49層block swap・2slot・fused Adafactorで1step保存後に再開した。
638 optimizer stateを復元（fresh 0）、step 2まで更新・codec同梱4shard保存を完走し、
returncode 0、全638 optimizer counterが2、global_step=2、VAE宣言とU-net specの完全一致を確認。
更新のGradNormは14.124457→15.492837、lossは2.490452→2.227435。
保存済みの校正を復元する機能検証であり、画質回復や他optimizerのGPU再開の受入ではない。
CPUのstrict bundle preflightでもstep 1/2を確認し、CUDAは初期化しなかった。
使用済み専用run/datasetはDB・diskとも整理済み。小さな診断ログ・state・optimizerだけを
ignored localへ保持した。APIのH3注意表示とarch/adapterの記述をこの実測へ更新する。
変更PythonのcompileとCUDA未初期化の実importを確認した。frontendの注意表示は既存の
`trainingFeatureAdvisory`契約で表示され、型・default・保存値・実行経路は変更しない。
owner専用のbuild/type-checkは実行していない。

SD1.5にはローカルの公開ベース重みがなかったため、
[旧RunwayML配布のミラー](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)から
`v1-5-pruned-emaonly.safetensors`を検証用D:へ取得した。配布組織はRunwayMLの公式組織ではない。
revisionは`451f4fe16113bff5a5d2269ed5ad43b0592e9a14`、サイズ4,265,146,304 bytes、
全ファイルSHA-256は`6ce0161689b3853acaa03779ec93eafe75a02f4ced659bee03f50797806fa2fa`で
配布LFS hashと一致。共通model判定がsd15を返しCUDA未初期化であることを確認した。
これ自体はVAE交換のGPU学習・画質受入ではなく、その検証の前提を満たした段階である。

画質の完了条件は元画像の完全復元ではなく、主要な物体・概形・配置を認識できること。
codec間の差が大きくても、変換行列・畳み込み・noise整合を比較せずに検証を打ち切らない。
学習・保存復元の機能受入と、未学習生成の画質受入は別に記録する。

公式Qwen全重みの比較を、リンゴと洋梨、青い車の生成promptへ広げた。512pxではseed64/65、
1024pxではseed64、CFG1・24stepsで、独立に校正したA/Bと直交化noiseの候補を確認した。
果物の色・配置は一部残るが、車体の分裂と周期的な模様があり、先の狐1例を汎用受入にはできない。
pool座標を元セルの中心へ移す候補と外側低解像度区間の短縮も、既定2段U-netの画質を安定させなかった。

独立fitのinput Aとoutput Bには`A B = I`の保証がない。outputの中心行列Wについて
`A = pinv(W)`とし、Bの隣接kernelを`(I-W A) B_neighbors`へ投影する候補では、
BF16保存kernelの往復RMSEが0.00346となり、1024pxの果物・車の概形は改善した。
一方、output畳み込みの変更で強い周期模様が出たため、本番の校正方法へは採用しない。

出力Bを変更しない候補では、各stepの入力をFP32の正則化共役勾配法で逆写像した。
`x_t = (1-sigma) x0_target + sigma eps_target`、Bは元channelからtargetへのbiasなし3×3畳み込み、
bはoutput bias、`eps_source = Q eps_target`（Qはinput中心kernelの行直交化）として、
`z = argmin ||B z - (x_t - sigma eps_target - (1-sigma)b)||² + lambda ||z||²`、
native入力を`z + sigma eps_source`、target velocityを
`B v_source + eps_target - B eps_source - b`とした（eps-minus-x0 flow限定）。
lambda=1e-5・64反復のローカル試験で、1024px・seed64/65のU-netなしではリンゴ・洋梨の輪郭と
左右配置、車体・窓・車輪を識別できた。周期的な質感の崩れは残る。
両seedの全8条件ずつがreturncode 0で完走した。既定2段U-netでは概形は残っても細部が崩れ、
併用の画質受入は未完了。
生成結果は実画像ではなくpromptから生成した診断画像で、全画像・全codecへの保証ではない。
入力bridgeの学習可能な補正、noise所有権、snapshot保存復元、他の予測形式・参照画像・
channel減少時の非可逆性、反復演算の費用を扱う本番契約が未検証のため、runtime既定値は変更しない。
校正kernel・診断画像・ログはignored localだけに保持する。

同じteacher画像縮小の経路を公式Anima全DiT・TEでもGPU検証した。現在のAPIから
generalタグとpath一致を再確認した40枚で、元C16/8xからQwen 2.1 C64/16xへ512px校正し、
狐と青い本のprompt・seed63・CFG4・24steps・1024pxで11条件を比較した。
元codecの3条件、通常pairedの2条件、直交化noiseと残差補正の3条件、逆写像の3条件が
すべて有限latentを出し、returncode 0で完走した。交換後latentは64ch・64×64で、
元codecの16ch・128×128より空間セル数は1/4。校正済みbridgeの保存も確認した。
通常pairedは紫色の模様へ崩れるが、U-netなしのnoise補正では狐・本・尾を識別できた。
逆写像でも同程度の概形が得られ、このAnimaの1例では明確な画質優位は確認できない。
単発denoise計時はnoise補正2.99秒、64反復逆写像3.50秒。ウォームアップ・反復・
全体のencode/decodeを揃えたthroughput受入ではない。
既定2段U-netのavg poolは識別可能な形を失い、RMS poolは耳・体・青い本の大まかな配置が
残っても強くぼける。1prompt/seedの改善を既定U-net併用や全モデルの画質保証へ代用しない。
この結果からAnimaにも64反復の逆写像を一律に既定化せず、より軽いnoise補正を比較対象に残す。
実験候補の本番配線と、学習中のbridge補正・snapshot復元との整合性は未検証。
検証は既存runを作成・変更せず別プロセスで行い、校正画像とkernelはgitへ含めない。

Qwen→LTXの画質切り分けを追加した。現在のdataset itemのpath・generalタグと
sensitive/questionable/explicitがないことをAPIで確認した40枚だけで512px校正を行った。
公式全DiT・TE、狐と青い本のprompt、seed63、CFG1、24steps、512pxで比較した。
元codecでは狐と本を明確に識別できる。元codec＋既定2段U-netでは表面が粒状に崩れるが、
狐・本・尾の大まかな配置は残る。交換codecの通常velocity写像は色の模様となった。
noise残差だけでは配置に対応する色は出るが、十分な識別には届かなかった。

校正teacherを512px encode後のlatent縮小から、256px画像のencodeへ変更して比較した。
targetは512pxのままなのでruntime token数は増えない。生成した基準狐画像だけを使った
codec単体比較では、出力bridgeのtarget codec直接再構成に対するPSNRが20.60→24.99dB、
target→元channel→target往復は20.92→23.13dBへ改善し、顔と本の概形も保たれた。
単一の合成画像の測定であり、全画像・全codecの画質保証ではない。

新規画像VAE校正では、より強い空間圧縮へ交換しcropがtarget scaleで割り切れる場合に
teacher画像sideを`target_side * old_scale / new_scale`へ縮小する。共通画像経路と
Qwen/Mingへ配線した。RGB pixel base、同倍率、弱い圧縮への交換および動画経路は
既存のlatent resamplingを維持する。保存済みbridgeは再校正せずそのまま復元する。
校正resolutionのAPI/UI表記はtarget cropであることを明示する。

noiseの1×1中心kernelをSVDで行直交化し、noisy inputとvelocity residualの両方を
整える実験候補では、U-netなしで狐と青い本を識別できた。3×3直交化も概形は出たが、
一部の像の分裂が残った。既定2段U-netとの併用はavg/RMSの両方で未受入。
この1prompt/seedの候補を通常生成の画質受入や全arch完了へ代用しない。
noise policyはまだ本番へ配線せず、画像・校正行列はignored localだけに保存する。
共通画像校正の実encode寸法、RGB pixel/逆方向の保持、progress完了とbridge有限値を含む
CPU回帰238件、変更Pythonのcompile・CUDA未初期化の実importが通過した。
OpenAPIはparse済みでenum/defaultは不変。UIはlabelだけを変更し、型・空欄/default・
保存時の値変換を静的確認した。owner専用build/type-checkは未実行。
共通化後の本番Qwen Full trainerでも、公式全重み・24層block swap・2slotで
上記40枚の校正hookをGPU実行した。元codecの実encodeは40回すべて256px、
targetは40回すべて512px、校正済みbridgeの有限値と2段U-netの保持、returncode 0を確認。
この追加試験は校正hookの検証で、学習更新や画質回復の受入は含まない。

公式Qwen 2.1全DiT・Qwen3-VL TEからLTX-2.3の交換codecへ、合成図形2枚で
paired_spatial校正・既定2段U-net・Full学習1step・保存・step2再開を公開APIで完走した。
301 optimizer tensorを復元（fresh 0）、有限GradNorm、4shard保存を確認した。
外部C64→128・空間/16→/32で、同じ解像度のtoken数は1/4となる。
保存済みbundleを生成APIで読み込み、256px・2stepsの生成とVAE decodeも通過した。
この短い合成データ試験は機能検証であり、画質回復の受入ではない。

Qwenのcomponent読込時にはtrainerのarchが未作成であるため、読込用handlerから
交換後wiringを解決する。画像・動画の正規化VAE wrapperのencode/decodeには
Diffusers標準の配置hookを適用し、CPU offload時のCPU decoder／CUDA latent不一致を防ぐ。
生成の構造表示は交換後のcodec scaleとpatchサイズからtoken strideを算出し、
Qwen・Ideogramにもcodec identityを反映する。CPU回帰159件と変更Pythonのcompile・
CUDA未初期化の実importを確認した。frontendは既存ModelInfo契約と構造表示経路を
静的確認済み。ownerのbuild・型チェックは未実行。使用済み専用run/datasetはDB・diskから整理し、
診断ログはignored localに保存する。検証前のMing Layerモデル選択へ戻した。

明示したU-net specとVAE swapを併用する場合、入出力チャネル変更前に元構造のhashを
検証し、変更後のnative configに対して同じ層区間・skip・pool operatorを再識別する。
画像bridgeの宣言には元config hashを保存する。LTX/H3は保存済みsource config、ACEは
source owner configを使用する。保存済みcheckpointの読み込み時に元のUI/YAML specを受け入れるのは、元hashが
一致し、hash以外の構造が保存済みspecと完全一致する場合だけ。ユーザーの保存設定は
書き換えず、実行中のspecとcheckpointは変更後のhashを持つ。元hashを記録しない旧成果物は
この別名解決を使用しない。新規学習と再開の両方で同じ規則を使う。
画像CPU回帰180件、追加動画・音声47件で確認した。
公式Anima全DiT・TEとQwen交換VAEで、明示2段RMS specを指定したFull学習1step、
保存、元のUI/YAML specからstep2への再開・保存を公開APIで完走した。
689個のoptimizer stateを復元（fresh 0）、C16→64・空間/8→/16、校正済みbridgeと
RMS operatorを確認した。合成画像2枚のみを使用し、使用済みsmokeはDB/diskから整理する。
この機能検証は、以下の未学習生成の画質受入を満たしたことを意味しない。

U-net併用の画質切り分けを継続した。Animaの元VAEでは局所RMSを保つpoolにより
模様から橙色の動物・青い本の概形へ改善したが、Qwen交換VAEとの併用は未受入。
noise残差＋RMS、3×3 noise写像のSVD白色化、noiseのみ1×1直交化して空間相関を
除く候補を比較したが、交換先の2段U-netでは概形を回復できなかった。元codecで
低解像度区間を1段4層に限定した場合は狐と本の輪郭が残った。既定の2段配分の
画質受入には代えない。共通runtimeの実験的RMS operatorは保存・復元・API/UIへ
接続した。詳細・検証範囲は [rewiring contract](DIT_REWIRING_DESIGN.md) に記録した。
画像や校正行列はignored localのみで、tracked artifactには含めない。

画質受入は完全一致ではなく、主要被写体・概形・配置を認識できることを基準とする。
codec間の差だけを理由に校正やnoise整合の検討を省略しない。Animaのnoise残差候補は
1promptでこの水準に到達したが、H3およびAnimaのU-net併用は未受入。

Krea2のroot transformer形式を共通model判定へ追加した。loaderが対応済みでも
APIのU-net preflightがSD1.5と誤認する不具合を解消した。frontendの選択metadataも
同じ判定を使う。保存先へmodel_pathを切り替えるFull resumeでは、元モデルの参照を
保持して凍結TE・tokenizer・schedulerを解決する。交換codecの宣言・同梱重みの優先順位は維持する。
公式全DiT、Qwen3-VL TE、Qwen 2.1交換VAE、2段U-netで、合成画像2枚を使った
公開API Full学習1stepと3shard保存を完走した。有限GradNorm 35.3301、C16→64、
空間/8→/16の宣言とbridge/U-net/codec同梱を確認した。step1から再開し434個の
optimizer stateを復元（fresh 0）、step2を保存。dense checkpointの初期化をmeta＋
直接重み割当に変更し、step2からstep3の再開・保存も完走した。従来loaderで観測した
Python RSS 58.9GiBに対し、新経路の1秒間隔監視で観測した最大は35.76GiB。
保存重みは完全一致、CPU forwardはstorage alignmentによる数ULP差を許容する。
これは学習・復元・メモリの検証で、画質の受入ではない。
専用smoke run/datasetは小さな診断ログ・optimizer/stateを保持した後、DB・diskから整理済み。

noise写像を校正時点で凍結する`SpatialFlowNoiseSnapshot`を共通部に追加した。
bufferだけでinput/output kernelを保持し、bridge学習で変化せず、optimizerへ入らない。
RNGを消費しないcapture、weights-only保存復元、codec identity相違の拒否を検証した。
まだ本番のnoise補正policyやartifact exportには配線していない。
関連CPU回帰91件、compile・CUDA未初期化の実importを確認した。

Animaの画質切り分けを追加した。dataset 30の既存manifestから40枚を選び、各itemの
現在のtagsにgeneralがありsensitive/questionable/explicitがないこととpath一致をAPIで
確認してから開いた。公式全DiTで512pxのpaired_spatial校正を行い、更新ゼロのartifactを
作成。同じ狐prompt・seed63・CFG4・24 stepsで、通常velocity変換はU-net有無の両方で
紫色の模様となった。校正枚数の増加だけでは未学習生成は回復しない。

元codecで生成した合成狐をteacher encode→空間縮小→output bridge→交換codec decodeへ
通すcodec単体試験では狐と青い本の概形が残り、target codec直接再構成とのPSNRは
24.76dBだった（latent MSE 0.9152）。これは1合成画像の測定で、汎用画質の証明ではない。
native clean予測を交換先へ写してvelocityを戻す候補では、U-netなしで狐と本を識別できた。
拡張headの未学習出力をゼロcleanとして扱うローカル試験であり、既存headの意味を
本番で変更してはいない。2段U-netでは橙色の塊に崩れた。

別候補として初期Gaussianの写像残差を補った。`A0`はinput bridge出力の元channelだけを
残す演算、`B`はoutput bridgeのbiasなし演算として、`r = eps_target - B A0 eps_target`。
eps-minus-x0 velocityには+r、逆符号には-rを加える。sigmaで割らないため、clean予測方式の
低sigma除算を避ける。U-netなしの公式全重み生成では狐と青い本の概形が残ったが、
画質受入はこの1prompt/seedの実験候補に限る。元codec＋デフォルト2段U-netも灰色の
模様へ崩れ、外側pool区間を4..24から8..20、さらに10..18へ短縮しても、最深部4層の
交換先生成は橙色の塊だった。
通常のpaired_spatial生成やデフォルトU-netの画質受入を代用しない。

`SpatialAlignmentPair.untrained_flow_noise_residual`へ上記の検証用演算を共通化した。
flow符号、channel増減、BCHW/独立frame BCFHW、BF16、biasとclean終点、不正形状・
未校正の拒否を検証した。既存校正・Anima/U-netを含むCPU回帰67件、変更Pythonの
compileとCUDA未初期化の実importが通過。helperを使用した公式重み生成も通過した。
画像と校正行列はignored localのみで、gitに含めない。

本番の既定動作は変更していない。採用前に、学習batchではその露出のnoise、生成では
request所有のnoiseを明示的に渡し、CFG両分岐で同じ補正を使う経路が必要。img2img、
inpaint/reference、ancestral等の追加noiseは別に扱う。校正後に学習されたextra headを
元headのみと同一視しない。補正方針とnoise写像のsnapshotをartifactへ宣言し、旧artifactの
velocity解釈を保持するresume契約、実学習と生成の整合性を確認してから公開する。

Anima公式全重みの追加検証: 元16ch/8x codecをQwen 2.1の64ch/16xへpaired_spatialで
交換し、デフォルト2段U-netと併用したAPI Full runを実行した。合成図形2枚のみで
校正・TE/VAE encoding・2,091,929,216 parameterのAdafactor更新・codec同梱保存が通過。
step 1の保存から中epoch再開し、689 optimizer tensorを復元（fresh 0）、step 2の更新・
保存までreturncode 0で完走した。bridge calibrated flag、内部64ch、外部64ch/16xと
2つのU-net regionのmetadataを確認。lossは3.161→14.300、別条件の2更新であり
低下や画質回復を主張しない。合成2画像の校正は画質判定用として不十分。

公式TE・seed63・512px・24 steps・CFG4で元codecと保存済み交換モデルの生成を比較した。
latentは[1,16,1,64,64]→[1,64,1,32,32]、tokenは1024→256となり、単発denoise時間は
6.83秒→3.27秒。U-net化と2更新も含むためVAE交換単独の速度差ではない。元codecでは
狐と本を識別できたが、交換後は紫色の模様となり、画質未受入。次はgeneral限定で
より多様な校正データを用い、未学習と追加学習の効果を分けて確認する。

生成backendのtxt2img/img2img/inpaintが、conditioning helper内だけで定義された
`use_negpip`を参照する不具合を修正した。各入口で共通のsigned-prompt判定を使う。
3経路×NegPip有無でsampler到達・wrapper解除を検証し、swap/U-net/API capabilityを含むCPU回帰28件、
変更Pythonのcompile・CUDAを初期化しない実importが通過した。生成画像・校正行列は
tracked artifactに含めない。専用smoke run/datasetは診断ログ保持後にDB・diskから整理済み。

最新API検証: 専用run #173で公式dense H3のaligned bundleを読み込み、配布INT8
ConvRot TEでcaption encoding（39.76秒）、交換先LTX VAEでlatent encoding（2.80秒）、
Fullの1更新と4 shardのcodec同梱保存まで完走した。入力は元H3が生成した狐動画と
合成無音trackで、ユーザー実画像は使用していない。target C128・/32・時間/8、
2段U-netを併用し、49層block swap・fused AdamW8bitを使用した。有限GradNorm
14.1523を記録し、保存optimizerの638 state/nameとstrict bundle preflightを確認した。
実GPUでのoptimizer再開と画質回復はこの試験には含まない。

公開Full gateを解除し、上記の共通per-run契約を必須とする実験的機能へ移した。
frontendは共有capability表からFull選択とVAE交換の注意表示へ到達する既存経路を
静的確認した。owner専用build/type-checkは未実行。専用run/datasetはDB・diskから
削除し、診断ログのみignoredなlocal/verificationに保持した。以下のgate維持・
API未完の記述は以前の段階記録であり、この結果で更新する。

画質の受入基準（2026-10-07、所有者指定）: 元codecとの完全一致は要求しない。
主要な物体・概形・配置を識別できる水準を目指し、ぼけや細部の差は残ってよい。
その水準に達するまでは変換行列・畳み込み・ノイズ/予測値の整合性を比較検証する。
codec単体の再構成、未学習生成、追加学習後の生成は別々に判定し、機能通過だけで
画質受入を代用しない。現状のH3→LTX未学習生成の色の塊は、この基準を満たさない。

40枚general校正の入力3×3係数から白色ノイズの平均分散を推定し、入力振幅と
native DiTのclean-fraction時刻を併せて補正するローカル試験を追加した。
出力はnative clean latentを経由して交換先velocityへ戻す。位置ごとの時刻補正は
U-netのpoolingが異なるAdaLNラベルを混ぜない制約で拒否されたため、動画共通の
補正係数で比較した。公式TE・同prompt/seed・target-native grid・2段U-netで
31評価と73frame decodeは通過したが、主要物体を識別できず画質は未受入。
振幅補正は相関ノイズや失われた空間/時間情報を復元するものではない。この候補は
本番へ採用せず、ローカルスクリプト/生成物だけを保持する（gitには含めない）。

さらに、生成開始時の既知targetノイズを入力畳み込みに通し、残りノイズ率に比例して
`eps_native - A eps_target`を加える候補を比較した。native 24 channelには別seedの
単位Gaussianを置き、追加channelはゼロとし、native clean予測を出力3×3 bridgeで
target velocityへ戻した。公式TE・同prompt・target seed63・native noise seed64・
target-native 160 row・2段U-netで31評価と73frame decodeが通過したが、狐を
識別できず未受入。caption条件・gridは維持したが、独立nativeノイズを追加するため
同一ノイズ軌道の比較ではない。これも本番には採用せず、生成物はignored localのみ。

H3 Full factoryを内部alignedアダプターへ接続し、共通の読込前契約を追加した。
train_unet有効・text/image encoder学習無効・target codec同梱・paired_spatialを必須とし、
新規交換では浮動小数点DiTのheaderを、保存済みbundleでは既存の厳密なnative preflightを
確認する。API/VAE事前検査、runner、Full constructorで共有し、adapterも所有権を再確認する。
交換sourceを省略した保存済みFull構成もrunnerの検査を通る。公式dense重みと公式Full
bundleのheader検査はCUDA未初期化で通過した。公開capabilityゲートは実trainer/APIの
end-to-end確認まで維持するため、factory接続だけでUIのFull選択を解放したとは扱わない。
変更backendのcompile・実importと、Full契約/学習/codec保存復元/VAE交換のCPU回帰
109件が通過した。frontendは既存capability理由に従ってFull選択を無効にする経路を
静的確認した。owner専用build/type-checkは未実行。

実`FullParameterTrainer`の公式bundle読込、factory選択、49層offload、共通optimizer
setupによる638個のfused Adafactor hook登録、arch dispatcher経由の2更新も通過した。
各更新で全638tensorのhook発火、有限gradient、gradient解放、optimizer step値を確認。
総90.64秒、観測RSS最大47.16GiB、CUDA reserved約8.14GiB。入力は元H3が生成した
狐動画を交換先VAEでencodeしたもので、公式BF16 TEの保存済み条件を使用した。
loaderが選んだcompanion TEは配布INT8 ConvRot版で、この試験ではcaption再符号化や
dataset/runner/APIの全ループを実行していない。公開gateを外したのは検証プロセス内だけ。
loss 2.9351/3.6895は別時刻・別ノイズの値であり、画質回復の証拠ではない。

実trainerでDiTのLR照合が省略されるログを確認した。再開時のLRは既にadapter groupの
snapshotで保持されており、実効LRの不具合とは判定しない。共通reportを改善し、旧U-net
component表と対応しないDiTでも、optimizer構築前にadapterが渡したgroup LRと構築後の
base LRを照合する。warmup後のcurrent LRは比較せず、fused group再構築は既存の専用
警告を維持する。アーキテクチャ別のLR表を追加する変更ではない。
変更backendのcompile・CUDA未初期化の実import、LR照合/再開とH3契約/学習のCPU回帰
122件が通過した。今回の変更はAPI parameter・frontend操作経路を変えない。

最新到達点: H3公式全重みでtarget-native /32 VAE・paired_spatial・2段U-netを併用した
Full更新、native bundle保存復元、optimizer精度保持と次更新まで通過。
公式TEによる条件付け・生成decodeまで通過したが、H3→LTXの未学習生成画質は未受入。
公開Full経路は実験的に解放済み。他モデルの公式全重みでの受入は未完。
以下は段階別の検証記録であり、途中の未完事項は後続の結果で更新する。

H3公式captionで31回denoise→本番`decode_video`→73枚・256×256 RGB出力まで確認した。
最初の直接decode検証はFP32 latent/BF16 VAEのdtype不一致で失敗したが、本番helperは
VAE dtypeへのcastを既に持っていた。検証を同helperへ揃え、decode前にlatentを保存した。
元H3/元VAEの同prompt・seedでは狐の概形が出る。交換先LTX VAE・2段U-net・合成校正
のbundleは色の塊になり、画質受入にはならない。bundleには合成条件でのFull更新2回が
含まれるため、厳密な未更新モデル同士のA/Bではない。

DBで現在のratingタグを再確認したgeneral画像のみを校正/評価に使用した。
6枚・256解像度の校正と独立2枚の評価では、交換先VAE単体の再構成に対するPSNRは
11.16/15.65dB。40枚・512解像度で102,400観測を校正し、未使用2枚で16.74/19.15dB。
評価画像と解像度が異なるため、この差を枚数だけの効果とは解釈しない。
後者は概形が残るがぼけ/格子状の崩れがあり、元/交換先VAE単体の再構成は概形を保つ。
画像・校正係数・検証bundleはgitに含めず、`local/verification/h3_official_quality/`に保持する。
本番の校正画像選択をgeneralへ制限する変更ではない。

40枚の校正を生成へ適用しても崩れは残り、U-netを外した比較でも狐の概形は戻らなかった。
入力3×3係数が白色ノイズを変換した際の各native channelの標準偏差は0.328〜1.061、
出側native channel部分は0.742〜4.269だった。これは係数の静的な振幅評価であり、
生成中の全分布や原因の確定ではない。追加headをclean residualとして解釈してclean latent
を介して戻すローカル試験も概形を回復できず、本番には採用しない。

targetの生成gridは`[10,8,8]`・160 video rows、nativeは`[22,16,16]`・1,408 rows。
target/2段U-netの31評価は49層offloadで約101秒、GPU全配置で7.25秒だった。
後者のdenoise中の観測CUDA allocated/reservedは37.73/37.88GiB、RSSは約3.86GiB。
これは小解像度・caption 25tokensの単一測定であり、元モデルとの速度比や大解像度での
配置可否を主張しない。GPU全配置の結果は本番のblock swap defaultを変更する根拠ではない。

公式H3が生成した73frameの狐動画を元VAEでdecodeして交換先VAEでencodeし、公式TEの
25token条件と生成済みnative audio latentを使うFull更新も2回通過した。
全638tensorの各step更新と有限gradientを確認し、lossは2.9351/3.3067（時刻は別々）。
総93.59秒、観測RSS最大45.72GiB、CUDA reserved約8.28GiB。
VAEは符号化後CPUへ戻して学習し、ユーザー画像はこの学習テストに使っていない。
audio VAEによる符号化・音質の受入や画質回復学習の証拠ではない。
公開Full拒否の理由は古い「33Bで48GBに収まらない」から、実際の公開trainer/API未受入へ
更新した。trainer fallbackもAPI capabilityの同じ理由を読み、公開gate自体は維持する。
変更Pythonのcompile・CUDA未初期化の実importと、API/trainer両拒否理由の一致を確認。
training capability CPU回帰9件が通過した。frontendの理由は既存string mapを読むため
型/操作経路は変わらず、owner専用build/type-checkは実行していない。

生成側も`cpu_master_layout.py`を共用し、frozen hook conductorとforward-only block
offloaderでpageable CPU masterを借用する。H2D-onlyのpinning指定無視と初期配置時の
GPU→CPU往復を修正。CPU回帰17件、生成GPU4条件・H3学習GPU8条件（別途CPU2件）通過。
公式32B BF16 Qwen3-VLのtext-only RoPEに3軸position IDsを渡す修正を加え、小型実
Qwen3-VL text stackとのCPU出力一致を確認。公式50層の2prompt（各25tokens×5120）も
有限値で符号化・保存できた。実画像は未使用。最初のcaption 34.62秒、次14.80秒、
観測RSS最大48.138GiB。これは符号化受入であり、生成画質や公式条件付き学習の受入ではない。

共通mutable conductorの`use_pinned_memory=false`では、連続したCPU tensorをmasterとして
借用し、dense全重みをpacked planeへ複製しない。pinned指定・非連続tensorは従来経路を維持する。
CPU master/source file不変の回帰5件、関連VAE/U-net回帰を含む63件、compile/実importが通過。
小型実H3のGPU検証はpinned有無×U-net有無×FP32/BF16の8条件で3回更新を確認した。
借用経路はtensorごとの転送であり、速度改善を主張するものではない。

公式H3全50層＋LTX /32・128ch VAEでは、49層CPU master/2slot構築、合成画像2枚による
paired_spatial校正、73frameのtarget encode（latent `[1,128,10,8,8]`）まで通過した。
続く全DiT forwardでhost memory安全ガードが停止したため、公式全重みの学習受入は未完。
実画像・公式TE/audio VAEによる画質検証は行っていない。公開H3 Full gateは維持する。
層別traceではblock 12→34でRSS 49.13→58.61GiB（約0.43GiB/層）、CUDA allocatedは
3.727→3.738GiBだった。34層目で空き0.83GiBの安全停止。loaderのSwiGLU並べ替えコピーと
元ファイル参照の併用が次の調査対象であり、GPU slot増殖と断定できる計測ではない。

H3 readerのSwiGLU変換元をowned file readへ変更し、並べ替えコピーと元mmapページの重複を
除いた。単一/hybrid選択、FP8・INT8 ConvRot・W4A8を含むCPU回帰43件が通過。
公式20.1B H3の読込直後RSSは31.745→16.816GiBへ低下し、全50層のforward/逆伝搬と
638tensor全ての2回更新が86.69秒で通過した。合成画像2枚の校正、target /32・128ch、
2段U-net（最深4層）を併用。観測RSS最大49.929GiB、CUDA reserved最大約8.002GiB。
入力conditioning/audioは合成tensorであり、公式TE/audio VAEや画質受入の証拠ではない。
Full保存・optimizer再開・公式条件付けの検証が残るため、公開Full gateは維持する。

続く公式Full bundle保存は4shard・約38.9GiB（検証用D: `local/verification/h3_official_resume/`）。
別プロセスでVAE/bridge/U-net込み復元、同一乱数でloss 3.7018637657165527が保存前と一致し、
638tensor全てがstep=3へ進んだ。optimizerは638tensor全ての値・dtype一致を確認。
その過程でPyTorch復元がAdafactorのFP32モーメントを半精度parameter dtypeへcastする不具合を
修正した。共通factoryの通常Adafactorとfused Adafactorの両方に復元精度保持を配線する。
FP16/BF16/FP32、beta1有無、通常/fused更新の再開後数値一致・入力state非変更を含む
関連CPU回帰73件、変更Python compile/実import（CUDA未初期化）が通過。
これは合成conditioning/audioでの機能検証であり、公式条件付け・生成画質の受入は未完。

H3のembedded交換VAEを学習用に読み込む際、native用の一律fp16変換を適用せず、
保存済みprecision/latent identityを維持する。校正済みpair・codec/model契約を確認し、
外部channel、空間縮小率、frame policyとU-net累積縮小をtraining wiring/bucketへ反映する。
内部のMiniMaxH3AlignedFullParameterAdapterは非量子化DiTとbridgeを学習対象とし、
TE/両VAEを凍結、native Full bundleを保存する。量子化・未校正モデルはoptimizer構築前に拒否。
公開Full trainer/APIの拒否は維持する。実転送residency、公式全重みでの受入は未完。
合成画像のみでchannel増減・fp32/bf16・U-net併用の勾配/保存復元を確認。
関連CPU88件、最終identity/wrapper検証7件、変更Python compile・CUDA無し実importが通過。

H3の新規swapを共通apply_latent_spaceからhandlerへ接続し、paired_spatialをautoの方式とした。
交換先のresolved tensorsをassignしてprecision/identityを維持し、optimizer構築前にlatent I/Oを
再配置する。校正待ちのpairでoptimizerは構築できるが、forwardと保存は校正完了まで拒否する。
元H3/targetの両frame latticeが受け付ける最短moving clipを共通helperで選び、LTXも同helperへ移した。
校正はmain/optimizerを退避してteacher→targetの順にVAEを載せ、停止時も両VAEをCPUへ戻して再試行できる。
CPU/memory-mapped H3 conditionerに不要な.to('cpu')を行わない。教師latentは既存H3学習と同じ
ImageNet pixel変換とFP32 mean/stdを使い、targetの正規化はNormalizedVideoVAEで一度だけ適用する。
BaseTrainerのcheckpoint-as-baseにH3ディスパッチを追加し、resume時のU-net編集を拒否する契約も渡す。
読み込み後のhandler再構築でtarget frame格子/空間倍数がnative値に戻る漏れを修正した。
実小型H3 DiT/codecで16→32/8縮小、channel増減、bf16 target、U-net併用の校正→実train_step→保存→
optimizer再開後の次更新を合成画像で確認。関連CPU159件、最終再開ディスパッチ/handler検証14件、
変更Python compile・CUDA無し実importが通過。公開Full APIは引き続き未解放。
公式全重みのdequant/実GPU residency、学習・画質・速度の受入は未完。

H3公式scaled-FP8 DiTのFull用dequant変換をCPU streaming utilityとして追加した。
元Comfyキーを保持し、QKV分割とSwiGLUの半分入替は既存loaderに任せる。
既存dequantと同じcompute dtypeでscaleを乗算し、FP32指定headを維持する。
`full_precision_matrix_mult`のbool宣言は対応、未知宣言・ConvRot/packed重みは拒否する。
出力は既存ファイルを上書きせず、完了時のみ公開し、例外時は自分のpartialを除去する。
provenanceはsource path・size・mtime・header digestであり、全内容hashではない。

2026-10-06の公式fl2va（FP8 200行列）変換は123.11秒、出力40,225,724,624 bytes
（37.46GiB）、観測RSS最大0.787GiB、CUDA未初期化。
出力は`<PRIVATE_PATH>`。
全200行列の先頭/中央/末尾600行はdequant値とbit一致し、meta上の実50層モデルへ
既存mapperを適用して全635キー/形状が一致した（parameter census: 20,111,430,528）。
これは全tensorの数値比較や実モデルのFull GPU学習・画質受入ではない。
CPU回帰11件、変更Python compile/実importが通過。公開Full APIは未解放。
再生成はrepo venvで`tools/convert_minimax_h3_full_base.py SOURCE OUTPUT --official-dir DIR`を
実行して計画確認後、`--execute`を付ける。実GPU residency/optimizer退避の検証が次の段階。

H3/LTXのdense Full初期配置は`training/model_staging.py`で、退避予定blockをCPUに残し、
resident block/heads/bridgeのみを指定deviceへ移す。conductorの所有権確定はadapter設定後。
別modelのblockやblock間/resident境界を跨ぐ共有tensorは移動前に拒否する。
frozen DiTのLoRA/TE-only経路は従来の配置を維持する。
関連CPU37件、最終共有tensor拒否4件と変更Python compile/実importが通過。

`minimax_h3_aligned_offload_gpu_test.py`（`SUSHI_VAE_SWAP_GPU_TESTS=1`）で実小型7層H3の
paired_spatial、target-native /32、追加channel、U-net有無、FP32/BF16をCUDAで検証した。
5層をCPU master/2slotで退避し、fused Adafactorによる3回更新で全parameterのstep=3、
GPU更新直後にGPU内cloneした値とD2H後のCPU値がbit一致、各回のslot解放/flushを確認した。
resident版とのparameter相対L2最大はFP32 2.98e-8、BF16 0.00160。BF16の独立した
学習列はbit一致ではなく、lossと各tensor相対L2をcompute precision以内で検査する。
FP32はH2D 499,200/D2H 374,400 bytes、BF16は353,280/264,960 bytes（各3更新）。
GPU4件が通過。合成tensorのみで既存runは変更していない。
公式全モデル、実caption encoder、Full optimizer/resume、画質/速度の受入と公開Full gate解除は残る。

共通encoder refillのmain復帰でモデル全体へ`.to(cuda)`していた漏れを修正した。
`training/mutable_model_residency.py`をBaseTrainerのmain CPU/GPU移動へ接続し、mutable
conductorのCPU masterは移動対象から除外、CPU退避時にidle slotをpark、復帰時に再確保する。
resident weightsのparameter identity/gradは維持し、conductorが別ownerに跨る場合は移動前に拒否。
Ming/SenseNovaの専用経路は維持する。共通mutable経路を使うH3/LTX等に適用される。
実小型H3 GPU4条件で3更新の間にBaseTrainerのCPU/GPU往復を挟み、master pointer維持、
全slot解放/再確保、bit一致の書戻し、次更新の継続を確認した。関連CPU21件、compile/実import通過。
保存復元テストはstateのbit一致を確認し、forward比較は両側no_gradで同じ実行モードに揃えた。

公式LTX VAEのみを`<PRIVATE_PATH>`へ取得した（1,452,233,194 bytes）。
repo `diffusers/LTX-2.3-Distilled-Diffusers`、revision `432e0d3c2d1769aaa4d295f9243f7062bf6b47ee`。
公式H3全DiTのstrict読込は20,111,430,528 parameters、RSS約31.74GiBで成功。
公式H3 VAE/LTX VAEの読込、/16→/32・24→128channel・最深4層の2段U-net構造適用まで成功した。
resident初期配置はCUDA allocated 2.24GiB。ただし49層CPU master構築でavailable RAMが
0.60GiBまで低下し、検証プロセスだけをmemory guardが終了した。校正/学習更新は未実行。
これは公式Full学習の受入ではない。次はmaster構築時のcheckpoint/CPU plane二重保持の削減。
既存run/DBと既存modelファイルは変更していない。検証入力は合成画像のみ。

LTX学習のRoPE bounds、dummy audio用clip実時間、training bucketのframe格子を
VideoCodecContractへ接続した。independent/causal/H3 chunkを同じ座標helperで扱い、
通常codecの座標は従来と一致する。H3 chunkの校正clipはsource LTX8と共通の最短73frameを選ぶ。
aligned wrapperが座標を内部生成する場合も同helperを使い、明示座標は維持する。
小型の実LTXモデルでchannel増減・per-token sigma・U-net併用を3policyで確認し、
bridgeと追加channelへ勾配が届く。CPU回帰77件・26subtest、変更Python compile/実importが通過。
これは公式全重みの学習・画質受け入れを意味しない。

LTX交換モデル専用codec_pipelinesをloader・training swap・image/condition派生pipelineへ接続した。
diffusers 0.38.0の各__call__/prepare_latentsだけを継承元から抽出し、frame数とRoPE計算を置換する。
Apache-2.0ヘッダー・元source SHA256・再生成toolを保持し、生成物の再現一致をテストする。
通常モデルのクラス選択は変更しない。noise/unpackは実target frame数、audio長はpixel実時間を使う。
H3 conditionのpixel開始点とclip切詰めはframe spansで求め、動画の異なるchunk位相や短すぎる
残り区間は明示拒否する。実小型H3 VAE+LTX DiTの2stepでtext/image/condition、dense/U-netを確認。
22pixel→7latentの格子、音声長、保持latent完全一致を検査し、既存学習/保存復元を含む29件が通過。
全変更Pythonのcompile・CUDA無し実importも通過。合成データのみ、run/サーバー変更なし。
外側のoutpaint snap/trimもcodec frame spansへ接続した。H3の動画条件はchunk位相が一致し、
最低22frameを保持できる開始点から選ぶ。まだ1frameしか入らない短い動画を黙ってstillへ変換せず拒否する。
通常causal codecの既存tie-breakは維持する。condition pipelineとbackendは共通のclip切詰めhelperを使う。
実小型H3 VAE+U-net LTXのbackend outpaintで39pixel framesへdecodeし、pixel17..39に配置する
合成22frame入力がbyte完全一致することを確認。API geometry・chain等を含むCPU回帰109件と
変更Python compile/実importが通過。
chainは既存outpaint_placementsがfreeのみの場合、生成spanでなく出力全体をcodec格子へ乗せる。
継続の追加spanがcap以下になる最大有効totalを選び、shot-aligned解法も同じ全体格子を使う。
frontendの次total計算も合わせ、22→39→56→73→90→107の計画・queue用totalが一致する。
実交換モデルのHTTP plan/validate・hash保持、古い/変更された計画の拒否、cap22/39/124を確認。
H3 targetの一律公開拒否は撤去し、base/cached派生pipelineがCodecGeometryで同じVAE/DiTを
共有することを事前検証する。未配線/古いclockは引き続き拒否し、モデル情報では生成不可を表示する。
block swapの新wrapper/無効化でdense alignmentが外れる漏れも修正し、追加channelの外部幅を保持する。
関連CPU109件、frontend pure-function/Syntax7件、Python compile/実import・OpenAPI parseが通過。
実codecの39→56frame連続outpaintと前prefix39frameのbyte保持を含む追加10件も通過。
GPU offloaderの実転送・公式重みでの学習/画質/速度・実UIの受入は未完。

現在モデル情報へloaded_video_constraintsを追加し、校正済みbundled video codecの実frame格子、
空間倍数、frame-group policy/temporal scale、モデル由来のFPS/範囲を返す。
標準/schema capability tableを変更せず、現在モデルのコピーだけをenrichする。外部channelも
codecの値に合わせ、元architecture channelのstale値を表示しない。
codec_contractsを明示してvideo_constraints_payloadを再利用し、H3 chunkはcyclic pattern、
独立frameは[1]、causalは空pattern+先頭1/以後scaleのpolicyで表す。
LTXのH3 chunk時計はpipeline配線が未完/古い状態でもモデル情報を取得でき、generation_available=falseとして表示する。
chain planの格子とcontinuation-overlap resolverは、要求architectureが現在モデルと一致する場合
同じloaded契約を使う。他architectureのoffline planとunload後は元の標準契約を保つ。
frontend StartupContextはモデル情報の契約を標準capabilitiesへimmutableにoverlayする。
geometry内容でmemoを保持し、同じ内容のpollでpanel再正規化を繰り返さない。
unload/通常モデルへの切替でoverlayが消え、通信失敗時は既存の最後のmodel-info保持経路を維持する。
InpaintPanel/VideoInpaintTimelineとchain overlap候補を同じpolicy-aware latentGroupSpansへ接続した。
causal2の境界は1,3,5,...で、先頭1frameを途中に繰り返さない。timelineの説明もpolicyを表示する。
既存videoChainMathのChainContextVariantCapability型import漏れと、不正group幅での無限loopも修正した。
OpenAPIのLoadedModelInfoと新規LoadedVideoConstraints、frontendの両ModelInfo型を揃えた。
実小型H3/LTX codecでのモデル情報・chain生成span照合と既存chain回帰166件・24subtestが通過。
追加の未配線clock表示とOpenAPI field型/enum確認を含む5件も通過した。
frontend pure-function/Syntax検証5件が通過。build/type-checkは所有者の実施待ちで、実UI/GPUの受け入れを
意味しない。変更Pythonのcompile・CUDA無し実importも通過。合成データのみ使用しrun/サーバーは変更なし。
編集済みchain manifestも現在のloaded codecで再検証する。初期span、各segmentのprefix/anchor/overlap、
実outpaint placement、pre-roll anchor位置と個数、FPS、最終長が一致しなければ新hashを返さず拒否する。
wire復元で明示anchor_countを配列長で上書きせず、矛盾を検出できるようにした。
通常/offlineモデルの従来検証は維持し、有効なH3/LTX計画はhashとseedを変更しない。
確認dialogはcodec geometry変更後の再検証を必須とし、閉じた後や新planへの古い応答を捨てる。
編集中のprompt/referenceはgeometry変更だけでは再planで置き換えない。
HTTP経由のCPU回帰103件、frontend pure-function/Syntax確認6件、Python compile/実importが通過。
prompt/cacheと実chain queueのGPU受入、校正/Full owner、
公式全重みでの学習・画質・速度、実UI確認は引き続き未完。

公開txt2vid/img2vid/ref2vid/inpaint-video/outpaint-videoの事前検証へloaded codec契約を接続した。
loaded_video_codec_contractはweightを読まず、codec facade/校正済みbridge/backbone/外部channel/
component geometryの一致を確認する。不一致をモデル標準codecへのfallbackで隠さず400とする。
validate_video_geometryはtargetのframe latticeと空間倍数を使い、モデルのproduction floor/ceiling、
FPS、trained-range advisory、still-image特例を保持する。H3 causal2では124を125へsnapし、
独立frame codecでは126を141へ変更せずそのまま使用する。
inpaint/outpaint/continuation-overlap plannerへ同じ契約を渡す。LTX free placementの出力frame数も
固定8k+1ではなくloaded codec格子で検査する。route/backendが別のcodec格子で検証する差を除去した。
共通TemporalSpecへlatent_spatial_patchを追加し、必要空間倍数は元policyとtarget scale*patchのLCMとする。
H3はpatch2、LTXはpatch1なので、LTXに不要な2倍制約を課さない。
LTX pipelineのH3非一様chunk時計はinstalled target-clock pipelineを検証し、未配線/古い場合400で明示する。
これは残作業の保護ゲートであり、アーキテクチャ間交換の要求を満たしたことにはしない。
OpenAPIの既存video endpoint説明を更新し、request/response/defaultのfieldは変更しない。
既存geometry/editingと実小型H3/LTX paired codecのCPU回帰168件が通過した。
追加したLTX chunk-clock拒否を含む14件も通過し、変更Pythonのcompile・CUDA無し実importと
OpenAPI YAML parseを確認した。合成データのみ使用し、学習run/サーバーは変更していない。
公開handlerからのcontract受渡しはASTでも確認したが、HTTP/GPUでの生成受け入れとは区別する。
frontendはarchConstraints.tsの静的規則参照とStartupContextの取得・更新経路を確認した。
現時点のcapability payload/chain gridは標準architecture契約のままで、loaded codecへ更新する
配線を次段階に残す。frontend build/type-checkは所有者確認、公式全重み/GPUの受け入れも未完。

H3のnative Full bundleを公開ModelLoader/architecture loaderから復元する分岐を追加した。
単一safetensorsとshard indexのformat/model_typeを判別し、認識済みbundleの不正metadataは
通常weight loaderへfallbackせずstrict preflightで拒否する。未知/壊れた通常fileの判別probeはsoftに扱う。
shard metadataのmodel_type mappingにH3が欠けていたため、SD1.5への誤判定も修正した。
保存済みcompanion参照のTE/projectionをheader gate後に先にmapし、埋込みtarget codec/bridge/DiT、
audio VAE、tokenizer/processor/schedulersを復元する。元video VAEとcommunity image VAEは読み込まない。
target codecの精度とTE/projectionの組はcheckpointの宣言を保持し、変更override/hybridを拒否する。
geometry-only loadはTEとagreement診断を省略する。通常loadは既存のTE agreement advisoryも呼ぶ。
frontendのComponentOrigin型に合わせ、外部参照TEのoriginはselected_externalとする。
埋込みVAEはembedded_checkpointとして表示し、外部codecと誤表示しない。
関連CPU回帰185件が通過し、GPU依存1件はskipした。変更Pythonのcompile・CUDA無し実importも通過。
実小型codec/DiTを単一・shardedで復元して重み完全一致を確認し、companion builderはCPU用代替を使った。
既存header拒否テストの__new__ mockが後続testへ残る問題も、signatureを保持する__init__ mockへ修正した。
合成データのみ使用。学習run/サーバーは変更せず、frontend build/type-checkは所有者確認のままとする。
これはloaderの接続であり、公開routeのtarget frame制約、校正/Full owner、GPU offloader、
公式全重みでの学習・画質・速度の受け入れを意味しない。公開swap training gateは解除していない。

video codecの共通frame_spansを追加した。独立frameは幅1、causalは先頭1+以降temporal scale、
H3 chunkは既存の1,4,4,4,4の繰返しとし、全区間の和がdecode frame数と一致することを検査する。
共通temporal_spec_for_codecはモデルのproduction floor/ceiling、FPS、placementを保持し、
codecのframe lattice・latent数・pixel alignmentだけを交換する。
inpaint range、outpaint生成span、pinned-tail overlapのplannerは内部引数でcodec契約を受け取る。
H3 backendの時間pinとspatial maskのframe spanへ同じ契約を渡す。production floorが新しい
lattice上にない場合も、floor未満へtrimする誤った案内を出さず、必要な有効frame数を示す。
U-netのspatial poolingはclean/noisy AdaLN labelを混在させられないため、部分cellのspatial pinは
条件encode前に拒否する。pooling cell全体のpinとtemporal pinは実codec/実samplerで保持を検査する。
chain preset/cache、校正/Full owner、
公式全重みでの学習・画質・速度はまだ未完。内部plannerの接続で公開swap gateを解除しない。
APIのrequest/response/defaultやfrontendは変更していない。
共通時間span/既存editing planner/実H3生成/codecのCPU回帰228件が通過した。
独立・causal・強空間圧縮codec×dense/U-net×追加/削減channelの時間/空間pinを実samplerで検査し、
保持対象rowの完全一致、preview/最終RGBの形状、連続生成の一致を確認した。
変更Pythonのcompile・CUDA無し実importも通過。合成データのみ使用し、学習runは変更していない。

H3生成backendへtarget-native codecを接続した。pixel frame数・空間scaleからtargetの
latent gridを決め、条件encode前にcodec/backbone/clock/外部channelとU-netのgrid整合性を検査する。
plain/ref2vaのpacked builderへ同じcodec契約を渡し、noise draw・sampler・preview・unpatchifyは
その小さい格子を使用する。元格子へのruntime upsampleはしない。
NormalizedVideoVAEへの条件画像/動画は[-1,1] RGBで渡し、正規化済みposterior sampleを使用する。
target codecにはH3固有のfp16 round-tripを追加しない。seed付きposterior sampleは維持する。
最終decodeもfacadeが正規化を所有し、H3のmean/stdを二重適用しない。
交換後はT=1でもsource用community image VAEへ切り替えず、必ずtarget codecでdecodeする。
参照canvasのmultipleは32とtarget scale*2の最小公倍数、参照動画のsnapはtargetの時間契約で決める。
因果/独立codecでもconditionerが必要とする最低13 pixel framesを残す。
stagingはaligned wrapperを選び、block swapのresident childrenにもbridgeを含める。
teardown後も外部channelを持つaligned wrapperへ戻して連続生成の境界を保つ。
dense aligned経路でもcache/Spectrum/debug skip/probeは事前に拒否する。
合成データの実小型H3 DiT・画像/LTX causal codecを使用し、dense/U-net、追加/削減channel、
text/keyframe/ref2va image、preview・最終RGB・連続生成をCPUで検証した。
scale32の実2D codecでも格子が縮み、source scale16に比べspatial token数が1/4になることを確認した。
text encoder/presentationとVRAM計測はCPU検証用の代替を使用するため、公式TEやGPU offloader、
公式全重みの速度・画質を立証するものではない。従来H3の条件sample/丸めとdecode RGBは独立oracleで完全一致した。
1-channelでもencoderのgroup_sizeが成立するようLTX小型fixtureを修正した。
関連H3/LTXのCPU回帰294件・14 subtestが通過、GPU依存1件はskipした。
U-net格子の早期拒否assertionを追加した1件も通過し、変更Pythonのcompile・CUDA無し実importを確認した。
外部画像・動画・音声は使っておらず、frontend/APIの変更・学習runの変更はない。
公開loader dispatch、routeのtarget frame制約、inpaint/outpaintのchunk依存planner、clip/cache、
校正owner、Full adapter/offloadの接続は未完で、公開swap gateは解除していない。

H3の選択済みcompanion参照を`minimax_h3/component_sources.py`へ追加した。
通常loaderが実際に選択したsource video VAE、audio VAE、text encoder、外部projection、
任意のimage VAE、official config treeとvariantをinner modelへ保持する。
geometry-only probeはencoder/projectionを解決していないため記録しない。
native Full bundleはこの参照を単一/sharded metadataに保存し、復元・再保存でも保持する。
declared pathはabsoluteかつ存在必須とし、config treeのpipeline class/config/directories、
componentの重複を検査する。明示的な外部TE/projectionをdirectory探索で置き換えない。
参照欠落はDiTのmeta構築やcodec tensor読込より前に拒否する。
これは選択先の参照保存であり、外部weightの同梱やcontent hash固定ではない。
公開native loader接続時にはsource codecのlatent identityとTE/projection pairingを別途照合する。
hybridのroute契約保存は未実装なので、その参照付きbundleのexportは拒否する。
参照のない低水準bundleは従来通りtensor単体の復元検証に使えるが、公開companion layoutは
参照を必須とする。公開loader dispatch、生成codec staging、Full owner/cache/offloadの接続と
公式全重みでの学習・画質・速度検証は未完であり、H3公開swap gateは解除していない。
合成データの実小型DiT/codecで単一・分割の保存・復元・再保存を検証した。
関連native artifact/loader/converted TEを含むCPU回帰35件が通過した。
変更PythonのcompileとCUDAを抑止した実importも確認した。frontend/APIの変更はない。

H3 native Full bundleの保存・復元を`minimax_h3/video_artifact.py`へ実装した。
単一/sharded safetensorsはnative DiT（net.）、target codec（vae.）、bridge、元/交換後geometry、
pixel_frame_v1の時計、U-net identityを同梱する。保存時に実codecのweight hash/config/classを照合し、
header preflightでcanonical config、全native tensorのshape/dtype、shard metadata/ownership、
codec宣言とgeometryを検査する。量子化Full base・未校正bridge・改変されたcodecは拒否する。
読込時はcodec実weightのlatent hashを検査してからbackboneを確保し、各componentを一度だけ読む。
共通ResolvedVAE.load_module(assign=True)はmetaで構築後にstateをassignし、初期weightの複製を避け、
codecのtensor dtype/storageを保持する。backbone cast時も読込元tensorを順次解放する。
小型実H3のFP32/BF16・追加/削減channel・単一/sharded bundleで、保存前後のweight/dtype完全一致、
video/audioとcodec encode/decodeの数値一致、optimizerをdiskから復元した次step、再保存を確認した。
テスト準備も公式loaderと同じFP32 RoPE（非persistent buffer）を保持するよう修正した。
output/次stepの浮動小数点比較はrtol=1e-5, atol=1e-6、保存weightは許容誤差0とする。
関連H3/U-net/LTX artifact・画像/音声source回帰124件・14subtestが通過し、storage共有/読込回数を
追加したartifact検証、causal video codecの同梱・時間契約・encode/decode、dense復元を含む13件も通過した。
誤ったdepth/curve設定はmodel構築前にheaderで拒否することを確認した。
変更PythonのcompileとCUDAを抑止した実importを確認した。外部画像・動画・音声は使っていない。
これはarchitecture moduleのnative bundle経路であり、公開H3 model loaderのcompanion探索、生成backendの
target shape/codec staging、clip/cache、校正owner、Full adapter/offload・公開gateへの接続は残る。
公式33B全重みの学習・再開・画質・速度の受け入れも未完である。

H3のcodec clockとpacked segmentを既存sampler・train_stepへ接続した。
時間座標はpixel_frame_v1で保存し、独立frame codecはj、causal codecはj*temporal_scale、
H3 codecは既存の非均等chunk offsetを共通のpixel frame時間軸（5/3 rotary units/frame）へ写す。
参照動画のclock spanとlast/integer anchorは交換先codecのpixel frame数で求め、音声は既存の
40 latent/sの時計を維持する。H3 codecを指定した場合も、従来layoutのfloat演算/indicesをbit-exactで保持する。
各reference/anchor/target segmentはframe-majorのsequence rowsを記録し、pinで並べ替えられた
video_indicesの逆写像からbridge rowsを求める。これによりtemporal/spatial pinでも3x3の隣接関係を保つ。
sampler/train_stepの共通forward kwargsはcodec/clock契約とsegmentの完全被覆を検査し、
不一致をscheduler変更前に拒否する。U-net identityにもclock policyを含む。
training layout cacheは交換先codec契約で分離し、音声なしbatchの長さはtarget codecから逆算する。
小型実H3 samplerのdense/U-net×独立/causal/H3 clock、参照・video/audio pin保持、実train_stepの
勾配とcache契約、従来layout/inpaint/training回帰303件・14subtestがCPUで通過した。
変更PythonのcompileとCUDAを抑止した実importを確認した。外部画像・動画・音声は使っていない。
検証は校正済みbridgeを小型DiTへ直接installした経路であり、公開model loader/Full training ownerの
受け入れを代替しない。生成canvasからtarget shapeを選ぶbackend、clip encode/decodeとcache namespace、
校正owner、Full adapter/offload・公開gate、公式33B全重みの学習/画質/速度検証は残る。
native artifact復元は上記の後続段階で確認した。

H3のtarget-native video IO境界を`minimax_h3/video_alignment.py`へ実装した。
公式のC-outerな1x2x2 patchをunpackし、各target/reference segment内だけで3x3 bridgeを適用して
同じ格子にrepackする。元のtoken格子へは戻さない。H3のtimestepはclean fractionであるため入力は
W*x+alpha*b、x0-minus-epsilonの出力velocityはW*v+bとする。audio/text列とその入出力層は変換しない。
audio出力は共有AV attentionの影響を受けるので、元モデルとの波形同一性を保証するものではない。
内部width=max(oldC,newC)へ共通resizeを使用し、既存層の重みと追加チャネルの学習可能性を保つ。
codecの空間/時間/正規化契約をU-net identityへ含め、既存topologyを新しい内部widthで再構築する。
segmentの完全被覆、packed modality indices、時刻、構造identityを検査し、runtime controllerを
設置済みの場合はParameterを交換する前に拒否する。
小型実H3 DiTのFP32/BF16（公式loaderと同じFP32保持層）で、独立conv参照とのvideo/audio出力一致、
追加チャネルの勾配、checkpointingの出力/勾配一致、segment順序変更、codec identity改変拒否を確認した。
関連H3 packed/U-net/codec・共通video・LTX境界のCPU回帰86件・14subtestが通過した。
これは入出力境界の実装であり、公開training/generation入口への完成した配線ではない。
時刻/segmentのsampler・train_step接続は上記の後続段階で確認した。clip/cache、校正owner、
Full adapter/offload、artifact復元が残るため、H3の公開swap gateは未解除。
公式33B全重みの学習/画質/速度検証も未完である。
変更PythonのcompileとCUDAを抑止した実importを確認した。外部画像・動画・音声は使っていない。

H3のnative video codecを共通resolverと正規化facadeへ接続した。nominal temporal stride=4だけでは
frame数を決定できず、policyはminimax_h3_chunks_v1、1枚または17n+5→5n+2（n>=1）とする。
encoderの22→7・39→12とdecodeの逆写像、1枚経路を小型の実H3 VAE・合成RGBで確認した。
pixel側は共通[-1,1] RGBと公式ImageNet mean/stdを相互変換し、latent側はper-channelを一度だけ適用する。
動画facadeと独立静止画facadeの双方をFP32/BF16で検証した。異なるchunk設定、rank/stride/正規化の
矛盾は拒否する。resolverはencoder/decoder/quant convのheaderとconfigを照合し、vendor codecを復元する。
latent identityにはchunk geometry・pixel policy version・encoder padding/norm設定を含め、selectorは
単なる4x temporalではなくframe規則を表示する。関連codec/frame/video回帰51件が通過した。
復元後のmaterialized configから同じlatent hashを再現する確認と、既存source resolver回帰31件も通過した。
変更Pythonのcompile・CUDAを抑止した実importを確認した。候補のdomain/frame_policy型と表示を静的確認し、
ownerによるfrontend build/type-checkは未実施。ユーザー画像・動画・音声は使っていない。
これはH3のFull FT・target-native packed DiT・samplerを完成させる変更ではなく、公開swap gateも未解除。
次に2x2 patchのvideo IO境界、非均等の時刻座標、音声を保持したpacked layout、clip/cacheのtarget長、
Full adapter/CPU offload、artifact復元・U-net identityを接続する。公式33B全重みの学習/画質検証は未完。

ACEの新規VAE swapをexperimentalなFull FT機能として公開した。API/YAML preflightは
auto/paired_temporal、train_unet=true、target codec同梱、校正件数2〜256を要求し、handlerは
48kHz stereo Oobleck・identity正規化・aligned hopだけを許可する。量子化backboneは学習ownerで拒否する。
autoのSSOTは変更せず、音声だけ3タップpaired_temporalへ解決する。画像/videoで明示temporalは拒否する。
source一覧はOobleck directoryとACE同梱artifactをheader/configだけで抽出し、画像codecはACE候補として
拒否する。UIは音声校正件数・同梱/DiT要件・temporal選択を表示し、画像用crop解像度は表示しない。
既存API保存・YAML生成のfield経路を保持し、初回のdataset校正と復元済みbridgeの再利用へ接続した。
compile・CUDAを抑止した実import、公開候補一覧・preflight・実codec校正と画像swap回帰70件が通過した。
frontendは型・値保持・architecture切替・候補fetchの取消/失敗を静的確認し、owner buildは未実施。
公式全重みの学習/optimizer再開・音質・GPU速度は未検証であり、experimental advisoryに明示する。
API経由restart後のhealth・実OpenAPI enum・Full限定advisory/LoRA系拒否を確認した。
現在の実scanはregistry 5・standalone 8・抽出25候補で、ACEへ互換な交換先codecは0件だった。
既存Ming Layerモデルはrestart後も同じsourceで復元され、run設定は変更していない。

校正済みACE artifactの正式generation loaderを接続した。保存時のdtypeで元codec identityを
照合し、無音/reference用source codecとdecode用target codecを別componentとしてCPUで保持する。
共通latent identityにはtarget C・hop・identity正規化を渡し、ModelInfoの既存VAE表示へ接続した。
共通source resolverもACEの専用bundle宣言を読み、model:抽出と宣言済みlatent IOの復元に対応する。
検査ではcodecを確保せず、geometryの矛盾を拒否し、実weight読込時はtarget hashも照合する。
小型実モデルの正式generation loaderからsampler/decodeまでのCPU検証であり、外部TE/tokenizer・
source file配置はfixtureである。公式重みの音質・GPU速度・全parameter学習再開は未検証。
新規ACE swapの公開API gateは残し、preflight・初期化mode・音声校正UIの配線を続ける。
変更Pythonのcompile・CUDAを抑止した実importと、source resolver・学習・generation backendの
CPU回帰61件が通過した。ModelInfo型と既存VAE表示を静的確認し、owner build/type-checkは未実施。
以下は各段階の検証履歴であり、後続段階で解消した未接続事項を含む。

新規ACE swapの時間位置方針はsource_hop_v1とした。RoPEのtarget token位置jを
j×target_hop/source_hopへ写し、局所attentionの元window幅を実時間で保持する。dense経路は
window×source_hop//target_hop、U-net経路は補正済み座標の距離でwindowを判定し、粗い層では
座標を平均する。padding tailも補正後の間隔を使う。codec bundle v2はposition_policyを明示し、
decoder/U-netの構造identityに時間契約を含む。既存v1 artifactはtarget_index_v1として復元し、
再保存しても以前の位置解釈を維持する。方針とdecoder configの不一致はモデル確保前に拒否する。
小型実decoderの整数/非整数hop・dense/U-net・局所mask・RoPE座標、v1復元/再保存、改変拒否の
CPUテスト6件と、関連boundary/artifact/sampler/backend/native回帰38件・20subtestが通過した。
FlashAttentionの実GPU確認と公式重みの音質・速度検証は未完である。

ACE generation backendの無音/reference encodeは元codec、生成latent decodeは交換先codecへ分離した。
source codecの失敗時も配置を復元する。text・cover・repaint・outpaintの元時間系列/保持区間を維持し、
samplerのU-net preflightはtarget frame数を使う。target-hop paddingの余剰はpeak正規化前にcropする。
outpaintは保持区間に元waveformをsample-exactで戻し、repaintは既存の10ms crossfade仕様を保つ。
pipelineの構造表示は元conditioning configでなく拡張decoder identityを使う。小型実ACE/Oobleckの
非整数hop比・U-netでbackend検証6件、既存native/U-net回帰13件・20subtestが通過した。
外部TE/tokenizer・sourceファイル配置はfixtureであり、公式weight load/GPUの証明ではない。
正式loaderのgeneration gateは後続のcodec identity・component配線で解除した。

ACE native samplerのnoisy state、cover初期混合、retake、repaint clean/mask、decoder attention maskを
target codecの時間系列へ接続した。RVQ/tokenize/LM hintsの入力は元codecの系列を保持する。
U-netのgeneration preflightにはtarget frame数を渡し、repaint crossfade幅はhop比で実時間を保持する。
cover→非cover切替の無音条件は短いassetを元系列長までtileする。小型実ACEによるEuler/Heun/SDE・
cover/repaint・U-net・追加/削減channelのCPU検証5件と、既存native/U-net/boundary回帰21件・20subtestが
通過した。clean projectionとmask変換は独立conv/interpolation参照でも確認した。
ここではgenerator backendの元codec staging、時間位置表現、decode/時間crop、公開gateは未接続である。
公式重みの品質・速度・学習再開の受け入れ検証も未完であり、sampler単体の成功では代替しない。

ACEの学習component入口から新規Oobleck交換をsetupし、optimizer構築前にdecoder境界を配置する。
autoは3タップpaired_temporalであり、RVQ/timbreは元codecの無音・条件を使う。校正は既存の
timbre_fix_frameまでの音声窓をlibsndfileで部分読込し、全ファイルをRAMに展開しない。
元/先codecは順番に配置し、共有residency ownerでDiT・optimizer・TEを退避する。二回の読込の
waveform hashが異なれば拒否し、校正元codec identityは成功時に記録する。停止/失敗後は未校正の
pendingを保持し、再試行できる。target hopへの最小padding、進捗通知、元codecの解放も接続した。
復元済みcodecの学習identityとwiringを回復する。元と異なるcodecへの再交換はfresh baseを必要とする。
合成音声・小型実ACE/Oobleckで新規校正・U-net併用・保存復元・学習勾配・読込上限・停止再試行を
7件、既存の学習/復元回帰12件で確認した。公開API gateと生成ownerは引き続き未開放であり、
sampler全分岐・時間位置表現・公式全重みでの音質/速度/optimizer再開は未完である。

共通source resolverはAutoencoderOobleckのconfigと実weight headerを照合し、rank3・identity正規化・
sample rate・waveform channels・hop長を返す。画像のpixel channelsとは分離し、selectorも音声の
sample/frame単位で表示する。source latent identityには音声geometryを含める。小型実codecの
保存/読込・encode/decode一致、誤宣言拒否、allocationなしのinspection、画像resolver回帰を含む
CPUテスト39件が通過した。新規音声swapの校正入口と公開gateはまだ接続完了ではない。

音声swapの共通基盤を`components/audio_latent_adapter.py`へ追加した。これはまだACE-Stepの
公開swapを開放する変更ではない。音声codecはBCT、sample rate、waveform channels、hop length、
frame-count policyを画像/video契約から分離する。Oobleckの偶数strideでhopの整数倍の入力だけを
受け付け、異なるsample rate・mono/stereo間の暗黙変換、未知のframe規則を拒否する。
3タップ時間境界のpaired calibrationはteacherだけをtarget系列長へ補間する。runtimeの系列長を
維持し、内部幅max(oldC,newC)、追加channelのidentity初期値・勾配、flowのstate/velocity biasを保持する。
geometry/versionと校正状態はtensorとしてsafetensorsへ保存でき、hopの異なる状態への復元は拒否する。
合成潜在と小型の実OobleckによるCPUテスト6件、py_compileとCUDAを抑止した実importが通過した。
これは音質・実重み学習・ACE sampler・U-netとの併用の受け入れ検証ではない。

ACE-Stepの残配線は、(1) raw codec identity/resolver・保存bundle、(2) target codecでの無音と
batch latent encode、(3) decoderのnoisy/source/chunk-mask入出力境界、(4) generationとtraining共通の
conditioning境界、(5) U-netのgeometry再構成・optimizer resume・API/UIである。
RVQ・timbre encoder・LM hintsは元のacoustic domain/time rateを使うため、decoder幅の拡張と同時に
変更してはならない。既存のcover/reference条件は元codec側で生成し、conditioning側だけtarget gridへ
移す設計を検証する。凍結RVQの再学習が必須とはまだ確定していない。無条件のchunk maskへaffine biasを
加えてもならない。既存native経路の同値性と条件付き生成を確認するまで公開gateは維持する。

ACE native decoder/prepare_conditionへoptionalな音声boundaryを追加した。
`acestep/vae_boundary.py`はnoisy stateをsigma付きで、source contextをclean affineとして写し、
velocity出力をtarget Cへ戻す。3群の入力weight（source/mask/noisy）を分けて拡張し、
追加出力channelはゼロ初期値で勾配を受ける。decoder単体のU-net topologyは新しい内部configへ再構成する。
prepare_conditionは元のRVQ/timbre入力を保持し、選択済みcover/LM hintsだけtarget gridへ変換する。
channel-uniform maskだけ対応し、maskはnearestで区間を保持する。audio_codes分岐のquantizer参照も
methodの`tokenize`からmoduleの`tokenizer`へ修正した。
小型実decoderでC増減、U-net併用、独立conv参照、optimizer保存復元を検証した。実prepare_conditionの
分岐は合成encoder/tokenizer stubで検証したため、実RVQの品質の証明ではない。
decoder geometryの矛盾はweight/config変更前に拒否する。
関連CPUテスト26件・20subtest、変更Pythonのpy_compileとCUDAを抑止した実importが通過した。
outer ownerの元acoustic configと拡張decoder configの保存・U-net identityの分離、正式loader/encoder、
trainingのnative条件長とtarget batch長の分離、samplerの各mask長、API/UIは残作業である。
boundaryがない既存forwardには変換を追加しない。公開swap gateもまだ解除していない。

owner/decoderのidentity分離を接続した。`decoder_identity_config`は通常のモデルでは同一configを
要求し、audio alignmentがある場合だけ元ownerのacoustic widthとdecoderのmax widthの差を許す。
他のdepth/attention/patch属性の差は拒否する。installerはownerも受け取り、元RVQ/encoder/configの
重みを維持しながらowner/decoder双方のU-net topologyを同じ新identityへ更新する。
trainingのinherit/configure/resume、generationのtopology確認・grid情報はdecoder identityを参照する。
内部幅が変わる場合は旧source幅のtopologyで再開する要求を拒否し、新identityでは受け付ける。
内部幅が変わらない交換の識別には、別途codec identityをartifact/resume契約へ接続する必要がある。
現在の既存writer/loaderは元owner config一つしか扱えないため、alignedモデルのexportはcodec bundle
形式が接続されるまで明示的に拒否する。これを最終的な対応範囲の制限にはしない。
小型の実ACE ownerで非decoder重み・元configの完全保持、U-netの更新、再開判定、保存拒否時の
成果物未作成を検証した。関連CPUテスト31件・26subtestとpy_compile・実importが通過した。
交換codecとdecoder configのartifact保存復元・正式学習/生成・API/UI・実重み検証は引き続き未完。

`acestep/audio_artifact.py`で単一Full safetensorsの同梱保存復元を追加した。
`net.`は元owner・拡張decoder・校正境界、`vae.`はraw target Oobleckとし、target codecをDiTの
registered childにしない。元owner configとdecoder config、source/target contract、source codecの
config/weight hash/保存dtype、target codec config/hashを別々に保存する。対応形式は現時点では
Oobleck同士・同sample rate/同waveform channels・aligned_hop_v1であり、音声形式の追加は残作業。
header preflightでbridgeのshape・version/geometry tensor・校正flag・decoder IO shape・codec有無を
検査し、weightロード後にtarget codec hashを照合する。元codecのidentity照合関数も追加した。
Full writerはcodecの契約を先に検証し、失敗時には大型DiTのCPUコピーを始めない。
保存時のsource codecまたは復元済みsource identityが必須。新規校正では、校正に使った実codec identityを
保持する処理への接続がまだ必要である。
`_build_dit`は元conditioning configでownerを作り、decoder boundaryを復元してからstrict loadする。
非decoder・bridge・codecの全tensorが保存前と一致し、target encode/decodeも一致することを小型実モデルで
確認した。forwardの比較はloaderが選ぶSDPAとfixture eagerのFP32丸め差を許容する。
再保存・C増減・U-net併用、孤立bridge・codec欠損・未校正・geometry改変・codec weight改変の拒否を検証した。
target音声contractをdecoderの構造identityに含め、同じ内部Cでもhop変更を区別する。
構造inspectionはtarget sample_rate/hop_lengthのframe rateを返す。OpenAPI/フロント既存number型と
integer preview frame計算を静的確認した。所有者によるfrontend build/type-checkは未実施。
CPUテスト37件・26subtest、変更Pythonのpy_compile・CUDAを抑止した実importが通過した。
共通component loaderはtarget/source codecのstagingが接続されるまでaligned artifactの生成/学習ロードを
明示的に拒否する。DiT単体の保存復元が通っても、公開生成・学習・音質・公式全重みの受け入れ完了とはしない。

復元済みartifactの**学習owner**へcodecのstagingを接続した。内部の`for_training=True`でtarget codecを
latent encodingへ、保存dtypeで照合した元codecを無音/RVQ条件の初期作成へ渡す。無音のframe数は
元conditioning configのtimbre_fix_frameを使う。作成後は元codecのCPU参照も解放し、identityだけで再保存する。
aligned Full adapterはRVQ・condition encoder/detokenizer・null embeddingを凍結し、decoder/bridgeを学習する。
元の未交換モデルのFull adapterは変更しない。
latentはtarget hopまでの最小zero-tail paddingでencodeし、元/先hopの最小公倍数には拡張しない。
後者は非整数hop比で短い音声のtoken数を余分に増やすため不採用とした。target frame数をprepare_conditionへ
明示し、RVQにはその時間範囲を覆うceilの元frame数、decoderにはtarget frame数を渡す。
末尾の時間範囲差は元hop未満で、conditioningのteacher補間は近似である。音質回復を保証しない。
target codec geometryとencoding padding policyをlive VAE hashへ加え、未交換/別padding cacheと分離する。
同target codecで元codecのhopだけが違う場合は、同じtarget latent cacheを再利用できる。
小型実Oobleck/ACEでC減少・C増加＋U-net、非整数hop比、無音条件の元codec一致、target最小padding、
実RVQ/condition encoder/train_step、有限loss・decoder/bridge勾配・optimizer更新をCPU検証した。
codec読込と外部TE/tokenizerはfixtureを使用しており、公式ファイルや正式run起動の受け入れ検証ではない。
元codecの改変はTE読込前に拒否する。source解放・RVQ凍結後の保存も通過した。
最終の学習/境界/共有cacheテスト32件とpy_compile・CUDAを抑止した実importが通過した。
既存の共有cache fixtureは現在のQwen flagが欠けていたため補完し、回帰18件も通過した。
生成ownerは引き続き拒否する。新規swapの実waveform校正入口、sampler全分岐、公開API/UI、
公式重みの学習/optimizer再開/音質・速度測定はまだ未完である。

LTX-2.3の動画target-native境界を追加し、Full fine-tuneの公開VAE swap設定をexperimentalとして配線した。
unquantized DiT・train_unet=true・paired_spatial・bundled RGB codecを必須とし、LoRA系は拒否する。
API preflightは新規交換の保存不能設定と、復元済み交換codecのbundling無効もモデルロード前に拒否する。
`video_latent_adapter.py`はRGBクリップの時間圧縮契約を明示し、causal first-frameと独立frameを区別する。
5D codecはクリップ全体を一度にencode/decodeし、4D codecだけB×Tへ展開する。宣言したチャネル数、
空間・時間の圧縮率と実codecの返却shapeが違えば拒否する。正規化はcodec内で一度だけ行う。
校正時だけteacher格子を交換先へ補間し、causal first-frameは後続frameとは分けて保持する。
この時間補間は校正近似であり、時間方向の画質回復を保証するものではない。
LTXの内部wrapperはvideo入出力だけを3×3 bridgeへ通す。実token数は交換先の格子のまま保持し、
audio branchのチャネル・RoPE・token数を変更しない。video stateのbias係数には実timestepを使い、
prompt modulation用sigmaとは分離する。global/per-token timestepの双方を扱う。
内部幅max(oldC,newC)、交換先RoPE縮小率、外部target Cを分離し、U-netのidentityを新しい内部configで再構成する。
小型の実native AVモデルでチャネル増減、U-net併用、forwardの独立参照との一致、bridge/追加チャネルの勾配、
optimizer更新をCPU検証した。既存native LTX経路は変更しない。
codec/bridgeの単体Full checkpoint同梱・ロードも接続した。交換前config、外部codec geometryと時間圧縮policy、
codec identity、raw codec configを保存する。companion rootは交換前configと照合する。
単一/分割保存はindex/shard間の宣言・codec metadata・tensor所有者とbridge shapeをheader段階で検証し、
宣言のないbridge、codec欠損、不一致のgeometry/identityを拒否する。復元したcodecはfrozenとし、再保存で
正規化facadeのidentity scalingをraw codec configへ書き戻さない。
共通VAE resolverはwrapped Conv3dの重み名と、bufferに保持したper-channel統計も認識する。
小型の実LTX VAE（時間圧縮2x）と画像VAE（独立frame）で、チャネル増減・U-net併用のFull保存復元、
codec encode/decode、optimizer状態のファイル再読込後の継続、再保存をCPU検証した。
全保存tensorは完全一致、forwardとoptimizer継続はFP32誤差範囲で一致する。
生成companion読み込みは外部componentのfrom_pretrainedだけfixtureに置き換え、実LTX2Pipeline constructorで
交換先のspatial/temporal compression ratioとVAE facadeを確認した。これは公式全pipeline生成の証拠ではない。
学習loaderから共通VAE交換処理、handlerの校正hook、交換先に追従する空間・時間wiringを接続した。
新規交換時だけ校正し、復元済みbridgeは再校正しない。校正中は共通residency経路でモデル・optimizerを退避し、
text encoder/connectorsもCPUへ置く。teacherとtargetを交互にGPUへ置き、中断時はpendingを保持して再試行する。
校正clipは両codecでencode可能な長さを使う。未知の5D codecの時間規則は推測せず、LTX/Qwenのcausal first-frameと
4Dの独立frameに限定する。学習dummy audioの長さとサンプル寸法・frame数は交換先の圧縮率を使う。
小型nativeモデルで、loaderからの交換・freeze、静止画/合成clip校正、進捗・中断再試行、
U-net併用の実train_stepとbridge勾配、チャネル減少時の共通検証、wrapper維持をCPU検証した。
共通TemporalSpecを使う動画bucketから、実decode・codec encode・disk cache再利用まで合成動画で検証した。
交換動画codecのcache identityは重み・正規化に加えcodecの空間/時間圧縮率とframe規則を含む。
復元後の同一contractは同じcacheへ到達し、別contractは別namespaceへ分離する。native cache hashは維持する。
UIは時間圧縮率・入力チャネルと、LTXの校正画像/clip・bundling必須条件を表示する。
新規VAE選択時のbundling defaultはSSOT mapの_swappedから取得し、保存済みconfig復元時には適用しない。
残作業はbatch境界resumeの公式全重み受入、公式全重みの学習・生成・画質・速度検証。
量子化exportのdiffusers-layout directoryにもcodec・bridge・U-net宣言を同梱して復元する。
component内にcodec tensorを保持するSushiUI契約であり、素のdiffusersによる直接読込を意味しない。
copied config.jsonは保存された交換前または交換後configと照合し、第三のgeometryはtensor読込前に拒否する。
sourceが単体Full checkpointでもcompanion参照からpackageの兄弟componentを解決する。
小型nativeモデルで量子化コード・bridge/codec tensorの完全一致、U-netあり/なし、単一/分割保存、
forwardとcodec encodeをCPU検証した。公式全pipeline生成と通常Full checkpointのdirectory package化は別途受入が必要。
復元したLTX codec identityは共通モデル情報へ渡し、既存の交換VAE表示・LoRA互換性判定に接続する。
component型モデルの共通identity foldには実codecも渡し、normalized frame/video codecの空間・時間strideと
identity normalizationを生成wiringへ反映する。native checkpointのcache識別子や宣言は追加しない。
全アーキテクチャ対応完了を意味しない。
既存LTX単体Full checkpoint readerは現在実装済みであり、§11 P6の「readerがない」という記述は当時の状態。

Chimeraのlinear-state境界（v1、v2 direct velocity、v2 residual）の内部基盤を追加した。
`x_t=alpha(t)*x0+sigma(t)*noise`では入側biasを`alpha(t)`、出側velocityのbiasを
`alpha'(t)`で掛ける。v2 cubic scheduleでは固定±1のflow境界を流用しない。
residualは元のmean/moment契約でvelocityへ復元し、出側map後に交換先のanalytic driftを
引いて戻す。3×3境界・チャネル変更・独立frameで、trajectoryの有限差分との一致と勾配を確認した。
学習のlinear-state forwardと、生成のCFGなし・逐次CFG・一括CFGを共通境界に接続した。
小型の実UNetでチャネル増減、両bridgeへの勾配、optimizer更新、非交換時の完全一致をCPU検証した。
v2 residual交換には保存されたsource予測契約が必要で、欠損時は拒否する。
校正hookは小型native VAEの8x→16x、4→2/6チャネルで接続した。交換元のmean/momentを保持し、
交換先のposterior sampleを同じencodeから専用乱数で抽選して、位置数で重み付けしたFP64統計を集計する。
fit用の一時kernel初期化も学習乱数を進めない。校正中断後の再試行と、完了後の再校正なしをCPU検証した。
Full adapterの保存・native loaderの復元も接続した。生codec重み/config、空間bridge、交換元/交換先の
予測契約と校正統計を同梱し、manifest/config/重みメタデータの不一致はheader段階で拒否する。
小型実UNetとVAEで単一/分割保存、チャネル増減、optimizerファイル再読込後の更新一致、
runtime dtype変更後もfrozen codecを保持した再保存、config既定値で統計を上書きしない再開をCPU検証した。
校正・保存・既存学習・v1〜v4 flow回帰106件が通過した。これは公式全重みの学習・画質検証ではない。
またCPU donor構築でCUDA乱数を初期化しないよう修正し、linear-stateのdonor転写では設計通り出力層を保持する。
復元済みの小型実UNetとVAEで、交換先16x格子のtxt2img・img2img・decodeを接続した。
外部2/6チャネル、内部max幅、128×192→8×12格子、SDXL time IDsの実pixel寸法を確認した。
編集backendのmaskも実encode結果の格子を使う。native UNetのdownsample段数を含むpixel alignmentを検証し、
3軸RoPEのhead幅を8の倍数へ厳密化した（軸幅は1/2,1/4,1/4で、それぞれ偶数が必要）。
v3 polarも物理stateから入側mapを適用し、source direction/radiusでnative headを評価する共通境界へ接続した。
sourceのmean drift・radial・tangentを出側map後にtarget radial/tangentへ分解する。
校正はsourceのpolar設定を保持し、target mean/momentだけ更新する。target-native格子のまま学習・CFG生成し、
radial headをbridgeより先に復元してoptimizerのparameter順も保存前とそろえる。
小型実UNet/VAEのチャネル増減、BF16境界、保存復元・optimizer継続をCPUで検証した。
v4境界は時間方向のdriftとdestruction-coordinate方向のtangentを別々に保持する。
`d'(t)=0`の端点でdriftを`d'(t)`で割る変換は禁止する。Cartesian velocityとの一致は独立したFP64式で検証した。
境界・校正・artifact・既存学習およびv2/v3/v4回帰の一括検証は134件通過した。
v4も校正・学習・生成・保存復元へ接続した。lossは従来のper-d接線MSEとradial MSEに、
境界のper-t接線driftのゼロ目標MSEを加える。target polar pathにはこの追加driftがないため、
端点でも座標接線の学習信号を失わず、変換が加える時間方向成分を学習できる。
積分は`delta_d*tangent + delta_t*drift`を球面上の変位として使う。CFGは両接線成分をガイドし、
global normは連結した両成分に共通係数を適用する。radialはpositive条件で固定する。
debug clean推定も両成分を含む局所球面外挿にした（画質保証ではない）。
v4 artifactはloss/integrator/drift単位の追加契約をmanifest/config/重みメタデータへ保存し、
欠損や不一致はtensorロード前に拒否する。v2 aligned再開は保存統計を使い、native 4ch校正設定で再検証しない。
公開API/UIはexperimentalとして解放した。Full FTのunet/joint stage、paired_spatial、RGB codec同梱が必須。
UIの既定値はSSOTのChimera bundle=trueを使い、編集時の明示値を保持する。frontendは型・API契約・
state復元・候補選択/取消・error経路を静的レビューした。ownerのbuild/type-checkは未実施。
新規画像は合成データのみ。公式全重みの学習・画質・速度検証は未了。
v3/v4 polarではtarget directionとradiusからcentered stateを作り、入側map後にsourceの
direction/radiusを再計算する。source tangent/radial出力をfull velocityへ復元し、出側map後に
target tangent/radialへ分解する必要がある。v4のdestruction-coordinate微分も変換に含める。
sourceとtargetのmean/momentを別々に保存し、target統計でsource headを解釈してはならない。

Ideogram4にはplain dual-DiT Full FTの内部基盤を追加した。条件付きと任意の無条件DiTを
学習対象にし、TE/VAEは固定する。非学習の無条件DiTはCPUに保持し、推論に必要な双方を保存する。
実native小型DiTのoptimizer更新・両branch復元、量子化branchの事前拒否、adapter dispatchをCPUで検証した。
公開Full FTはnative adapterへ接続した。量子化された学習対象branchはadapterが事前拒否する。
VAE交換はexperimentalとしてAPI/UIから設定でき、両branchを学習する
`ideogram4_train_uncond=true`をpreflightで必須とする。autoはpaired_spatialを選ぶ。
Ideogramのtarget-native境界も追加した。元のpackingは`(patch_h,patch_w,C)`なので、
共有packed bridgeとsource BatchNorm校正にinner順序を明示する。モデル時刻`t=1-sigma`の
入力biasと`x0_minus_eps`の出力biasを別々に適用し、text prefixを画像bridgeへ入れない。
双DiTの学習済みIOはinner順序で拡張し、U-net接続とnative identityを保持する。
FP32/BF16、チャネル増減、2段U-net併用、追加チャネル勾配を合成CPUモデルで確認した。
共有正規化とKrea packed bridgeの回帰も通過した。
内部swapは共有校正へ接続した。新規交換はFull FTと無条件DiTの学習も要求し、双方の
IOと独立bridgeを拡張する。校正中は無条件DiTの各parameter/bufferとoptimizer stateも
退避し、元のdevice配置へ戻す。校正初期値だけを両bridgeへ反映し、以後の重みは独立に保持する。
Full exportはnative codecとalignment宣言を保存し、公開loaderは両bridgeを厳密復元する。
native codecの正規化を二重適用せず、元のVAE格子へ戻さない。復元済みbridgeは再校正しない。
実クラスの小型Flux2 VAE（2ch/8x）→AutoencoderKL（4ch/16x）、合成画像による校正、
単一・分割保存、公開loader、encode/decode、DiT forward、再開非初期化を確認した。
TE/tokenizer companionのみmockし、codec/body/bridgeの読込は実経路を使用した。
宣言・bridge重み欠落と両branch宣言不一致の拒否、既存U-net保存復元を含む12件が通過した。
generation backendの解像度・noise幅は交換先codecの格子に従う。内部の周期サンプルも
text encoding→dual-DiT→VAE decodeの順に配置し、optimizerと勾配をCPUへ退避してから実行する。
成功・停止時には元のdevice配置とtraining modeを復元し、samplerは学習schedulerのコピーを使う。
小型nativeモデルでFP32/BF16の生成、seed再現、進捗通知、状態復元を検証した。
mutable block swap付きの両DiTサンプルも小型nativeモデル・BF16でGPU検証した。
転送スロットはencoding/decode時に解放し、denoiseで再確保する。CPU masterのviewと
学習hookを保ち、常駐経路と同一画像、停止後の状態復元、以降の逆伝搬・更新が通過した。
周期サンプルはexperimentalとして公開した。FP8/NF4とFP32 LoRA混在も小型native GPUで
生成・seed再現・停止復元を確認した。NF4の登録外quant_stateを含め、元のdeviceへ復元する。
公式全重みの学習・画質・throughput受け入れはまだ未了。
内部sample経路はNAG、negative/reference/condition promptを明示拒否する。

本書のD3（新規チャネルzero）とD5（縮小率固定）は既存共通resize経路の
契約であり、全モデルに共通する最終的な制約ではない。
Mingには、交換先VAEの格子を使う`paired_spatial`、拡張IOと双方向bridge、
独立frameの正規化wrapper、保存復元が追加されている。
`auto`は現在Ming、Qwen-Image 2.1、Z-Image、Krea 2、Lens、Flux2、Anima、SD1.5、SDXL、MiniT2I、SenseNova、Chimera、Ideogram4でpaired_spatial、それ以外は既存zeroへ解決する。
実装と測定範囲は[校正ノート](../experiments/VAE_SWAP_ALIGNMENT.md)を参照。
他バックボーンへのpaired_spatialや縮小率変更は、未配線のものを含む。
SenseNovaにはtarget-native境界の基盤を追加した。generation ViT入力は`alpha=t`、
ConvDecoder出力はx0として共有bridgeを通し、velocityとlossは外部格子で計算する。
refinerも内部チャネル領域でnoisy状態とhead出力を受け取る。
学習済みpatch embedは総和を保つ面積集約、PixelShuffle出力は面積平均で移行し、
generation decoder・理解側tower・noise_scaleを再初期化しない。U-netのregionを維持してIO identityを更新する。
CPU合成検証ではFP32/BF16の入力応答・出力平均、チャネル増減時の学習lossとbridge勾配、
実vendor推論、refiner併用、bridge state復元、U-net identity更新が通過。
既存latent移行とfm_modules勾配の回帰62件を確認し、追加のU-net/refiner回帰も通過した。
変更Pythonのpy_compileと実importはCUDAを初期化せずに通過した。
SenseNovaの共有校正ownerとRGB teacher、bridgeのoptimizer対象、校正済みbridgeを再初期化しない復元を追加した。
Full exportはalignment宣言とnative codecを同梱し、loaderは宣言に従って内部幅と外部チャネル数を分けて検証する。
bridgeの宣言・重み欠落、未校正の保存を拒否する。facadeの正規化を二重適用せず、native codecの状態だけを保存する。
実AutoencoderKLと合成画像による校正→分割Full保存→厳密bridge復元→native codec読込の往復が通過した。
既存Full保存・latent移行を含む93件は通過し、追加統合fixtureのresolver引数と再読込用modelを修正した1件も通過。
SenseNovaの公開autoもpaired_spatialへ切り替えた。Full FTでgeneration fm_modulesを有効にする既存契約を維持する。
7層の実NEOChatModelと実VAEで公開preflight→初期化→校正→単一/sharded保存→公開loader→生成を検証した。
exportの固定42層censusだけをテストで7層へ縮め、model構築・全tensor読込・native forwardはmockしない。
tokenizer companionだけを置き換え、cond prefix KVは実Qwen3 decoderで作成する。
通常DiTには4-D AutoencoderKL、2段U-netには5-D Qwen codecを使い、復元前後の生成一致とbridge勾配を確認した。
候補判定・校正設定のUI・OpenAPI・U-net editor inspectionも外部VAE幅と内部幅の分離へ接続した。
関連CPU回帰122件が通過。frontendは静的確認で、owner build・画面操作は未了。
追加のeditor inspectionを含む31件・12 subtestsも通過し、変更Pythonのpy_compile・実import・OpenAPI解析を確認した。
API再起動後の`/training/vae-sources?arch=sensenova`で、Qwen系64ch/16x/5-D codecを互換候補として確認した。
既存refinerの内部幅拡張も対応した。stemのhead/noisy入力を別々に移し、既存チャネルの出力と学習済みgate・bodyを保持する。
追加stem入力と追加出力はゼロ残差で開始し、両方に勾配が届く。FP32/BF16の合成テスト、
refiner付きnativeモデルの校正→full保存→公開loader復元→推論・逆伝搬、U-net併用を含む36件が通過した。
生成パッチ32→12などの非整数比も対応した。fractional binの重なりを重みとして再配置し、
入力の一定場応答と出力の平均を保持する。従来の整数比移行は同じ計算を維持する。
非整数比の拡大・縮小、FP32/BF16、無効パッチ拒否の7件と、12セルパッチを含むnative統合6件が通過した。
生成パッチは従来どおり正の4の倍数で、U-net併用時はregion倍率を含む格子整合が必要。
公式全重みとoptimizer付きrun再開は未検証。
公式全重みによるSenseNova paired_spatialの学習・画質検証も未了。
MiniT2Iはlatent型のnative入出力境界を追加した。`MiniT2IMMJiTModel`のforwardで
入力を`alpha=t`、出力をx0として変換し、通常DiTとresidual U-netへ同じ境界を適用する。
`pred_velocity`も外部latent上のx0との差から計算するため、CFGと学習の条件付けを維持する。
latent型は共有校正owner、宣言付き単一/sharded loader、native codec同梱export、
生成noise/stride・定期sampleの外部形状、API/UIの候補と校正設定へ接続した。
通常DiTとU-netの内部幅は`max(oldC,newC)`、外部幅と縮小率は交換先codecの宣言を使う。
校正後にregionを保持してnative model identityを再作成し、resumeでは再校正しない。
MiniT2Iの明示的なlegacy zeroはlatent型の4-D/8x交換だけに対応し、pixel型からの移行は拒否する。
CPU合成検証はFP32/BF16、チャネル増減、target-native非正方形格子、bias係数、勾配、
実VAE校正、Full保存、学習loader再読込、txt2img/img2img/inpaint、定期sample、
宣言・bridge重み欠落の拒否を含む。frontendの型・設定保持・候補取得・エラー処理は静的確認済み。
関連290件のCPU回帰を確認し、修正箇所24件は再検証で通過。U-netの統合ケースでは
実5-D Qwen系codecも校正・分割保存・学習再読込・定期sampleまで検証した。
変更Pythonのpy_compile・実import（CUDA未初期化）とOpenAPI解析が通過。
API再起動後、`/training/vae-sources?arch=minit2i&base_model_path=scratch:minit2i:b16:sdxl`
でQwen 2.1の64ch/16x/5-D codecを交換候補として選択可能であることを確認した。
公式全重みでの学習・画質・optimizer付きrun再開、ownerによるbuildとUI操作の確認は未了。
RGB pixel型も共有校正ownerへ接続した。共有`RGBPixelCodec`を校正時だけidentity teacherとして使い、
入力patchの重みを面積集約して総和を維持し、出力patchの重み・biasも面積平均する。
patchサイズは元patchの約1/8以上となる最小の約数（16→2、20→4）に変更する。
Transformer本体の重みとcheckpointのnoise_scaleは保持し、実行時に元の格子へ拡大しない。
patch16からpatch2・16x VAEへの移行では、同じ画像寸法のtoken数は1/4になる。
これは格子の計算値であり、実重みの速度・画質の測定結果ではない。
pixel型を含む関連110件のCPU合成検証が通過。FP32/BF16のpatch集約、実4-D/5-D codecの校正、
pixel baseからの公開学習loader、loss逆伝搬、U-net併用、保存復元、生成と定期sampleを確認した。
frontendはpixel型のswap選択時にもlatent encoding設定を表示し、legacy zeroは選択不可とする。
再起動後の候補APIで`base_model_path=scratch:minit2i:b16:none`にもQwen 2.1の
64ch/16x/5-D codecが互換候補として返ることを確認した。
公式全重みでの学習・画質・optimizer付きrun再開は引き続き未検証。
共有実装は`core/models/components/latent_adapter.py`に置く。
`ImageCodecContract`は親モデル名ではなくcodecのチャネル・縮小率・rank・正規化から
宣言を作り、`SpatialSwapPlan`は外部チャネルとバックボーン内部幅を分離する。
Mingは共有の双方向3×3 bridge・校正・独立frame codecを使用する。
Qwenも同じ共有層を使用し、referenceはclean変換、targetはsigma付き変換を行う。
full checkpointはbridgeをtransformer内、交換先VAEを`vae.`に保存し、TEを学習していない
bundleでもcompanionのTEを復元する。明示的な`bundle_vae=false`には復元可能なlocatorが必要。
Qwenのswap初期化はbf16バックボーンから行う。INT8のIOをそのまま拡張する経路は拒否する。
global adapterの入力も同じ内部latent領域へ変換し、拡張時には座標列を保持する。
posteriorの`mode`とgenerator付き`sample`を別々に保持し、RGB decoderには不透明alphaを補う。
拡散状態のbiasはalpha係数、予測biasはepsilon/x0/VP-v/flowの宣言から補正する。
共有化だけでは、他バックボーンの保存復元や生成接続が完了したことにはならない。
Z-ImageはBCHW/RGBの正規化codec facadeと共有の校正・artifact処理を使う。
native推論は`1-t`、batched学習は`t`をbridgeのsigmaとして明示し、既存の時刻埋め込みは維持する。
dense optimizedと2段階U-netの双方に接続し、内部幅は`max(oldC,newC)`、外部格子は交換先のまま。
full checkpointは`component.vae.alignment`に宣言、DiT内にbridge、`vae.`にnative codecを保存する。
再開時は校正を繰り返さず学習済みbridgeを復元する。初回校正はunquantizedの2-1 image patch bankに限定する。
明示的なlegacy zeroは4D/8x交換だけに対応する。
Z-ImageのCPU合成検証はnative/dense/U-netの勾配、実AutoencoderKLの校正・保存復元・再開を含む。
公式全重みのZ-Image swap学習・optimizer再開と本番生成は冒頭の検証記録を参照。
U-netなしの概形回復は確認したが、既定U-net併用の画質と追加学習の回復は未受入。
2026-10-06の関連CPU回帰テスト282件が通過。全変更Pythonのpy_compileとCUDAを抑止した実importも通過した。
API再起動後の`GET /training/vae-sources?arch=zimage`で、Qwen 2.1の64ch/16x codecを
交換候補として選択可能であることを確認した。frontendの型・既定値・保存経路は静的確認済み、
ownerのbuildと画面操作による最終確認は別途必要。
Krea 2は同じ画像codec・初期化・校正driverを使い、双方向bridgeをlatent画像格子で適用してから
nativeのouter-channel 2x2形式へpackする。内部幅は`max(oldC,newC)`、格子は交換先のまま。
時刻はモデルへ渡す実sigmaを使用する。native生成のnoise幅、学習cache・非正方形grid、
定期sample、VAEのrankとnorm、単一/sharded checkpoint復元を交換先codecに合わせる。
nativeの位置IDを生成する際に格子とtensor versionを記録し、未変更ならbridgeでGPU同期せず再利用する。
2段U-netの校正後resizeではregionを維持して新IOのmodel identityを作り直す。
`backend/tests/krea_spatial_swap_test.py`はfp32/bf16・チャネル増減・dense/U-netの勾配、
実causal Qwen-Image VAEからAutoencoderKLへの校正、生成用encode/decode、公開loaderの復元、
学習済みbridgeを再校正しない再開とsharded保存をCPU合成データで検証する。
Kreaの公式全重みによるswap学習・画質・optimizer付きrun再開は未検証。
Lensも共有の画像codec・初期化・校正を使い、VAE側BatchNormとDiT側2x2 packを分離する。
bridgeのsigmaはnativeの`timestep / 1000`で、時刻埋め込み・text streamは維持する。
生成のtxt2img/img2img/inpaint・定期sample・学習cacheの格子は交換先codecから決まる。
U-net IO変更時のidentity更新、単一/sharded checkpointと学習済みbridgeの再開を配線した。
校正時はLensのmxfp4 TEを破棄してCUDA割当を解放し、caption ownerが必要時にreloadする。
`backend/tests/lens_spatial_swap_test.py`はチャネル増減、fp32/bf16、dense/U-net、
合成画像での実BatchNorm VAE校正・公開codec loader・不完全bridge重み拒否を検証する。
公式全重みのLens swap学習・画質・optimizer付きrun再開は未検証。
関連CPU回帰は285件通過後、sharded破損fixtureの数値metadataを修正しLens全10件が通過した。
変更Pythonのpy_compile・実import、frontend型と設定保存経路の静的確認は通過した。owner build・画面確認は未了。
Flux2は画像射影境界のbridgeを実装した。位置IDのT軸でtargetとreferenceを分離し、
targetは実sigma、referenceはclean（KV extractではref_fixed_timestep）で変換する。
native・KV extract/cached・U-net・dense block swapで同じ射影hookを使用する。
hookはEMAコピーと射影moduleの置換に追従し、例外後にforward contextを残さない。
dense wrapperの旧diffusers引数名・single modulationの不正slice・先頭batchだけの時刻適用も修正した。
`backend/tests/flux2_spatial_boundaries_test.py`と関連CPU回帰38件が通過した。
Flux2の初期化/校正、loader/full export、動的stride、UIも接続した。`auto`はpaired_spatialへ解決する。
VAEはnativeの重み・configを保存し、bridgeと拡張IOの内部幅は`max(oldC,newC)`のまま復元する。
保存したnative `out_channels=None`も保持し、チャネル縮小でU-net identityが変わることを防ぐ。
txt2img/img2img/inpaint、reference crop、定期sample、packed cache検査は交換先の格子を使用する。
明示的なlegacy zeroは4D/8xの交換に限定する。
`backend/tests/flux2_spatial_swap_test.py`は、チャネル増減の両方向・dense/U-net・実VAEの校正とencode/decode、
単一/sharded full checkpointの公開loader・再校正しない再開・欠損bridge拒否を合成画像で検証する。
関連CPU回帰は315件通過後、None宣言の修正を含むFlux2復元・U-net16件が通過した。
変更Pythonのpy_compile・CUDAを抑止した実importが通過し、fixture追加後の復元4件も通過した。
API反映後の`GET /training/vae-sources?arch=flux2`はQwen 2.1の64ch/16x/5D codecをcompatibleとして返す。
frontendの型・既定値・設定更新と保存経路は静的確認済み。ownerのbuildと画面確認は未了。
公式全重みでの学習・画質・optimizer付きrun再開は未検証。
2026-10-06の関連CPU回帰テスト338件、変更Pythonのpy_compileとCUDAを抑止した実importが通過した。
再起動後の`GET /training/vae-sources?arch=krea2`でもQwen 2.1の64ch/16x codecが選択可能。
aligned exportはcodec宣言のない復元不能な保存を拒否する。frontendは静的確認済みで、ownerのbuild・画面確認は未了。
親モデル名に依存しないVAE契約・バックボーン契約による全面共通化は、
既存機能の完了宣言とは区別して扱う。

SD1.5/SDXLの共通train_stepには画像bridge境界を追加した。VP入力はschedulerの
`sqrt(alpha_bar)`、flow入力は`1-t`で校正biasを補正する。予測はepsilon、VP v、flow velocity、
x0のそれぞれでbiasの扱いを分け、loss・再構成・debug latentは外部codec空間のままにする。
bridgeの畳み込みも混合精度autocast内で実行し、失敗時には既存REPA hookを除去する。
real tiny U-Netで両モデルの条件付け、チャネル増減、非正方形格子、6種類のnoise/target組合せ、
FP32/BF16 train_stepの逆伝搬を合成CPU検証した。境界とREPA回帰87件、変更Pythonの
py_compile・実importが通過した。公開swap初期化・校正・保存復元・生成schedulerへの配線はまだ未了で、
SD1.5/SDXLのauto設定は既存zeroのまま。公式全重みでの学習・画質検証も未了。
SDの内部初期化driverを共有画像codec・校正へ接続した。U-Net内部幅は`max(oldC,newC)`、
学習入力とlossは交換先の外部チャネル・格子を維持する。SDXL wrapperのteacherは内部native VAEを使用し、
同一codecのno-opでは元のwrapperを保持する。bucketの整合性は交換先縮小率に合わせる。
trainerをrootとする既存SD IO specでも、U-Net内のbridgeを検出して内部幅を照合する。
実AutoencoderKLの合成校正で8x→16x、チャネル増減、非正方形encode/decode、
両モデルの実train_step/backwardと校正完了後のteacher解放を確認した。
境界・初期化・共通swap/resume回帰72件、変更Pythonのpy_compile・実importが通過した。
公開初期化設定・保存復元・生成schedulerへの接続と公式全重み検証は引き続き未了。
SD1.5/SDXL full exportはbridge重みをCompVis変換の対象から分離し、
`model.diffusion_model.vae_latent_bridge.`、alignment宣言、native `unet_config`を保存する。
交換先VAEはfacade内のnative重みを保存し、codec宣言のないaligned保存を拒否する。
aligned保存は共通shard writerを使い、native/legacy保存は従来の単一ファイル形式を維持する。
共有restorerは内部幅・native configを照合してbridgeをstrict復元する。
両モデル/チャネル増減で単一・分割artifactのbridge全重み一致、codec全重み一致と欠損拒否を
合成CPU検証した。境界/保存/REPA回帰92件、最終保存形式変更後のswap/resume回帰72件が通過した。
変更Pythonのpy_compile・実importも通過。
生成用ModelLoaderと学習用SD loaderの単一ファイル経路に、保存済みnative configからの
全U-Net復元を接続した。CompVis名をnative名へ逆対応し、本体・bridgeをstrict loadする。
内部幅と外部codec幅を分離して復元し、同じswap sourceでの再開は再校正しない。
本体欠損・bridge欠損・alignment宣言欠損を拒否する。
共通U-Net component readerは単一・sharded artifactの全重み一致を検証したが、
初回の公開loader検証では外部pipeline/TE構築だけをstubした。
実学習loaderの呼出し、共通swap/resume、REPAを含む回帰110件と、変更Pythonの
py_compile・CUDAを抑止した実importが通過した。
生成のtxt2img/img2img/inpaintは呼出し中だけ共通codec境界hookを設置し、例外時も除去する。
Euler/LMS/Heun/KDPM系はscale_model_input後の正規化sigma、DPM++/UniPCは実sigma列、
DDIM/DDPM/PNDMはalpha累積表から係数を求める。KarrasとKDPM中間stepも使用中の状態を参照する。
予測を外部codec幅へ戻してからCFGとscheduler.stepを行い、交換先格子を維持する。
定期sampleのVAE strideとSDXLのサイズ条件も交換先縮小率へ合わせた。
実tiny U-Net、実AutoencoderKL、合成画像による両モデルの3生成経路・既存12samplerを確認し、
scheduler/REPAを含むCPU回帰210件と変更Pythonのpy_compile・実importが通過した。
flow sigmaの共通境界もCPU検証したが、SDの公開flow sampler選択は追加していない。
aligned exportは凍結したnative CLIPも保存し、両CLIPのconfig、tokenizerのlocatorと
special token・最大長・padding設定、sampling schedulerのconfigを記録する。
生成・学習loaderの分割checkpoint入口も接続した。shard indexと元basenameの参照を解決し、
一時的な巨大ファイルへ再結合せず、実CLIP・tokenizer・schedulerからpipelineを構築する。
単一/分割/basename復元ではU-Net・codec・CLIPの全重み一致、prompt encode、
再校正しない学習再開を合成CPU検証した。欠損CLIP重みや復元情報のないexportは拒否する。
pipeline/TE構築のstubを除いた関連回帰144件と、変更Pythonのpy_compile・実importが通過した。
tokenizerは記録したlocatorへの依存を保持する。native/legacy exportの保存形式は維持する。
SD1.5/SDXLの新規初期化設定をAPI・UIへ公開した。`auto`はpaired_spatialを選び、
候補判定は4D/5D画像codecと8xに対する整数縮小率比を扱う。明示的なlegacy zeroは4D/8xに限定する。
既存宣言から読み戻すmoduleは、共有handlerでも新規初期化方式を適用せずzero互換のresizeを使用する。
学習handlerを再構築しても、bucketの寸法整合性に交換先strideを保持する。
公開初期化からの校正・保存復元・生成と共通swap回帰120件、他モデルの復元回帰64件、
変更Pythonのpy_compile・CUDAを抑止した実importが通過した。
API再起動後の`GET /training/vae-sources?arch=sd15`と`arch=sdxl`は、
Qwen 2.1 original/int8 packageの64ch/16x/5D codecをcompatibleとして返す。
frontendの型、既定値、候補取得のキャンセル・エラー処理、作成/編集/YAML保存経路は静的確認済み。
owner buildと画面確認、公式全重みの学習・画質検証は未了。

Animaのnative forwardにも画像bridge境界を追加した。padding maskを連結する前に
実sigmaで入力を変換し、unpatchify後のflow velocityを外部チャネルへ戻す。
入力・出力とも同じ交換先格子を維持し、denseとU-netで同じ境界を通る。
合成CPUテストはチャネル増減、非正方形格子、バッチ別時刻、mask付きnative対照、
bridgeへの勾配、複数frame拒否を確認した。境界/既存resize39件とAnimaの
U-net・注意機構・REPA回帰51件、変更Pythonのpy_compile・実importが通過した。
Animaの公式全重みでの学習・画質検証は未了。
内部初期化driverは共有の画像codec・校正処理に接続した。native Qwen系5D teacherを
校正時のみ使い、交換先は正規化済みBCHW facadeとして学習encodeへ渡す。
拡張IOはmaskの位置を保持し、U-netのregionsを維持したままnative identityを更新する。
bucketの寸法整合性は交換先縮小率とU-net深度の両方から計算する。
実VAEの合成画像校正では8x→16x、チャネル増減、非正方形encode/decode、
U-netのforward/backwardを確認した。
内部校正を含む境界・U-net・既存resize回帰48件と、変更Pythonのpy_compile・実importが通過した。
Animaのfull exportはbridge宣言・native VAE重みを保存し、大きなcheckpointは共通writerで分割する。
loaderは外部VAEチャネルと内部`max(oldC,newC)`を分けて構築し、codec facadeを復元する。
再開は学習済みbridgeを保持し、同一sourceでの再校正を行わない。
公開component loader（TEの取得のみstub）と単一/sharded DiT loaderで全重み一致を合成CPU検証した。
欠損bridgeとcodec宣言のない保存は拒否する。復元回帰48件、追加の保存拒否を含む境界6件が通過した。
公式全重み・optimizer付きrunの再開と画質評価は未検証。
Anima生成のnoise幅とlatent寸法はbridgeの交換先宣言から求める。
txt2img/img2img/inpaint backend、U-net preflight、定期sampleの寸法計算も動的strideを使用する。
画像codec facadeのencode/decodeはnative側の単一frame形式へ接続し、style referenceも同じ格子になる。
チャネル増減・16x交換でCFG付き3種類のsamplerと画像encode/decodeを合成CPU検証した。
境界・U-net・debug latent回帰18件、変更Pythonのpy_compile・実importが通過した。
Animaの公開swap設定・UIを接続し、autoはpaired_spatialへ解決する。候補は4D/5D画像codecと
8xに対する整数比の縮小率を受け入れる。明示的legacy zeroは5D/8xのみ。
旧checkpointのmodule復元はautoの新規初期化へ入らず、保存済みIOを維持する。
公開preflightからの校正・生成・保存復元と既存swap全関連CPU回帰249件が通過した。
変更Pythonのpy_compile・実importも通過し、frontendの型・既定値・保存経路は静的確認済み。
ownerのbuildと画面操作の最終確認は未了。
API反映後の`GET /training/vae-sources?arch=anima`はQwen 2.1の64ch/16x/5D codecをcompatibleとして返した。

MingのVAE swapとresidual U-net化は併用可能。IO変更時に同じregion宣言から
新native configのtopology identityを再構成する。
`backend/tests/ming_image_01_vae_alignment_test.py`は、U-net有/無の両方で
fp32/bf16 forward/backward、縮小token格子、追加チャネルの勾配を検証する。
`examples/vae_swap_coarse_probe.py`は保存済みU-net DiTを使うGPU probeである。
この証拠は全バックボーンの併用完了や、optimizerを含む全run roundtripの
実機検証を意味しない。
QwenでもVAE swapと2段U-netのforward/backwardをCPUと小型合成モデルのGPUで検証した。
公式全重みのswap学習・画質回復・全run再開のGPU受け入れは未検証。
`backend/tests/latent_adapter_contract_test.py`は親モデル非依存のチャネル増減、
格子縮小、双方向校正、保存復元、posterior抽選、各拡散予測のbiasを合成tensorで検証する。

本書は §11 のフェーズ単位で実装・検証・コミットする
前提で書かれており、各フェーズの受け入れ条件を持つ。既存挙動の記述は全て
`file:line` を付す。引用のない記述は設計上の決定であり、「要検証」と付したものは
実装前に確認が必要な事実主張である。

**実装が設計を上書きした箇所は、本文の該当節を実装後の姿に書き換えてある。**
設計時の想定と実装が食い違った点のうち、後続フェーズの前提になるものは
各節に注記として残す（§5.1 末尾の3点、§8.4 末尾の lens、§10.5 など）。

要求（リポジトリ所有者）:

- 画像生成モデルの学習で、VAE を差し替えてフルFTを行えるようにする
  （SenseNova は pixel モデルなので latent モデルへの移行を含む）。
- 出力チャネル数が変わっても既存重みを完全には reset しない。
- VAE は原則、単一 safetensors なら同梱する。ModelLoader は VAE の有無を確認し、
  チャネル数の整合性を検証する。LoRA（亜種含む）の適用にも整合性チェックを入れる。
- 差し替え VAE の出所として、他のフルモデルに部分的に含まれる VAE も選択可能にする
  （モデル構築時に VAE のみを読む）。
- 学習側（フロント配線、対応 arch だけのドロップダウン表示）と生成側
  （ロード・生成）の両方を設計する。

---

## 0. 決定の一覧

| # | 論点 | 決定 |
|---|---|---|
| D1 | 全体方針 | SDXL 専用機構（`sdxl_vae_type`）を **arch 非依存に一般化**する。arch 別 opt-in の積み上げは採らない。arch ごとに宣言するのは「潜在 I/O の構造」（§5.1 `LatentIOSpec`）だけで、変形・出所解決・同梱・宣言・ゲートは共有層に置く |
| D2 | 対象 arch | 第1波: sd15, sdxl。第2波: zimage, krea2, ltx2。第3波: anima, flux2, lens, minit2i。最終波: sensenova（研究段階）。保留: acestep。対象外: ideogram4, minimax_h3, minimax_music3（§2） |
| D3 | 重み保存 | 重複チャネルは**チャネル軸で部分コピー**（現行 SDXL と同じ方針）。packed Linear は reshape→チャネル軸スライス→reshape（§6）。入力側と出力側の C の折込順序は arch ごとに**別々に**宣言する（anima は入力 outer / 出力 inner、§5.1）。**新規チャネルは入力側・出力側ともゼロ初期化**。現行の fresh Kaiming 初期化は廃止（SDXL も統一）。ゼロ初期化が走るのは**swap 適用時のみ**で、保存済みチェックポイントの再ロード・再開では保存済み重みを保持する（§6.2） |
| D4 | スケール補正 | 重みへのスケール補正は行わない。潜在の正規化（`scaling_factor` / `latents_mean,std` / BN）で入力分散を揃える。正規化は VAE 側が宣言する領域（生 C ch、または 2×2 パック後）で適用し、呼び出し側には常に生の C ch 潜在を見せる（§8.4）。効果は未測定である旨を UI には書かない |
| D5 | 縮小率の変更 | 第1〜3波では**空間/時間縮小率が arch 既定と異なる VAE を拒否**する。例外は SenseNova（pixel 1 → latent への移行が目的そのもの。空間縮小率は任意の値を受理する、D13） |
| D6 | VAE の出所 | 3種: (a) レジストリキー、(b) standalone VAE（単一ファイル / diffusers ディレクトリ）、(c) **他フルモデルからの抽出**。(c) は学習側の選択 API でのみ有効化し、生成側の override 候補列挙は現状のまま（§7） |
| D7 | 同梱 | 差し替え後の VAE は **`vae.` prefix・diffusers キー配置で同梱**（全 arch 共通）。ネイティブ VAE の同梱規約（sd15/sdxl の `first_stage_model.` LDM 配置）は変えない。差し替え run では `bundle_vae` の解決値を True にする。明示 False は `registry:` / `file:` 由来に限り尊重し、解決用の locator を書く。**`model:` 由来の非同梱は保存前（preflight）に拒否**する（§8.7） |
| D8 | 宣言メタデータ | 既存の `component.vae.*` ブロックを拡張して SSoT にする。`sushi.vae_type` / `sushi.in_channels` は SDXL アダプタが引き続き書き、リーダーは `component.vae.*` を優先し `sushi.*` にフォールバック。**第3の表は作らない**。VAE の「ネイティブ性」は **構造互換**（`struct_native`）と **潜在空間の同一性**（`identity_native`）の 2 キーに分ける（§5.2）。表示用の `provenance` と解決用の `locator` も別キー |
| D9 | 生成時の VAE 優先順位 | 現行の「ユーザー override > 宣言 > 埋め込み > arch 既定」を維持。ただし宣言値を正直に伝播させ、`_check_vae_compat` が構造不一致（チャネル・縮小率・ndim）で 400、同構造で hash 不一致の VAE で警告を出すようにする |
| D10 | LoRA 整合 | 書き側: 全 arch のアダプタメタデータに base の潜在 identity（C、family、hash、`struct_native`、`identity_native`）を記録。読み側: チャネル不一致は **hard refusal**（`lora_incompatible`）、同チャネルで VAE hash 不一致は **warning**。メタデータ無しのアダプタは、base が `struct_native="0"` なら **refusal**、`struct_native="1"` かつ `identity_native="0"`（同構造・別 hash の VAE）なら **warning**、`identity_native="1"` なら現状どおり無検査 |
| D11 | swap 済み base への LoRA 学習 | **許可**する（base は自己整合しており、LoRA は Linear のみ学習する）。拒否するのは「swap を要求しつつ method が full でない」場合のみ（現行どおり） |
| D12 | latent cache | **廃止（§8.5 参照）**。namespace に `vae-<family>-<hash8>` トークンを**加算的**に追加。トークンの有無は `identity_native` で決める: `"1"` はトークン無し（既存 namespace を壊さない）、`"0"` は同チャネル・同 family の別 VAE でもトークン付き（hash で分離） |
| D13 | SenseNova | 生成側パッチ（潜在格子上）は **`P = 4` 固定**で `vae_scale_factor` に依らない。`fm_head` の `ps1(2)`/`ps2(2)`/`ps3(k)` の総拡大率 `4k` に対する最小の合法値であり、`conv1`・`ps1`・`ps2`・`dense_embedding` を無傷に保つ。ViT patch-embed カーネル = P/2 = 2、最終 PixelShuffle 係数 k = P/4 = 1、`fm_head.conv2` 出力 = C。1 トークンが覆う画素幅は `4 × vae_scale_factor`（8× → 32px、16× → 64px）で、トークン数は `vae_scale_factor` に比例して伸びる解像度で保存される。**任意の `vae_scale_factor` を受理**する。トークン幅・推奨解像度帯は VAE 選択時と生成時に提示し、黙って変えない。patch-embed は小さい標準偏差の切断正規分布で初期化、`fm_head.conv2` はゼロ初期化。`sensenova_train_fm_modules` を必須値化 |

---

## 1. 前提の訂正

設計の前提として、所有者の認識と現状の差分を先に固定する。

1. **「他モデルに含まれる VAE のみを読む仕組みは既にある」は半分だけ正しい。**
   存在するのは「今ロード中の自分のチェックポイント」から `first_stage_model.*` /
   `vae.*` を抜き出す機構で、6 arch にある（zimage/flux2 `model_loader.py:1293-1304`,
   `1592-1599`, `1743-1760`; lens `lens_loader.py:245-249`; anima `anima_loader.py:591-599`;
   krea2 `krea2/vendor/single_file.py:477-479`; minit2i `minit2i/vendor/single_file.py:133-135`;
   sd/sdxl `model_loader.py:297-334`）。汎用ヘルパも既にある:
   `split_prefixed_state_dict`（`common/single_file_format.py:103-122`、順序付き prefix リスト）、
   `reattach_embedded_weights`（`:337-360`、ゼロ件マッチで例外）。
   存在しないのは「ユーザーが選んだ第三者のフルモデル」から VAE だけ取り出す経路で、
   3箇所で意図的に塞がれている（`component_registry.py:426-439`,
   `generation_overrides.py:362-364`, `pipeline.py:1851-1901`）。§7 で扱う。
2. **MiniT2I は既に latent 対応済み。** `MMJiTConfig.vae_type` が `none`/`sdxl`/`flux1`
   を取り（`minit2i/vendor/mmjit.py:333-338`）、ローダが patch-embed conv の shape から
   自動推定する（`vendor/single_file.py:69-79`）。pixel/latent はチェックポイント単位の
   設定値であり、SenseNova 設計の直接の前例になる。
3. **現行 SDXL 機能は VAE を同梱していない**（`sdxl_adapter.py:374-392`）。理由は
   「SDXL の VAE コンバータが 4ch 構造を前提にしており別 VAE を誤変換する」。§8 で解消する。

---

## 2. アーキテクチャ別の実現可能性と採否

| arch | 潜在 C / 縮小率 | 変形対象（実名） | C の折込 | 判定 | 波 |
|---|---|---|---|---|---|
| sd15 | 4 / 8 | `unet.conv_in Conv2d(4→320)`, `unet.conv_out Conv2d(320→4)` | なし | 可能。`resize_unet_in_out` は arch 非依存で配線が無いだけ | 1 |
| sdxl | 4 / 8 | 同上 | なし | 実装済み（`sd_sdxl_ops.py:177-197`） | 1 |
| zimage | 16 / 8 | `all_x_embedder["2-1"] Linear(p²·f·C→dim)`, `all_final_layer["2-1"].linear Linear(dim→p²·f·C)`（`zimage_transformer.py:463-472`, `:518-530`） | あり、**C が最内** | 可能。4ch/16ch 両対応の前例あり（`model_loader.py:1458-1512`） | 2 |
| krea2 | 16 / 8 → 2×2 pack | `img_in Linear(64→6144)`, `final_layer.linear Linear(6144→64)`（`krea2/vendor/transformer.py:405,431-436,465`） | あり、C が最外（`krea2_pipeline_ops.py:140-147`） | 可能。per-channel `latents_mean/std` と `z_dim` を消費側が読む（`krea2_pipeline_ops.py:193-197`） | 2 |
| ltx2 | 128 / 空間32・時間8 | `proj_in Linear(128→inner)`, `proj_out Linear(inner→128)`, `audio_proj_in/out`（diffusers `transformer_ltx2.py:1110-1126,1155-1162,1313-1317`） | なし（`patch_size=1`） | 可能。置換 VAE は video VAE 必須、`17n+5` フレーム算術は時間比率固定 | 2 |
| anima | 16 / 8 | `x_embedder.proj[1] Linear((C+1)·p²·t→2048, bias=False)`, `final_layer.linear Linear(2048→p²·t·C, bias=False)`（`anima_models.py:480-491,507-513,1152-1157`） | あり、**入力側は C が最外、出力側は C が最内**（`anima_models.py:485-489`, `:1208-1212`）、**入力側のみ +1（padding mask）** | 可能・要注意。学習可能 `pos_embedder` が `max_img_h//patch_spatial` でサイズ決定（`:1160-1170`）⇒ 縮小率変更は不可（D5 で拒否） | 3 |
| flux2 | 32 / 8 → 2×2 pack | `x_embedder Linear(128→inner, bias=False)`, `proj_out Linear(inner→128, bias=False)` | あり、C が最外（入出力とも、`base_trainer.py:10482-10497`） | 可能・要注意。trainer が **2×2 パック後の 128ch** に `vae.bn.running_mean/var` を直読で適用（`flux2_ops.py:366-373`）。正規化領域は §8.4 | 3 |
| lens | 32 / 8 → 2×2 pack | `img_in Linear(128→inner)`, `proj_out Linear(inner→128, bias=True)`（`lens/vendor/transformer.py:426-451,533`） | あり、C が最外（入出力とも、`lens_pipeline_ops.py:283-296`） | 可能・要注意。同じく `_patchify` → `_bn_normalize` の順で VAE 内部 BN をパック後に適用（`lens_pipeline_ops.py:283-300`） | 3 |
| minit2i | 3 / 4 / 16 | `img_embedder.proj1 Conv2d(C,128,k=P,s=P,bias=False)`, `final_layer.linear Linear(hidden→P²·C)`（`mmjit.py:104-109,278-284`） | 入力側は conv（折込なし）、出力側は packed で C が最内（`mmjit.py:371-377`） | 実装済み（config 値）。差し替え＝`vae_type` 変更＋変形として同機構に乗せる | 3 |
| sensenova | pixel、VAE なし、格子 /32 | §10 | — | アーキ的に別物。研究段階の変更として最終波 | 4 |
| acestep | audio 64 / 1920 | `decoder.proj_in Conv1d(192→inner)`, `decoder.proj_out ConvTranspose1d(inner→64)`（`modeling_acestep_v15_turbo.py:1268-1305`）、`detokenize.proj_out`（`:894`）、凍結 RVQ | 時間 patchify のみ、C は 3 倍（`:1706`, `:1359`） | 可能だが凍結 RVQ の再学習/置換と `silence_latent` 資産（`acestep_ops.py:189-196,537-548`）の再生成が必要 | 保留 |
| ideogram4 | 32 / 8 | `input_proj`, `final_layer.linear` ×2 transformer | あり | experimental paired_spatial: plain dual-DiT Full FT、両branch学習必須（冒頭の現行状況参照） | target-native |
| minimax_h3 | video 24 / 16, audio 32 | `proj_in/out`, `audio_proj_in/out` | あり | **対象外**: full FT が 3層で拒否（`arch_capabilities.py:1004-1006`, `full_parameter_trainer.py:226-246`） | — |
| minimax_music3 | 128 / 512 | — | — | **対象外**: 学習非対応 | — |

対象外 3 arch は `TRAINING_FEATURE_UNSUPPORTED[arch]["vae_swap"]` に理由付きで登録し、
フロントは served 値でコントロールを隠す（§9）。acestep は「保留」として同じ表に載せる。

### 2.1 横断的な制約（設計の根拠）

- **6 arch が `p²·C`（または `p²·t·C`）をトークン次元に折り込む。** 1:1 依存は ltx2 と
  2つの U-Net のみ。折込の順序は **outer / inner の 2 通り**あり、しかも**入力側と出力側で
  一致するとは限らない**（anima は入力 outer / 出力 inner、minit2i は入力 conv / 出力 inner、§5.1）。
- **潜在正規化は 3 方式**: (a) `scaling_factor`/`shift_factor`（sd15/sdxl/zimage）、
  (b) per-channel `latents_mean/std`（anima/krea2/ltx2）、(c) VAE 内部 BatchNorm
  （flux2/lens/ideogram4）。(c) は生の C ch 潜在ではなく **2×2 パック後の 4C ch に対して統計が
  定義されている**（flux2 `bn.running_mean` は 128 次元、`flux2_ops.py:366-373`; lens
  `lens_pipeline_ops.py:283-300`）。共有層の `normalize(latent, vae, spec)` は `spec` を無視して
  `shift_scale` しか実装していない（`vae_registry.py:166-168`, `:113-129`）。
  `_scale_shift` の `or 1.0` は flux2 で scale=1.0 を返し、これは `vae_store.py:55-58` が
  禁じている読み方である。第3波の前提として 3 方式と正規化領域を実装する（§8.4）。
- **縮小率はチャネルより深い依存を持つ。** trainer の形状リテラル `base_trainer.py:14476-14532`
  （`//8`, `//16`, `64`, `128`, `3`）、zimage `calculate_shift`（`zimage_ops.py:656-667`）、
  flux2 `_flux2_compute_empirical_mu_for_sample`（`:1138-1141`）、anima `pos_embedder`、
  ltx2 `17n+5`。チャネル変更は cache namespace `c<n>` で分離される（`latent_cache.py:122-126`）
  が縮小率変更は全キャッシュ再生成を強いる。⇒ D5。

---

## 3. 一般化元: 現行 SDXL VAE 移行機能

新機構が置き換える対象と、その中で保つ性質を列挙する。

- 設定: `sdxl_vae_type`（`param_defaults.py:2569-2571`, `routes.py:15697`, `openapi.yaml:21149-21151`,
  `api.ts:7536`, `TrainingConfig.tsx:4151-4168`）。DB カラムは無く `config_yaml` に一括保存
  （`database/models.py:826`）⇒ **新パラメータにマイグレーションは不要**。
- 変形: `resize_unet_in_out`（`sdxl_custom_arch.py:32-101`）。重複チャネルをコピー、新規は
  `nn.Conv2d` の既定初期化（Kaiming uniform）、縮小は `min()` で切り捨て、本体は無傷。
- 適用: `sd_sdxl_ops.py:177-197`。LoRA 拒否ゲート `:161-175`。
- 書き出し: `sdxl_adapter.py:40-72` `sushi_modelspec_metadata()` → `sushi.vae_type`, `sushi.in_channels`,
  `modelspec.architecture="sdxl-custom"`。カスタム VAE 非同梱（`:374-392`）。
- 読み込み: `model_loader.py:2352-2380`（`model_type == "sdxl"` のときだけ読む）→ `:2390-2396`
  `load_alt_vae` → `:2484-2500` `resize_unet_in_out` + `load_custom_convs_from_single_file`
  （shape 不一致時は静かに `False`、`sdxl_custom_arch.py:132-144`）。
- 再開: `base_trainer.py:3161-3252`。
- レジストリ: `components/vae_registry.py:30-45`（`sdxl`, `flux1` の 2 件、任意パス不可）。

保つ性質: チャネル部分コピー、本体無傷、`register_to_config` で config 同期、
full-FT-only ゲート、宣言メタデータによる再構築、cache namespace 分離。

解消する既知の限界（ブリーフ §1.6）: SDXL 限定、レジストリ 2 件のみ、非同梱、fresh random
初期化、`from_single_file` の `out_channels` 回避策の 3 段構え、再構築失敗のサイレント化、
`load_components` の custom-arch 非対応（`sd_sdxl_ops.py:43-100`）、`strict_validation` が
目的関数しか見ないこと（`train_runner.py:2590-2647`）、重みコピー計算のテスト不在。

---

## 4. 全体構造

```
core/models/components/
  wiring.py         ComponentWiringSpec に latent_io: LatentIOSpec を追加（表は増やさない）
  latent_io.py      [新規] resize_latent_io(): conv / packed_linear の変形（§6）
  vae_source.py     [新規] resolve_vae_source(): registry / standalone / extraction（§7）
  vae_registry.py   normalize(spec) に 3 方式を実装（§8.4）
common/single_file_format.py
                    component.vae.* の拡張キー、同梱 VAE の書き/読み（§8）
core/training/arch/base_arch.py
                    ArchHandler.apply_vae_swap(trainer, resolved) の共通実装（§8.1）
core/model_loader.py / pipeline_backends/*
                    宣言メタデータ → 変形 → 同梱 VAE ロード → wiring 畳み込み（§9）
core/extensions/lora_manager.py, core/adapters/session.py
                    base 潜在 identity ゲート（§9.4）
api/arch_capabilities.py
                    TRAINING_FEATURE_PARAMS["vae_swap"], TRAINING_FEATURE_UNSUPPORTED（§9.6）
```

共有層に置く理由は `wiring.py:8-14` の配置規則（コンポーネント層は生成・学習共有であり
`core/training/` 配下に置かない）に従うため。学習側 `core/training/components/vae_registry.py`
は re-export シムのまま（`:15-28`）。

---

## 5. 宣言データ

### 5.1 `LatentIOSpec`（`ComponentWiringSpec` の新フィールド）

arch ごとに「潜在に面するモジュール」と「C の折込レイアウト」を宣言する。これは
構造的事実であり、`wiring.py:35-52` の既存フィールド（`latent_channels`, `latent_packing`,
`vae_norm`）の隣に置く。**新しい表ではなく既存 spec の拡張**である。

入力側（潜在 → backbone）と出力側（backbone → 潜在）は**別の関数が別の順序でパックする**
ので、`kind` と `channel_order` は入出力で別フィールドに持つ。単一の `kind`/`channel_order` は置かない。

```python
@dataclass(frozen=True)
class LatentIOSpec:
    in_module: str            # 例 "unet.conv_in", "x_embedder", "img_in", "x_embedder.proj.1"
    out_module: str           # 例 "unet.conv_out", "proj_out", "final_layer.linear"
    in_kind: str              # "conv" | "packed_linear"
    out_kind: str             # "conv" | "packed_linear"
    in_channel_order: str     # in_kind == packed_linear のみ: "outer" | "inner"
    out_channel_order: str    # out_kind == packed_linear のみ: "outer" | "inner"
    pack_elems: int           # packed_linear のみ: p² (・t) (・f)。例 flux2/lens/krea2=4, anima=4(空間)×1(時間), zimage=4
    extra_in_channels: int    # 入力側に付く非潜在チャネル数（anima=1、他=0）
    in_repeat: int            # 入力側で C が何倍で入るか（acestep=3、他=1）
    out_bias: bool
```

宣言値（第1〜3波）:

| arch | in_module | out_module | in_kind / in_order | out_kind / out_order | pack_elems | extra | repeat |
|---|---|---|---|---|---|---|---|
| sd15/sdxl | `unet.conv_in` | `unet.conv_out` | conv / — | conv / — | — | 0 | 1 |
| zimage | `all_x_embedder.2-1` | `all_final_layer.2-1.linear` | packed_linear / inner | packed_linear / inner | 4 | 0 | 1 |
| krea2 | `img_in` | `final_layer.linear` | packed_linear / outer | packed_linear / outer | 4 | 0 | 1 |
| ltx2 | `proj_in` | `proj_out` | packed_linear / — | packed_linear / — | 1 | 0 | 1 |
| anima | `x_embedder.proj.1` | `final_layer.linear` | packed_linear / **outer** | packed_linear / **inner** | 4 | 1 | 1 |
| flux2 | `x_embedder` | `proj_out` | packed_linear / outer | packed_linear / outer | 4 | 0 | 1 |
| lens | `img_in` | `proj_out` | packed_linear / outer | packed_linear / outer | 4 | 0 | 1 |
| minit2i | `img_embedder.proj1` | `final_layer.linear` | conv / — | packed_linear / inner | P² | 0 | 1 |

順序の根拠（入力側と出力側を別々に読んで確定した値）:

| arch | 入力側 | 出力側 |
|---|---|---|
| zimage | `view(C,F_t,pF,H_t,pH,W_t,pW).permute(1,3,5,2,4,6,0)`（`zimage_transformer.py:592-597`、学習側 `batched_zimage_wrapper.py:239-244` も同一）⇒ inner | `view(F//pF,H//pH,W//pW,pF,pH,pW,out_ch).permute(6,0,3,1,4,2,5)`（`zimage_transformer.py:526-531`）⇒ inner |
| krea2 | `pack_latents`: `view(b,c,h/p,p,w/p,p).permute(0,2,4,1,3,5)`（`krea2_pipeline_ops.py:140-146`）⇒ outer | `unpack_latents`: `view(b,gh,gw,c,p,p).permute(0,3,1,4,2,5)`（`krea2_pipeline_ops.py:150-157`）⇒ outer |
| lens | `_patchify`: `view(b,c,h/2,2,w/2,2).permute(0,1,3,5,2,4)`（`lens_pipeline_ops.py:283-288`）⇒ outer | `_unpatchify`: `reshape(b,c4//4,2,2,h,w).permute(0,1,4,2,5,3)`（`lens_pipeline_ops.py:291-296`）⇒ outer |
| flux2 | `_flux2_patchify_latents_for_training`: `view(b,c,h/2,2,w/2,2).permute(0,1,3,5,2,4)`（`base_trainer.py:10482-10489`）⇒ outer | `_flux2_unpatchify_latents`: `reshape(b,c//4,2,2,h,w).permute(0,1,4,2,5,3)`（`base_trainer.py:10491-10497`）⇒ outer |
| anima | `Rearrange("b c (t r) (h m) (w n) -> b t h w (c r m n)")`（`anima_models.py:485-489`）⇒ outer | `rearrange(x, "B T H W (p1 p2 t C) -> B C (T t) (H p1) (W p2)")`（`anima_models.py:1208-1212`）⇒ **inner** |
| minit2i | `x_embedder.proj1` は Conv2d、パック無し（`mmjit.py:104-109`） | `unpatchify`: `reshape(b,gh,gw,p,p,c)`（`mmjit.py:371-377`）⇒ inner |
| ltx2 | `patch_size=1` ⇒ `pack_elems=1`、順序は無意味 | 同左 |

入出力の対称性は **arch ごとに両側のコードを読んで確定した事実であり、推定してはならない**。
新 arch を追加するときは、上表に入力側と出力側の両方の引用を足してから宣言を書く
（anima のように片側だけ読むと逆順を宣言する）。§6.6 のテストは入力側・出力側を別ケースで持つ。
ltx2 の in/out は 1:1（`patch_size=1`）なので `pack_elems=1` の packed_linear として同じコードで扱う。

実装で確定した3点:

1. **パス解決のルート。** 表の `unet.conv_in` / `unet.conv_out` は U-Net **の所有者**を
   ルートに取る綴りである。他 arch のパスは transformer 本体をルートに取るので、両者は
   同じルート型ではない。sd15/sdxl で `resize_latent_io` に素の U-Net を渡してはならない
   （`resize_unet_in_out` は `SimpleNamespace(unet=unet)` で包んで渡している）。
2. **`pack_elems` は文書ではなく計算に使う。** `resize_latent_io` は旧チャネル数を引数に取らず
   `C_old = in_features / P − e` で復元するため、`P` が誤っていると黙って別の要素を切り出す。
   **minit2i の `P` はチェックポイント単位の config 値**（latent 2 / pixel 16）であって定数ではなく、
   pixel 版の `final_layer.linear`（768 = 256·3）は `P=4` でも割り切れてしまうので誤りが表に出ない。
   P7 で解決済み: `MiniT2IArchHandler.resolve_wiring` がロード済み config
   （trainer 不在の preflight では `peek_io_config`）から `pack_elems`・
   `latent_channels`・`vae_scale_factor` を解決し、`apply_vae_swap` はその
   run 固有 spec を使う。`ComponentWiringSpec` の固定値は pixel 版のままである。
   `ResizeReport.old_in_channels` / `old_out_channels` を `wiring.latent_channels` と
   突き合わせる検算はその補助であって、代替にはならない。
3. `core/training/components/wiring.py`（再エクスポートのシム）は `LatentIOSpec` を
   再エクスポートしていない。学習側からこの型を import する必要が出た波で足す。

### 5.2 チェックポイント宣言メタデータ（D8）

`build_component_metadata` / `parse_component_metadata`（`single_file_format.py:129-185`）を
拡張する。既存キー `component.vae.type` / `.channels` / `.embedded` は意味を変えない。

| キー | 値 | 意味 |
|---|---|---|
| `component.vae.type` | レジストリキー or `"custom"` | family。cache namespace とプレビューデコーダの選択に使う |
| `component.vae.channels` | int | 潜在チャネル数 C。backbone の in_channels は tensor から sniff する（`component_registry.py:343-346,452-454`）ので別キーは持たない |
| `component.vae.embedded` | `"1"/"0"` | 同梱の有無 |
| `component.vae.prefix` | `"vae."` or `"first_stage_model."` | 同梱時の prefix（リーダーは無くても両方試す） |
| `component.vae.class` | `"AutoencoderKL"` 等 | 同梱 VAE の diffusers クラス名 |
| `component.vae.config` | JSON 文字列 | 同梱 VAE の `config.json` 全体。抽出元に config が無い LDM 形式なら変換後の値 |
| `component.vae.scale_factor` | int（例 `"8"`） | 空間縮小率 |
| `component.vae.scale_temporal` | int | 時間縮小率（画像 VAE は `"1"`） |
| `component.vae.norm` | `"shift_scale"/"per_channel"/"batchnorm"` | 正規化方式。§8.4 の `normalize(spec)` が読む |
| `component.vae.norm_pack` | int（`"1"` or `"2"`） | 正規化統計が定義される領域の空間パック係数。`"1"` = 生の C ch、`"2"` = 2×2 パック後の 4C ch（flux2/lens の BN）。backbone 側の `pack_elems` とは独立（§8.4） |
| `component.vae.provenance` | 文字列 | 出所の**表示用**文字列（`registry:flux1`, `file:<basename>`, `extracted:<model stem>`）。解決には使わない |
| `component.vae.locator` | 文字列 or 空 | 非同梱時の**解決用**参照。`registry:<key>` または `path:<絶対パス>`。同梱時は空。ロード時は locator 先の内容ハッシュを再計算して `component.vae.hash` と照合し、不一致・不在は拒否（§8.7, §9.1） |
| `component.vae.hash` | sha256 先頭 16 hex | 同梱/参照 VAE の**テンソル内容ハッシュ**。locator の重み検証に使う。cache / adapter は正規化設定を加えた `ResolvedVAE.latent_hash` を使う |
| `component.vae.struct_native` | `"1"/"0"` | **構造互換**: `channels` / `scale_factor` / `scale_temporal` / `latent_ndim` / `class` が arch 既定 VAE と全て一致するか。capability 判定、LoRA の hard refusal 境界、生成側 `_check_vae_compat` の hard/soft 判定に使う |
| `component.vae.identity_native` | `"1"/"0"` | **潜在空間の同一性**: 重みと正規化設定が base の VAE と一致するか。`"0"` が「swap 済み」の定義。cache namespace、アダプタ identity、warning 境界に使う。`struct_native="0"` ⇒ `identity_native="0"` は不変条件（逆は成り立たない） |

- 「arch 既定 VAE」は、その base を swap 無しでロードしたときに使われる VAE を指す
  （sd15/sdxl は base に同梱された `first_stage_model.`、他 arch は同梱 VAE またはレジストリ既定）。
  base が既に `identity_native="0"` を宣言している場合、その系列で作る成果物は `"0"` を引き継ぐ（§8.3）。
  宣言を持たず sniff が arch 既定と一致するチェックポイントは両キーとも `"1"` として扱う（現行経路）。
- ハッシュは学習側の VAE 解決時に 1 回だけ、state_dict のテンソルバイト列を安定順序で
  sha256 して得る。同梱時は生成側で再計算せずメタデータを信じる（改竄されない前提）。
  非同梱時は locator 先を読んだ時点で再計算し、`component.vae.hash` と一致しなければロード拒否する
  正規化設定も保存時の config と照合する（表示用 `provenance` は解決に使わない）。
- `ResolvedVAE.latent_hash` はテンソルハッシュに `scaling_factor` / `shift_factor` /
  `latents_mean` / `latents_std` / `batch_norm_eps` を加えて導出する。cache の `hash8` と
  アダプタ・ロード済みモデルの `vae_hash` はこの値を使う。既存の非nativeキャッシュは
  再生成され、旧アダプタのテンソルのみのhashとの差は警告となる。nativeキャッシュは不変。
- 同梱する config は出所の config ではなく、ロード後の VAE モジュールの完全な config。
  これにより config を持たない LDM 形式から変換した VAE も再構築できる。
- `sushi.vae_type` / `sushi.in_channels` は SDXL アダプタが引き続き書く（`sdxl_adapter.py:58-62`）。
  `component_registry._apply_component_hints`（`:375-408`）はこの 2 キーも読むように拡張し、
  `component.vae.*` を優先、`sushi.*` にフォールバックする。ブリーフ §5.3 が指摘する
  「レジストリ由来スタック全体を正す最小の修正」はこれで達成される。
- `modelspec.architecture="sdxl-custom"` は provenance 表示用に残す。読み手は作らない。

### 5.3 学習パラメータ

`backend/core/training/TRAINING_PARAMS_GUIDE.md` の Case B に従い、`TrainingRunCreateRequest`
にフィールドを足す（`_build_train_section` が YAML へ自動書出）。既定値は
`api/param_defaults.py` `TRAINING_DEFAULTS` のみに置く。

| キー | 型 / 既定 | 意味 |
|---|---|---|
| `vae_swap_source` | str / `""` | `""` = 差し替え無し。`registry:<key>` / `file:<path>` / `model:<path>` の 3 形式（§7.1） |
| `vae_swap_new_channel_init` | str / `"zero"` | `"zero"` のみ受理（D3）。将来の実験用に enum を持つが v1 は 1 値。UI には出さない |
| `bundle_vae` | 既存 / None | 既存のまま。resolver（`param_defaults.py:3048-3056`）が `vae_swap_source != ""` のとき True を返す |

`sdxl_vae_type` は**読み取り専用の後方互換エイリアス**とする: trainer の解決は
`config.get("vae_swap_source") or _legacy_from_sdxl_vae_type(config)` で、
`sdxl_vae_type in ("flux1",...)` を `registry:<key>` に写す。UI コントロール
（`TrainingConfig.tsx:4151-4168`）は新セレクタに置き換え、`sdxl_vae_type` は
`PARAM_KEYS` に残して古い run の編集を壊さない。`param_defaults.py` の `sdxl_vae_type` 既定は
保持する（削除すると `model_dump()` が変わり古い YAML の読戻しが変わる）。

「呼び出し側が意図的に設定したか」の判定は `request.model_fields_set` で行う
（`request.model_dump()` は全既定を実体化する: ADD_A_PARAMETER 失敗パターン #7）。

---

## 6. 重み保存アルゴリズム（`latent_io.resize_latent_io`）

### 6.1 契約

```python
def resize_latent_io(module_root: nn.Module, spec: LatentIOSpec,
                     new_channels: int, *, new_channel_init: str = "zero") -> ResizeReport
```

- `in_module` / `out_module` を `spec` に従って**新しい層に置換**し、重複チャネルをコピーする。
  本体には触れない（現行 `resize_unet_in_out` と同じ、`sdxl_custom_arch.py:32-101`）。
- 置換後、`register_to_config(in_channels=..., out_channels=...)` があれば呼ぶ。無い vendor
  モジュール（anima/lens/krea2 等）は各 arch が持つ `in_channels` 属性を更新する。
  zimage は `self.out_channels` を `unpatchify` が読む（`zimage_transformer.py:526-529`）ので必ず更新する。
- optimizer 作成**前**に呼ぶ（置換された Parameter を optimizer が掴む必要がある）。
  SDXL は `load_components` 内で行っており（`sd_sdxl_ops.py:177-197`）同じ位置で行う。
- `ResizeReport` に「コピーした要素数 / 新規要素数 / 置換モジュール名」を返し、trainer の
  ログと `strict_validation`（§8.6）が使う。

### 6.2 `conv`（sd15/sdxl/minit2i 入力/acestep）

現行アルゴリズムを維持し、初期化のみ変更する。

- 入力: `W_in: [hidden, C_old·r, k…]`（`r = in_repeat`）。`view(hidden, r, C_old, *k)` →
  `zeros(hidden, r, C_new, *k)` に `[:, :, :n]` をコピー（`n = min(C_old, C_new)`）→ `view` を戻す。
  `r=1` なら現行の `new_in.weight[:, :n] = conv_in.weight[:, :n]` と一致する。bias は hidden 次元なので全コピー。
- 出力: `W_out: [C_old, hidden, k…]` → `[:n]` をコピー。bias `[:n]` をコピー。
  `ConvTranspose1d`（acestep `proj_out`）は重みが `[in, out, k]` なので dim 1 でスライスする。
- **新規チャネルはゼロ**（weight・bias とも）。現行の Kaiming 初期化は廃止する（D3）。
  理由: 入力側の fresh random は step 0 で本体に学習分布外の信号を注入し、出力側の fresh random は
  予測にバイアスを載せる。ゼロなら step 0 の挙動は「未知チャネルを無視する / 未知チャネルへ 0 を
  予測する」と定義でき、勾配は下流の非ゼロ重みを通じて定義される。リポジトリの出力層ゼロ初期化の
  前例（`modeling_fm_modules.py:293-294, 451-452`）とも整合する。
  却下: チャネル平均複製（VAE 潜在チャネルは互換でない）、fresh random（上記）。
- ゼロ初期化が走るのは **swap を新規に適用する瞬間だけ**である。swap 済みチェックポイントの
  生成ロード・学習ロード・再開では、`resize_latent_io` の後に保存済み state_dict が新しい層を
  上書きし、保存済み重みが保持される（現行の SDXL 経路も resize 後に
  `load_custom_convs_from_single_file` が上書きする形になっている、`model_loader.py:2484-2500`）。
  これを回帰条件にする: 「swap 済みチェックポイントを再ロードした backbone の `in_module`/`out_module`
  重みが保存値と bit 同一」（§6.6-6、§11 P1）。
- SDXL の既存 swap 経路もこの実装に切り替える。**SDXL の挙動変更**であり CHANGELOG に書く。
  既存 run（Kaiming 初期化）と同じ設定で再学習しても学習結果は再現されない。保存済みの既存 run の
  再ロード・再開は上記の回帰条件により影響を受けない。

### 6.3 `packed_linear`（DiT 6 arch + ltx2）

packed 次元では「重複チャネル」は連続スライスではない。`W_in: [hidden, P·C_old]` を
`[:, :P·n]` でスライスすると、`outer` 順では先頭 `n` チャネル分の全要素（正しい）だが、
`inner` 順では先頭 `P·n` 要素＝空間位置 `s < n` の**全チャネル**を拾い、
チャネル `c ≥ n` の重みが `c < n` の位置に混入する。したがって必ず 3-D に戻してから
チャネル軸でスライスする。

入力側と出力側は**別々の順序宣言**（`in_channel_order` / `out_channel_order`）で、別々に演算する。
1 つの式で両側を扱わない（anima は入力 outer / 出力 inner）。

入力側のインデックス（packed index `k_in`、チャネル `c ∈ [0,C+e)`、パック内位置 `s ∈ [0,P)`）:

- `in_channel_order="outer"`: `k_in = c·P + s`（flux2/lens/krea2/anima/ltx2）
- `in_channel_order="inner"`: `k_in = s·(C+e) + c`（zimage）

出力側のインデックス（packed index `k_out`、`c ∈ [0,C)`）:

- `out_channel_order="outer"`: `k_out = c·P + s`（flux2/lens/krea2/ltx2）
- `out_channel_order="inner"`: `k_out = s·C + c`（zimage/anima/minit2i）

入力側 `W_in: [hidden, P·(C_old + e)]`（`e = extra_in_channels`、`order = in_channel_order`）:

```python
if order == "outer":
    Wv = W_in.view(hidden, C_old + e, P)          # [h, c, s]
    Wn = zeros(hidden, C_new + e, P)
    Wn[:, :n, :] = Wv[:, :n, :]                   # 潜在チャネル
    Wn[:, C_new:C_new + e, :] = Wv[:, C_old:C_old + e, :]   # extra（anima の padding mask）
    W_new = Wn.view(hidden, P * (C_new + e))
else:  # inner
    Wv = W_in.view(hidden, P, C_old + e)          # [h, s, c]
    Wn = zeros(hidden, P, C_new + e)
    Wn[:, :, :n] = Wv[:, :, :n]
    Wn[:, :, C_new:C_new + e] = Wv[:, :, C_old:C_old + e]
    W_new = Wn.view(hidden, P * (C_new + e))
```

入力 bias は hidden 次元なので全コピー（flux2/anima は `bias=False`）。

出力側 `W_out: [P·C_old, hidden]`、`b_out: [P·C_old]`（`order = out_channel_order`、入力側の値を流用しない）:

```python
if order == "outer":
    Wv = W_out.view(C_old, P, hidden); bv = b_out.view(C_old, P)
    Wn = zeros(C_new, P, hidden);      bn = zeros(C_new, P)
    Wn[:n] = Wv[:n];                   bn[:n] = bv[:n]
else:
    Wv = W_out.view(P, C_old, hidden); bv = b_out.view(P, C_old)
    Wn = zeros(P, C_new, hidden);      bn = zeros(P, C_new)
    Wn[:, :n] = Wv[:, :n];             bn[:, :n] = bv[:, :n]
W_new = Wn.view(P * C_new, hidden); b_new = bn.view(P * C_new)
```

出力側に `extra` は無い（anima は出力 `p²·t·C`、`anima_models.py:507-513`）。
minit2i は入力側が `conv`（§6.2）、出力側だけがこの `inner` 式を通る。

`pack_elems` の内訳（anima `r·m·n`、zimage `pF·pH·pW`）は `outer`/`inner` の判定にだけ
効き、内部順序はスライスに影響しない（C 軸と直交する軸をまとめて `P` として扱える）。
anima の出力 `(p1 p2 t C)` も同様で、`p1·p2·t` をまとめて `P`、C が最内である。

### 6.4 acestep（保留波の仕様のみ）

`proj_in` の in_channels 192 は `cat([src_latents, chunk_masks])`（`:1706`）→
`cat([context_latents, hidden_states])`（`:1359`）による `[src C | mask C | noisy C]` の
連続 3 ブロックなので、`in_repeat=3` の `conv` として `view(inner, 3, C_old, k)` でスライスする。
`chunk_masks = ones(B,T,64)`（`acestep_ops.py:543`）と `silence_latent [1,750,64]` は C に追従して
再生成が必要、`detokenize.proj_out Linear(hidden→64)`（`:894`）は出力 `conv` 相当、凍結 RVQ は
64 次元固定で置換/再学習が必要。この 3 点の設計は本書の範囲外（保留）。

### 6.5 ideogram4（対象外だが記録）

2 つの transformer それぞれの `input_proj`/`final_layer.linear`（`ideogram4/vendor/transformer.py:479-500,526-530`）
を `outer` packed_linear として変形し、forward の `in_channels` hard-assert（`:546-549`）を config
更新で満たす。full FT が開放されたとき、`LatentIOSpec` を 2 本持つ（`in_module` をリストにする）拡張で対応できる。

### 6.6 検証（重みコピー計算のテスト — 現状不在）

`tests/latent_io_test.py`（新規）に**性質テスト**を置く。これが「strided vs contiguous」の
バグを捕まえる唯一の手段である。

入力側と出力側は**別ケース**にする。入力側だけを見るテストは anima の出力順序の誤りを通してしまう
（入力 outer / 出力 inner）。各ケースは arch ごとにパラメタ化し、**その arch の実際の pack 関数と
unpack 関数**（§5.1 の根拠表に引用したもの）を直接呼ぶ。テスト内で pack/unpack を書き直さない。

1. 入力側・拡張の等価性: 乱数潜在 `x: [B, C_old, H, W]` を用意し `y_old = L_old(pack_arch(x))`。
   `L_new = resize(L_old, C_new ≥ C_old)`、`x' = cat([x, zeros(B, C_new-C_old, H, W)], dim=1)` として
   `y_new = L_new(pack_arch(x'))`。**`y_new == y_old`（allclose、fp32）**。`pack_arch` は
   `pack_latents` / `_patchify` / `_flux2_patchify_latents_for_training` / anima `x_embedder` の
   `Rearrange` / zimage の `view(...).permute(...)` / minit2i は恒等（conv）。
   `in_channel_order` を取り違えると必ず落ちる。
2. 入力側・縮小の等価性: `C_new < C_old` で `y_new == L_old(pack_arch(x[:, :C_new]))` に対応する出力行の一致。
3. 出力側・拡張と縮小: 乱数 `h: [B, T, hidden]` に対し
   `unpack_arch_new(L_new_out(h))[:, :n] == unpack_arch_old(L_old_out(h))[:, :n]`（allclose、fp32）、
   `C_new > C_old` なら残りチャネルは 0。`unpack_arch` は `unpack_latents` / `_unpatchify` /
   `_flux2_unpatchify_latents` / anima `final_layer` 後の `rearrange` / zimage `unpatchify` /
   minit2i `unpatchify`。`out_channel_order` を取り違えると必ず落ちる。anima はこのケースで
   入力側と異なる順序を通ることを確認する。
4. anima: extra チャネル（padding mask）の重みが入力側の `C_new` 位置に移っていること。
5. sd15/sdxl: 現行 `resize_unet_in_out` の重複部分と bit 同一（回帰）。
6. 再ロードの保持: `resize` 後に保存した state_dict を、再度 `resize` した層にロードして
   bit 同一（§6.2 の回帰条件。ゼロ初期化が保存済み重みを上書きしないことの確認）。

いずれも GPU 不要・モデル不要（`nn.Linear`/`nn.Conv2d` を spec 通りの形で生成する）。
pack/unpack 関数がモジュールメソッドである arch（anima、zimage、minit2i）は、当該メソッドを
最小 config のモジュールから呼ぶか、関数として切り出してから使う。

---

## 7. VAE の出所（`vae_source.resolve_vae_source`）

### 7.1 3 形式

`vae_swap_source` の値:

| 形式 | 例 | 解決 |
|---|---|---|
| `registry:<key>` | `registry:flux1` | 表A `vae_store.VAE_REGISTRY`（`vae_store.py:59-111`）で `class/default_repo/scaling` を引く。表B（`components/vae_registry.py:30-45`）は表A へ統合し、`preview` フィールドを表A に移す（表の数を減らす方向の変更） |
| `file:<path>` | `file:<MODEL_ROOT>/vae/flux2_vae.safetensors` | standalone: 単一ファイル（LDM 素キー or diffusers キー）/ diffusers ディレクトリ。現行 `load_override_vae`（`pipeline.py:1851-1901`）の 2 分岐と同じ判定を共有関数化して使う |
| `model:<path>` | `model:<MODEL_ROOT>/flux2/flux2-dev.safetensors` | **抽出**: ヘッダのみで `has_backbone` を確認し、`split_prefixed_state_dict(sd, ["vae.", "first_stage_model."])` で VAE 部分だけをロードする（§7.2） |

戻り値 `ResolvedVAE(module, latent_channels, scale_factor, scale_temporal, ndim, norm, norm_pack,
vae_class, config_dict, family, content_hash, provenance, locator, struct_native, identity_native)`。
学習・生成の両方がこの 1 型を消費する。`provenance` は表示用文字列、`locator` は解決用
（`registry:<key>` / `path:<絶対パス>`、`model:` 由来は `None`）で、§5.2 の同名キーにそのまま書かれる。
`struct_native` / `identity_native` は §5.2 の定義に従い、解決時に arch 既定 VAE と比較して確定する。

### 7.2 抽出経路と、塞いでいる 3 つのゲートの扱い

| ゲート | 現状の意図 | 新設計 |
|---|---|---|
| `component_registry.py:426-439` | フルモデルのサブ重みを standalone VAE と誤認しない（モデル一覧の分類） | **変えない**。一覧の分類意味論は維持 |
| `generation_overrides.py:362-364` `classify_vae_candidate` | 生成 override 候補からフルモデルを除外 | **変えない**。生成側 override にフルモデル抽出は提供しない（毎生成で数 GB のヘッダ走査＋抽出を行う理由が無い。必要なら学習側で一度抽出して同梱すればよい） |
| `pipeline.py:1851-1901` `load_override_vae` | diffusers dir / 素 safetensors の 2 分岐 | `file:` の共有関数を使うよう置き換える。`model:` 分岐は足さない |

抽出は学習側の新 API `GET /training/vae-sources` が返す第 3 グループ（"フルモデルから抽出"）
からのみ到達する。列挙は `_override_scan_dirs()`（`routes.py:9468-9487`）と同じ根を走査し、
`has_backbone and has_vae` のヘッダを候補にする（sniff は `component_registry.py:339-341,445-447`
と同じ `decoder.conv_in.weight.shape[1]` を再利用）。

抽出時の prefix は `["vae.", "first_stage_model."]` の順で試す（krea2/minit2i は `vae.`、
sdxl/sd15/zimage/flux2/anima/lens は `first_stage_model.`、ブリーフ §3.5）。両方ゼロ件なら
`reattach_embedded_weights` と同様に例外（`single_file_format.py:337-360`）。

### 7.3 スケーリング/正規化メタデータの解決順序

`generation_overrides.py:139-151` の規則「観測がフィールド単位で勝ち、宣言は欠落のみ埋める」を
そのまま採る。ただし観測できるものとできないものを分ける。

| フィールド | 観測（優先） | 宣言（欠落時） | 最終手段 |
|---|---|---|---|
| `latent_channels` | `decoder.conv_in.weight.shape[1]` | `component.vae.channels` / `config.json` | 拒否 |
| `scale_factor` | `encoder` の downsample 段数（`down_blocks` 数から算出）。**未検証**: 対応する VAE クラスごとに、down-block 数と実縮小率の対応を確認してから実装する | `config.json` / 表A | 拒否 |
| `norm` | `bn.running_mean` が在れば `batchnorm`、`config.latents_mean` が在れば `per_channel` | `component.vae.norm` | `shift_scale`（`scaling_factor` が宣言されている場合のみ） |
| `norm_pack` | `batchnorm` のとき `bn.running_mean.numel() / latent_channels` の平方根（flux2: 128/32=4 → 2）。平方数でなければ拒否。`batchnorm` 以外は 1 | `component.vae.norm_pack` | 拒否 |
| `scaling_factor`/`shift_factor` | 観測不能 | `config.json` → `component.vae.*` → 表A `canonical_latent_scaling`（`vae_store.py:120-132`） | **拒否**。`0.18215` の当て推量（`:117`）は使わない |
| `latents_mean/std` | 観測不能 | `config.json` | 拒否 |
| `vae_class` | LDM 素キー → `AutoencoderKL`、`bn.*` → `AutoencoderKLFlux2`。5D conv（video VAE）のクラス判別は**未検証**: 対応クラス（ltx2/anima の VAE）ごとに識別キーを確認してから実装する | `component.vae.class` | 拒否 |
| dtype | ロード地点の既定（`pipeline.py:1856-1861` 踏襲） | `vae_dtype`（学習）/ 現行ロジック（生成） | — |

「拒否」は学習 preflight で `ValueError`、生成ロードで `NotFoundError`/`ValidationError`
（`api/error_handlers.py`）。数値を推測して続行する経路は作らない。

### 7.4 family 互換ゲート（学習 preflight、hard）

| 条件 | 判定 |
|---|---|
| `ndim` が wiring の `latent_ndim` と異なる（画像 VAE を anima/ltx2 に等） | 拒否 |
| `scale_factor` / `scale_temporal` が wiring と異なる | 拒否（D5、SenseNova 除く） |
| wiring `vae_norm="batchnorm"`（flux2/lens）で置換 VAE が BN を持たない | P5（§8.4）まで拒否、P5 以降は解除 |
| 置換 VAE が `norm="batchnorm"`（`norm_pack=2`）で、置換先 arch の wiring が `batchnorm` でない（sd15/sdxl/zimage 等に flux2/lens 由来 VAE） | P5（§8.4）で学習側を解除。sd15/sdxl は生成側 `custom_sampling.py` のスカラ読みのため 556febc6 で一時的に拒否が残っていたが、efe85eda で 12 箇所が共有 `normalize`/`denormalize` 経由になり解除済み（P7 の受入行が挙げていた「sdxl に 32ch BN VAE」はそのコミットが担当した） |
| krea2 で `latents_mean/std` も `scaling_factor` も無い | 拒否 |
| sensenova で `scale_factor` が任意の値 | 受理（D13。`P = 4` 固定なので重み形状は `scale_factor` に依らない。トークン幅 `4 × scale_factor` と推奨解像度帯を候補に添えて返す、§10.2） |
| `vae_swap_source` が `model:` かつ `bundle_vae` が明示 False | 拒否（D7、§8.7。生成時に解決できない成果物を作らない） |
| `latent_channels` が現状と同じかつ重み・正規化設定が同じ | 「差し替え無し」として no-op（swap 扱いにしない、`identity_native="1"`） |
| `latent_channels` が現状と同じで `content_hash` が異なる | swap として扱う。`resize_latent_io` はコピーのみ（新規チャネル無し）、`struct_native="1"`, `identity_native="0"` |

---

## 8. 学習側

### 8.1 arch handler への畳み込み

`ArchHandler`（`base_arch.py`）に共通実装のメソッドを 1 つ足す。arch 別 override は不要。

```python
def apply_vae_swap(self, trainer, resolved: ResolvedVAE) -> None:
    trainer.vae = resolved.module
    report = resize_latent_io(trainer.backbone, self.wiring.latent_io, resolved.latent_channels)
    trainer.wiring = self.wiring.replace(latent_channels=resolved.latent_channels,
                                         vae_norm=resolved.norm,
                                         vae_norm_pack=resolved.norm_pack)
    trainer.vae_identity = resolved   # cache namespace / metadata / strict_validation が読む
```

`vae_norm_pack` は `ComponentWiringSpec` に足す int フィールド（既定 1、flux2/lens は 2）。
`vae_norm` と同じく §8.4 の `normalize(spec)` だけが読む。

- `trainer.backbone` は arch により `unet` / `transformer` を指す既存属性（各 ops が持つ）。
- `wiring.replace` は既存の graft helper（`wiring.py:47-50`）。`wiring.py:22-26` が約束して未実装の
  「ロード時に実際の値を畳み込む」処理はこれで実装される。
- `sd_sdxl_ops.py:177-197` の SDXL 固有ブロックはこの共通実装の呼び出しに置き換える。
- flux2 の `_flux2_patchify_latents_for_training`（`base_trainer.py:10482-10489`）と `//8` バリデータ
  （`:14516-14522`）は C を `trainer.wiring.latent_channels` から読むよう変更（縮小率は D5 で不変）。
  `flux2_ops.py:366-373` が patchify と BN 適用を 1 続きで書いている箇所は、P5 で
  「§8.4 の `normalize`（生 32ch を受け取り生 32ch を返す）→ backbone 用 patchify」の 2 段に分ける。
  置換 VAE が BN を持たない場合（P5 以降）は `normalize` が `resolved.norm` の方式で動く。
  krea2 の `z_dim` 読み（`krea2_pipeline_ops.py:193-197`）、anima の `latents_mean/std`（`anima_ops.py:330-332`）、
  ltx2（`ltx2_ops.py:450-456`）は `resolved` の値を `trainer.vae.config` 経由で読むので、置換 VAE が
  同じ config 属性を持てば変更不要。持たない場合は §7.4 で拒否済み。

### 8.2 swap 済み base からの学習（ブリーフ §1.6-8 の解消）

`sd_sdxl_ops.load_components`（`:43-100`）を含む全 arch の学習ローダは、base の
`component.vae.*`（`sushi.*` フォールバック）を読み、`struct_native="0"` なら**モデル構築前に**
`in_channels` を宣言値で指定して構築する。`identity_native="0"`（swap 済み）なら VAE を
同梱の `vae.` prefix から、非同梱なら `locator` から（hash 照合付き、§8.7）ロードする。
同構造・別 hash の base（`struct_native="1"`, `identity_native="0"`）は構築を変えずに VAE だけ差し替わる。
これは生成側ローダ（§9.1）と同じ関数 `load_declared_latent_io(path) -> ResolvedVAE | None`
を共有する。SDXL の `from_single_file(num_in_channels=C, out_channels=C)` +
`load_custom_convs_from_single_file` の 3 段回避（`model_loader.py:2419-2500`）は、
学習側では `resize_latent_io` 後に state_dict を厳密ロードする 1 段に置き換える。
生成側の diffusers 経路は §9.1。

### 8.3 メソッドゲート（D11）

- 「`vae_swap_source != ""` かつ `training_method != "full_finetune"`」→ `ValueError`（現行
  `sd_sdxl_ops.py:161-175` と同文言の一般化）。テスト `training_method_gate_test.py:285-314` の
  存在しないキー `"flux"`（`:286`）は `registry:flux1` に直す。
- base が既に `identity_native="0"` で swap を要求しない LoRA/full → **許可**。アダプタメタデータに
  base の潜在 identity を書く（§9.4）。
- base が `identity_native="0"` でさらに別の swap を要求 → 許可（2 段階移行）。両キーの基準は
  arch 既定 VAE（§5.2）なので、`identity_native` は `"0"` を引き継ぎ、`struct_native` は新 VAE と
  arch 既定の比較で決め直す。

### 8.4 共有正規化層の完成（第3波の前提）

`vae_registry.normalize(latent, vae, spec)` / `denormalize`（`:166-168`）に `spec.vae_norm` の
3 方式を実装する:

- `shift_scale`: `(z - shift) * scale`（現行 `normalize_latent` `:113-129`）
- `per_channel`: `(z - mean.view(1,-1,…)) / std.view(1,-1,…)`（anima/krea2/ltx2 の各 ops にある式）
- `batchnorm`: `(z - bn.running_mean) / sqrt(bn.running_var + eps)`（`flux2_ops.py:366-373`, `lens_pipeline_ops.py:283-300`）

**正規化が定義される領域（`spec.vae_norm_pack`）**: `batchnorm` の統計は生の C ch ではなく
2×2 パック後の 4C ch に対して定義されている（flux2 の `running_mean` は 128 次元で、trainer は
`_flux2_patchify_latents_for_training` を通してから引いている、`flux2_ops.py:366-373`; lens は
`_patchify` → `_bn_normalize`、`lens_pipeline_ops.py:283-300`）。これは VAE の性質であって
backbone の性質ではない。契約は次のとおり:

- `normalize` / `denormalize` は**常に生の C ch 潜在 `[B, C, H, W]` を受け取り、生の C ch 潜在を返す**。
- `vae_norm_pack == 2` のとき、内部で `view(B,C,H/2,2,W/2,2).permute(0,1,3,5,2,4).reshape(B,4C,H/2,W/2)`
  （C 最外、`base_trainer.py:10482-10489` と同じ順序）→ 統計を適用 → 逆変換
  （`base_trainer.py:10491-10497` と同じ）を行う。統計の並びは VAE がこの pack 順で学習されたことに
  依存するので、`norm_pack` の pack 順は VAE 側の固定仕様として `vae_class` ごとに 1 つに決め、
  `LatentIOSpec` の `in_channel_order` から導かない。
- backbone 側のパック（`LatentIOSpec.pack_elems` / `in_channel_order`）とは**独立**である。
  flux2/lens では両者がともに 2×2 で一致するため現行コードは 1 回の patchify で兼ねているが、
  sdxl に flux2 由来の VAE を当てる場合は backbone がパックしないので、VAE 側で pack → BN → unpack
  して 32ch の正規化済み潜在を得る必要がある。逆に flux2 に `shift_scale` の VAE を当てる場合は
  `normalize` は pack せず、backbone の patchify だけが走る。
- P5 の受け入れ条件（ネイティブ VAE の潜在が置き換え前後で bit 同一）は、pack → 統計 → unpack →
  backbone patchify の往復が `view`/`permute` のみで数値演算を含まないことで満たされる。

flux2/lens/anima/krea2/ltx2 の ops は自前の式をこの関数呼び出しに置き換える。`_scale_shift` の
`or 1.0`（`vae_store.py:55-58` が禁じる読み）は削除し、`scaling_factor is None and norm == "shift_scale"`
を例外にする。これは swap の有無に関係なく正しくなる変更で、単独コミットにする。

**`LENS_WIRING.vae_norm` は現状 `"shift_scale"` だが、lens の実装は BatchNorm である**
（`lens_pipeline_ops.py:299-310, 359`）。宣言が実装と食い違っているため、§7.4 の BN ゲートは
lens に対して発火せず、BN を持たない VAE が構造検査を通過して encode 経路で落ちる。
P5 で `vae_norm="batchnorm"` に直す（`vae_norm_pack=2` は P2b で宣言済み）。それまで lens は
§7.4 の arch ゲートで swap 自体を拒否しているので実害は無いが、wave 3 で lens を開放する前に
必ず直すこと。

この節は **P5** で実装する。P2〜P4 では BN 系 VAE を非 BN arch に当てる swap（およびその逆）を
§7.4 で拒否するので、P2 の第1波は `shift_scale` 系 VAE のみで検証する（§11）。

**実装時の訂正（P5）**: 「flux2 と lens は同じ BN の式」という前提は成り立たなかった。flux2 は
`sqrt(running_var + eps)` を **buffer の dtype（fp32）で計算してから 1 回だけキャスト**し、lens の
`_bn_normalize` は **var を先に潜在の dtype に落としてから** sqrt していた（lens の
`_bn_denormalize` と vendor `_decode` は flux2 側の順序）。fp16/bf16 では両者は一致せず（実測:
チャネルの 12〜18%、bf16 で std の相対差 最大 0.63%）、1 つの関数が両方に bit 同一にはなり得ない。
共有層は精度の高い前者（＝lens 自身の decode・vendor と同じ）を採り、lens の encode だけが
fp16/bf16 で最大 1.0%（fp32 では bit 同一）動く。同じ理由で denormalize は `x * std + mean` に
統一し、vendor の `x / (1/std) - (-mean)` は採らない。per-channel 系は 3 arch とも
`torch.as_tensor(...).to(dtype)` で 3 dtype とも bit 同一（Qwen-Image の定数では二重丸めも起きない）。
ltx2 の `(z - mean) * scaling_factor / std` は演算順ごと維持する。

### 8.5 latent cache namespace（D12・廃止）

**この節の設計は置き換えられた。** 現行仕様は `backend/core/training/API_REFERENCE.md`
の "Cache Directory Structure"（VAE は latent 側の `vae-<latent_hash>` サブ名前空間、
共有 namespace には VAE トークンを置かない）。以下は経緯として残す。

`base_trainer.py:10554-10557` の

```python
vae_type = getattr(self, "sdxl_vae_type", None) if arch == "sdxl" else None
```

を `vae_type = None if self.vae_identity.identity_native else f"{family}-{hash8}"` に置き換える。
判定キーは **`identity_native`**（潜在空間の同一性、§5.2）であって `struct_native` ではない。
`build_cache_namespace`（`latent_cache.py:72-134`）は変更しない: `identity_native="1"` は `None` で
トークン無し（`base_arch.py:431-433` の不変条件どおり加算的）、`"0"` は `vae-<family>-<hash8>`
＋既存の `c<n>`、`dt<dtype>`。同 family 同 C の別 VAE（fine-tune 版 SDXL VAE など）は
`struct_native="1"` だが `identity_native="0"` なのでトークンが付き、素の SDXL VAE で作った
キャッシュとは hash で分かれる（同一 namespace への混入を起こさない）。
hash 計算は §5.2 の 1 回のみで、`vae_store.vae_identity()`（`:135-165`）の `vae_path` は
provenance 文字列に使う。

### 8.6 `strict_validation` の拡張（ブリーフ §1.6-10）

`train_runner.py:2590-2647` に以下を追加する（full FT では `True` に上書きされる、
`training_config.py:986-989`）:

1. `resize_latent_io` 後の `in_module` の入力幅 == `pack_elems·(C + extra)·repeat`、
   `out_module` の出力幅 == `pack_elems·C`。
2. `trainer.vae` を 1 枚のダミー画像で `encode` した潜在の `shape[1] == C`、`ndim == latent_ndim`、
   空間縮小率 == `vae_scale_factor`。
3. base 再構築（§8.2）で state_dict の欠落/余剰キーがゼロ。**失敗は `sys.exit(1)`**。
   現行の print + traceback のみ（`model_loader.py:2497-2500`, `sdxl_custom_arch.py:132-144`）は廃止。

### 8.7 同梱（D7）

- 差し替え run の full FT 保存: 各 arch アダプタの保存関数で、VAE を **`vae.` prefix・diffusers
  キー配置**で `save_single_file_state`（`single_file_format.py:218-265`）に渡す。LDM 変換は
  通さない（SDXL の 4ch 前提コンバータ問題 `sdxl_adapter.py:374-392` はこれで回避）。
  `component.vae.*` を §5.2 のとおり書く。
- ネイティブ VAE の同梱は現行規約のまま（sd15/sdxl は `first_stage_model.` LDM 配置、
  `BUNDLE_VAE_DEFAULTS_BY_ARCH` `param_defaults.py:2956-2961`）。swap 済み sdxl は A1111/ComfyUI で
  読めない（`conv_in` が 4ch でない）ので LDM 互換を保つ理由が無い。
- `bundle_vae` resolver（`:3048-3056`）: `vae_swap_source != ""` → 既定 True。明示 False の扱いは
  出所で分かれる:
  - `registry:<key>` / `file:<path>` → 尊重する。`component.vae.embedded="0"`、
    `component.vae.locator` に `registry:<key>` / `path:<絶対パス>`（`file:` は解決時に絶対化した
    パス）、`component.vae.hash` を書く。表示用 `provenance` は解決に使わない（basename では元ファイルを
    特定できない）。生成ロード・学習ロードは locator を解決し、内容ハッシュを再計算して `hash` と
    照合する。不在・不一致は**ロード拒否**（黙って 4ch にフォールバックしない）。
  - `model:<path>` → **preflight で拒否**（`ValueError`、run 作成時の検証で返す。§7.4）。
    抽出 VAE は抽出元フルモデルの中にしか存在せず、生成時に抽出元の存在を前提にしないので
    解決可能な locator を持てない。保存が成功して後で読めない成果物を作らない。
    却下: 保存時に standalone VAE を別ファイルとして書き出し locator で指す案 — 成果物が
    2 ファイルになり、片方だけ移動されると同じ「読めない成果物」になる。同梱（既定 True）が
    その要件を 1 ファイルで満たす。
- 10GiB シャーディング（`:57`）: VAE テンソルは他と同じく `dedup_tensors` → シャード分割に乗る。
  リーダー `load_component_state_dict`（`:312-330`）は prefix で全シャードを横断するので変更不要。
- LoRA 保存には VAE を同梱しない（LoRA は base を変えない。§9.4 の identity だけ書く）。

---

## 9. 生成側

### 9.1 ロード

共通関数 `load_declared_latent_io(path)` が単一ファイルのヘッダから `component.vae.*`
（`sushi.*` フォールバック）と backbone の `in_channels`（`_UNET_CONVIN_SUFFIXES` の `shape[1]`、
`component_registry.py:343-346,452-454`）を読み、以下を返す:

- 宣言が無く sniff も arch 既定と一致 → `None`（現行経路、変更なし）。
- 宣言 C と sniff C の不一致（anima は `+1`、inpaint U-Net は `2C+1` を許容）→ **ロード拒否**。
- 一致し `identity_native="0"` → `ResolvedVAE`（同梱なら `vae.`/`first_stage_model.` から、非同梱なら
  `locator` から。locator 先の内容ハッシュが `component.vae.hash` と一致しなければ拒否、§8.7）。
  `struct_native="0"` なら backbone を宣言 C で構築する。`struct_native="1"` かつ
  `identity_native="0"` は構築を変えず VAE だけを置き換える。

各 arch ローダは backbone を C で構築してから state_dict をロードする。diffusers 経由の
sd15/sdxl は現行 `from_single_file(num_in_channels=C, out_channels=C)` + `resize_unet_in_out` +
`load_custom_convs_from_single_file`（`model_loader.py:2419-2500`）を維持するが、
`load_custom_convs_from_single_file` の shape 不一致は例外にする。`model_type == "sdxl"` ゲート
（`:2358`）は `model_type in ("sd15", "sdxl")` へ、その他 arch はそれぞれのローダで同じ関数を呼ぶ。

ロード後、`pipeline._sushi_wiring = _WIRING_BY_ARCH[arch].replace(latent_channels=C, vae_norm=…, vae_norm_pack=…)`
を必ず設定し、`current_model_info`（`pipeline.py:1397-1405`）に `latent_channels`, `vae_type`,
`vae_hash`, `vae_provenance`, `vae_struct_native`, `vae_identity_native` を載せる。`/models/current`（`routes.py:10097-10108`）、
`describe_vae`（`generation_overrides.py:154-224`）、`_fold_baseline`（`component_registry.py:599-604`）
は静的定数ではなく `pipeline._sushi_wiring` を読む。`ModelLoadSection.tsx:196-201` はサーバ値を
既に優先するのでフロント変更は `api.ts:239-255` `ModelInfo` への `latent_channels` 宣言のみ。

### 9.2 arch 判定の堅牢化（ブリーフ §5.1）

`detect_model_type()` の SD/SDXL サイズ閾値（`model_loader.py:961-968`）の**前**に:

1. `component.vae.*` / `sushi.*` / `modelspec.architecture` があれば `model_type` を確定。
   swap 済みモデル（`identity_native="0"`）はこの段で必ず確定する。
2. `model.diffusion_model.label_emb.0.0.weight` の有無で sdxl/sd15 を判定（SDXL の
   added-cond 埋め込み）。**未検証**: このキー名はリポジトリ内のコンバータの対応表
   （`training/adapters/state_dict_converter.py:24`、`label_emb.0.0.weight` ↔
   `add_embedding.linear_1.weight`）にあるが、実チェックポイントのヘッダで prefix 込みの
   完全なキー名を確認していない。P0 の実装時に手元の SDXL / SD1.5 チェックポイントで確認してから
   採用し、確認できなければこの段を入れずに 1 → 3 とする。
3. どちらも無いときだけ現行のサイズ閾値。

差し替え後のファイルサイズは両方向に動く（16ch VAE 同梱で増、fp8 export で減）ため、
サイズ判定に落ちる非標準 SDXL が `sd15` に分類され宣言が読まれない事故を塞ぐ。

### 9.3 生成経路の残り（ブリーフ §5.3）

| 箇所 | 変更 |
|---|---|
| ライブプレビュー `generation_utils.py:193` → `taesd.py:99-104` | `preview_decoder_for(vae_type)`（`vae_registry.py:56-57`）で family からプレビューデコーダを選ぶ。family 不明かつ C∈{16,32} は RGB 射影（`taesd.py:558-615`）、それ以外はプレビュー無効＋`add_warning(code="preview_unavailable")` |
| PiD `generation_overrides.py:457-461` | `!= 4` は事実（PiD は 4ch SDXL 参照 VAE 用デコーダ）なので残す。§9.1 で `latent_channels` が正直になるため 16ch SDXL は 400 で拒否される（現状は無言のゴミデコード） |
| inpaint 9ch ゲート `custom_sampling.py:4534` | `== 9` → `== 2*latent_channels + 1` |
| `keep_hot.compute_model_key`（`:125-146`） | `vae_path` override と `vae_hash` をキーに含める |
| `custom_sampling.py:2173-2189` `height // 8` | `pipeline._sushi_wiring.vae_scale_factor` を読む（値は不変だが定数を 1 箇所に寄せる） |

### 9.4 アダプタ整合ゲート（D10）

**書き側**: `sushi_modelspec_metadata()`（`sdxl_adapter.py:40-72`）を共有層
`core/adapters/base_identity.py` に一般化し、全 arch の LoRA/LyCORIS/full 保存メタデータに次を書く:

| キー | 値 |
|---|---|
| `sushi.base.latent_channels` | int |
| `sushi.base.vae_type` | family |
| `sushi.base.vae_hash` | 重みidentityと正規化設定から導出する `ResolvedVAE.latent_hash`（16 hex）。旧アダプタはテンソルハッシュのみを持つ場合があり、その差は警告となる |
| `sushi.base.vae_struct_native` | `"1"/"0"`（§5.2） |
| `sushi.base.vae_identity_native` | `"1"/"0"`（§5.2） |

`AdapterSpec`（`spec.py:135-143`）には `options["base_latent"]` として載せ、既存規約どおり
明示アクセサ `base_latent_identity()` を付ける。`schema_version` は上げない（任意キーの追加）。

**読み側（diffusers 経路、sd15/sdxl）**: `lora_manager._read_lora_header`（`:911-940`）→
`detect_adapter_fields`（`:425-482`）が上記キーを `fields["base_latent_channels"]` 等に載せ、
`load_lora_weights` の前に DoRA 拒否（`:1120-1139`）と同型のゲートを置く:

| アダプタ側 | ロード済みモデル側 | 判定 |
|---|---|---|
| `latent_channels` あり、不一致 | — | **refuse** `lora_incompatible`（`with_error_code(RuntimeError)`） |
| `latent_channels` 一致、`vae_hash` 不一致 | — | warning `lora_base_vae_mismatch`（`_lora_warn`） |
| メタデータ無し | `vae_struct_native="0"` | **refuse** `lora_incompatible`。理由: SushiUI が作る swap 済み base 用アダプタは必ずメタデータを持つので、無メタデータのものは別の潜在空間で学習された可能性が高い。証明はできないが、サイレント破損（適用率 100%、shape 不一致ゼロ、ブリーフ §6.2）の方が回復不能 |
| メタデータ無し | `vae_struct_native="1"` かつ `vae_identity_native="0"` | warning `lora_base_vae_unknown`。同構造の別 VAE（fine-tune 版 SDXL VAE 等）はチャネル配置が一致しており、無メタデータのアダプタは base VAE で学習された通常のアダプタである可能性が高い。§13-6 の境界（同形状で identity が異なるものは警告）に従う。無言では通さない |
| メタデータ無し | `vae_identity_native="1"` | 現状どおり無検査 |

境界の根拠は 2 キーで分ける: hard refusal は**構造**（`struct_native`、チャネル配置が物理的に異なる）、
warning は**同一性**（`identity_native`、同配置で潜在分布が異なりうる）。

**読み側（`AdapterSession` 経路、他 11 arch）**: `session._canonicalize`（`:304`）で spec を
得た直後、同じ表で `AdapterIncompatible(code="lora_incompatible")`（`:96`）を投げる/警告する。
DiT の patch embedder を LoRA 対象にしている arch（krea2 `proj` スコープ `krea2_lora.py:193-211`、
anima `x_embedder`/`final_layer` `anima_lora.py:42,52`、lens `img_in`/`proj_out`
`lens_adapter.py:130-131`）では shape 不一致が本物として出るので既存の `SHAPE_MISMATCH`
（`session.py:105-111`）も同時に働く。それは「部分適用」ではなく「不一致」として扱われるべきなので、
identity ゲートを shape ゲートの**前**に置く。

`GET /loras` の応答（`detect_adapter_fields`）に `base_latent_channels` / `base_vae_struct_native` /
`base_vae_identity_native` を載せ、フロントの LoRA 一覧はロード済みモデルの `latent_channels` と
比べて非互換を灰色表示する。

### 9.5 override 優先順位（D9）

`plan_overrides`（`generation_overrides.py:609`）の順序は変えない。`_check_vae_compat`
（`:445-510`）はロード側記述を `pipeline._sushi_wiring` から取るので、swap 済みモデルに 4ch override
を当てると 400、正しい 16ch は通る（現状は逆、ブリーフ §5.2）。同 C 別 hash は
`vae_override_warning`。同梱 VAE 付きモデルにユーザー override を当てる場合も警告を 1 件出す
（`code="vae_override_replaces_bundled"`）。

### 9.6 ロード時警告の配達

`ModelLoader` は生成の外で走るので素の `add_warning()` は捨てられる（`generation_status.py:223-224`）。
`generation_overrides.py:403-442` の `_warn` + `_capture_warnings` の型を写し、ロード時警告は
`pipeline._sushi_load_warnings` に溜めて**初回生成の `start_generation` 後に再生**する。

### 9.7 capability と フロントエンド

- `arch_capabilities.py`: `TRAINING_FEATURE_PARAMS["vae_swap"] = ["vae_swap_source"]`、
  `TRAINING_FEATURE_LABELS["vae_swap"]`、`_add_training_feature_unsupported` で
  ideogram4 / minimax_h3 / acestep / sensenova（最終波まで）/ 未実装波の arch に理由を登録。
  第2・3波の arch は実装コミットで登録を外す（ABSENT MEANS SUPPORTED、`:247-250`）。
  SenseNova 波では `_add_training_required_value("sensenova", "sensenova_train_fm_modules", True, …, unless={"vae_swap_source": ""})`。
- `TrainingConfig.tsx`: 新コンポーネント `VaeSwapSourceSelector` を
  `!unsupportedTrainingFeature("vae_swap") && trainingMethod === "full_finetune"` で描画
  （`:855-860` の既存ヘルパ）。`isSDXLModel` 等の述語で capability を判定しない（`:766-816` の規約）。
  現行の「(SDXL only)」ラベル付きコントロール（`:4151-4168`、実際は全 arch で描画）は削除。
- `GET /training/vae-sources?arch=<arch>`（openapi 先行）: 3 グループ
  `registry` / `standalone` / `extract_from_model` を、各候補の `latent_channels`, `scale_factor`,
  `ndim`, `norm`, `compatible: bool`, `reason` 付きで返す。§7.4 の family 互換判定はサーバで行い、
  UI は `compatible=false` を選択不可・理由表示にする。`arch=sensenova` では各候補に
  `token_pixel_width`（= `4 × scale_factor`）と `resolution_band_px` を加え、`VaeSwapSourceSelector` が
  候補名の隣に表示する（§10.2 の決定: 解像度帯を黙って変えない）。
- 生成側 `ModelLoadSection`: `vae_identity_native=false` のとき「VAE: <provenance> (<C>ch)」のバッジ。
  `VaeOverrideSelector.isVaeCompatible()`（`:32-44`）は変更不要（サーバの `latent_channels` が正直になる）。
- `ModelInfo`（`api.ts:239-255`）に `latent_channels?: number`, `vae_struct_native?: boolean`,
  `vae_identity_native?: boolean`, `vae_provenance?: string` を宣言。

---

## 10. SenseNova pixel → latent（最終波・研究段階）

本波は配線ではなく研究段階の変更である。§10.6 の受け入れ条件を満たすまで
`TRAINING_FEATURE_UNSUPPORTED["sensenova"]["vae_swap"]` を外さない。

### 10.1 現状の事実

- pixel-space、VAE なし（`sensenova_pipeline_ops.py:1-2`, `sensenova_ops.py:1155`,
  `wiring.py:185-189`）。サンプリングは `randn(B,3,H,W)` → Euler → `clamp(-1,1)`
  （`sensenova_pipeline_ops.py:117,1111-1112,1141`）。
- 1 ステップに 2 つの patchify（`:619-648`）: `patchify(img, 32)` → `[B,(H/32)(W/32),3072]` が
  flow matching の状態、`patchify(img,16)` → ViT。ViT 側は 16×16 の `patch_embedding` の後に
  `dense_embedding = Conv2d(1024, 4096, k=2, s=2)` で **2×2 マージ**する（`modeling_neo_vit.py:135-137`、
  `sensenova_pipeline_ops.py:621` 経由）。1 トークンが覆う画素幅は ViT パッチ幅 × 2 = 32 で、
  flow matching 側の 32 と一致する。
- 出力側 `fm_head`（`ConvDecoder`）は `ps1(2) → conv1 → ps2(2) → conv2 → ps3(8)`
  （`modeling_fm_modules.py:580-598`）で、総拡大率は `2·2·8 = 32`。
- 形が変わるテンソルは実質 2 つ: `fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight
  [1024,3,16,16]`（`modeling_neo_vit.py:132-134`）と `fm_modules.fm_head.conv2.weight/bias
  [192,256,3,3]`（`192 = 3·8²`）。約 1.2M パラメータ。588 decoder Linear（約 99.6%）、norm、
  embeddings、両 RoPE、`timestep_embedder`/`noise_scale_embedder`、`dense_embedding`、
  `ConvDecoder.conv1`、`ps1`/`ps2`、理解タワー全体は形状不変（§10.2 の選択で維持される）。
- 学習済み位置テーブルは無い（3 機構すべて解析計算、`modeling_qwen3.py:606-610`,
  `modeling_neo_chat.py:502-507`, `modeling_neo_vit.py:144-167`）。
- `patch_size`/`downsample_ratio` は両タワー共有スカラ（`modeling_neo_chat.py:191-194`）で、
  参照画像経路も読む（`sensenova_pipeline_ops.py:267-271, 298-301`）。`rotary_emb`/`rotary_emb_hw` は両 MoT 半分で共有。
- `sensenova_train_fm_modules` は既定オフで、16 テンソルは本リポジトリで一度も最適化されていない
  （`SENSENOVA_TRAINING_DESIGN.md:105-107`）。

### 10.2 決定: 生成側パッチ P = 4 固定とトークン数の保存

flow matching 側のパッチ幅（潜在格子上）は **`P = 4` で固定**し、`vae_scale_factor` に依らせない。

構造的な制約は 1 つだけである。出力側 `fm_head` の `ps1(2) → conv1 → ps2(2) → ps3(k)`
（`modeling_fm_modules.py:580-598`）は総拡大率が `4k` で、`k` は PixelShuffle の係数なので正の整数
でなければならない。したがって合法な `P` は `4k`（4, 8, 12, …）に限られ、**`P = 4`（`k = 1`）は
その最小値**である。現行経路の 2×2 マージ（`dense_embedding`）と `ps1(2)`/`ps2(2)` を維持すると、
`P` から次が決まり、`P = 4` ではいずれも VAE に依らない定数になる:

- ViT patch-embed カーネル幅（潜在格子上）= `P/2` = **2**（マージ後に 1 トークン = 4 潜在画素）
- `fm_head.ps3` の係数 `k = P/4` = **1**（`ps3` は恒等）
- `fm_head.conv2` の出力チャネル = `C·k²` = **C**

形が変わるテンソルは §10.1 の 2 つ（patch-embed `[1024, C, 2, 2]`、`conv2 [C, 256, 3, 3]`）に
限られ、`conv1 [1024, 1024, 3, 3]`、`ps1`、`ps2`、`dense_embedding [4096, 1024, 2, 2]` は
**どの `vae_scale_factor` でも無傷**である。16× VAE に追加の重み手術は要らない。

VAE によって変わるのは **1 トークンが覆う画素幅** `4 × vae_scale_factor` だけである:
8× VAE で 32px（現行 pixel-space の幾何と同一）、16× VAE で 64px。トークン数は
`vae_scale_factor` に比例して伸びる解像度で保存される: 潜在格子 128×128（ViT patchify 64×64、
マージ後 32×32 = 1024 トークン）は 8× で 1024px、16× で 2048px に対応し、`fm_head` の出力は
32×32 → `ps1` 64×64 → `ps2` 128×128 → `ps3(1)` 128×128 = 潜在格子で不変。上流の
約 4096 トークン帯（生成側の推奨解像度帯、`core/pipeline_backends/sensenova.py:429-440`）は
8× で 2048² 付近、16× で 4096² 付近に移る。**画像に対するタイルの相対サイズは両者で同一**
なので、RoPE の h/w index、`compute_noise_scale`（`sensenova_pipeline_ops.py:133-144`、トークン数の
関数）、`_calculate_dynamic_mu`（`modeling_neo_chat.py:451-479`、`image_seq_len` の関数）は
全て学習済みレンジに留まる。

**8× では計算コストは一切下がらない。** 1 トークンが覆う画素幅が pixel-space と同じ 32px なので、
同じ解像度でのトークン数は完全に同一であり、42 層 × 4096 次元 × N トークンという支配項が変わらない。
圧縮（1536px で 708 万値 → 14.7 万値、約 1/48）は**トークドの中身**にのみ効き
（1 トークン 3072 値 → 64 値）、`patch_embedding` → 1024 → `dense_embedding` → 4096 で
即座に全幅へ持ち上げられるため、以降の層は入力が 3072 値でも 64 値でも同じ仕事をする。
実測（`base_resolutions=[1536]`, batch 4, 同一データセット）: pixel 10.60 s/step に対し
8× swap 11.46 s/step で **約 8% 遅い**。VRAM の削減は状態テンソル側の約 0.6 GB のみで、
1 層分の hidden state が 75 MB、重みが 16 GB という footprint に対して 1〜2% である。
増える分は VAE encode のみ（`P = 4` では ViT patch-embed の FLOPs はむしろ約 1/48 に減る）。

トークン数が減り始めるのは `vae_scale_factor > 8` からである。固定 `P = 4` では
1 トークンあたりの画素面積が `(4s)²` なので、同一解像度でのトークン数は `1/s²` で減る。
本ツリーに 8× を超える**画像** VAE は無いので、現時点で選べる構成に計算コストの削減は無い。
8× swap が買うのは latent モデルという**構造**（後から別 VAE と組み替えられる、
16× へ移るときに I/O 層の再手術が要らない）であって、速度でもメモリでもない。

なお 4×4×C の潜在タイル 1 枚が再構成する画素領域は 8× で 32×32、16× で 64×64 であり、
再構成品質の限界は VAE 側にある。どちらの `vae_scale_factor` についても品質の主張はしない（§10.6-5）。

却下: **1 トークンが覆う画素幅を 32 に固定する**（`P = 32 / vae_scale_factor`）— 8× 以外の
あらゆる縮小率で `k = P/4` が非整数になり（16× で `k = 0.5`）、ヘッドが実際には収容できる
VAE を拒否することになる。「1 トークン = 32px」は設計上の選択であって構造的制約ではない。
却下: `ps1`/`ps2` の係数や ViT のマージ率を可変にして画素幅 32 を保つ — `conv1` の入力チャネル
`input_dim // 4` と `dense_embedding` のカーネルが変わり、保存できる重みが減る。

`NeoChatConfig` に `gen_patch_size`（= 4）/ `gen_in_channels` を追加し、生成側 patchify/unpatchify と
ViT patch-embed（カーネル 2）、`fm_head`（`k = 1`）だけがこれを読む。`patch_size`/`downsample_ratio` は
理解タワー・参照前処理専用に残す（§10.1 の共有スカラを切る）。`rotary_emb_hw` は共有のままでよい
（h/w index は格子から算術で決まり、格子は保存される）。

**決定: 解像度帯は VAE 選択で黙って変えない。** `vae_scale_factor` はモデル選択の帰結であって
ユーザーが表明した意図ではないので、トークン幅 `4 × vae_scale_factor` と、それに対応する
推奨解像度帯（現行 3〜5 MP の帯を `(vae_scale_factor / 8)²` 倍した画素数）を次の 2 箇所で提示する:

- 学習側・VAE 選択時: `GET /training/vae-sources?arch=sensenova`（§9.7）の各候補に
  `token_pixel_width`（= `4 × scale_factor`）と `resolution_band_px`（帯の下限・上限を画素数で）を
  載せ、`VaeSwapSourceSelector` が候補名の隣に表示する。
- 生成側・生成時: `_sensenova_common_params` の帯外警告（`core/pipeline_backends/sensenova.py:429-440`、
  `code="sensenova_resolution"`）の閾値を `3.0 × (s/8)²`〜`5.0 × (s/8)²` MP に置き換え、
  文面にトークン幅とその要求のトークン数を含める。latent 版チェックポイントのロード時には
  `code="sensenova_token_grid"` の警告を 1 件、§9.6 の `pipeline._sushi_load_warnings` に積み、
  初回生成で再生する（`add_warning` を再利用し、新しい配達機構は作らない）。
  `current_model_info`（§9.1）に `token_pixel_width` を載せ、`ModelLoadSection` のバッジに出す。

**改訂（P8 後）: `P` は固定値ではなく run パラメータ `sensenova_gen_patch`（既定 `0` = 継承）である。**
上の「`P = 4` で固定」は決定ではなく、いまは「継承先が無いとき（pixel base）の値」である。
構造的な制約は「`P` は 4 の正の倍数」1 つだけで、これは
`latent_space.validate_gen_patch` が唯一の判定箇所である。既定値は
`api/param_defaults.py` の `TRAINING_DEFAULTS["sensenova_gen_patch"]` にのみ置く
（`latent_space.MIN_GEN_LATENT_PATCH` は「最小の合法値」であって既定値ではない）。

- **`0` は「継承」**（`latent_space.INHERIT_GEN_PATCH`）: base が既に latent なら
  その `gen_patch_size` を、pixel base なら `NATIVE_GEN_LATENT_PATCH`（4）を使う。
  解決は `latent_space.resolve_gen_patch` 一箇所で、`validate_gen_patch` は
  解決済みの値しか受けない（`0` は拒否）。既定を `0` にしたのは、
  `update_training_run` が Pydantic 既定を全部送るため、正の既定値だと
  「UI で run を編集しただけ」が学習済み 2 層の再構築要求として読まれるからである。
  正の値だけが明示要求であり、再構築する。
- **再構築は full fine-tune 専用**。`SenseNovaArchHandler.apply_vae_swap` は
  `training_method` が full 以外の run の再構築を拒否する（LoRA は
  patch embed も `fm_head.conv2` も学習せず保存もせず、ゼロ初期化された head が
  その上流全ての勾配を run 中ずっと 0 にする）。`vae_swap_source` を持たない
  LoRA run でも、base 自身の `component.vae.*` 宣言経由でこの経路に入るため、
  capability 表の `vae_swap`（キーは `vae_swap_source`）だけでは塞げない。
  幾何が一致していれば再構築は起きないので、latent base の通常の LoRA は素通りする。

- 8× VAE で `P = 8` はトークン幅 64px。1536px で 576 トークン（`P = 4` の 2304 に対し 1/4）。
- `compute_noise_scale` は `sqrt(トークン数/64) × noise_scale` なので、1536px で
  6.0 → 3.0 に下がる。**この分の再較正はしない**: トークン数が実際に減っている以上、
  式は設計どおりに応答しており、巻き戻す理由がない（§10.4 が入れる gain はデータ分散の
  変化分だけを補正するもので、これとは独立）。swap 時に
  `code="sensenova_gen_patch_off_calibration"` の警告を 1 件出し、トークン数と
  `noise_scale` の実値を文面に載せる。
- `_calculate_dynamic_mu` は影響を受けない。`_apply_time_schedule` は入口で
  `self.time_schedule = "standard"` を代入するため `dynamic` 分岐は到達不能で、
  出荷経路のタイムステップ列はトークン数に依存しない（実測確認済み）。
- `pixel_align` / `resolution_band_mp` / `assert_pixel_aligned` / `normalize_resolution` は
  すべて `token_pixel_width`（= `gen_patch_size × vae_scale_factor`）由来なので追加変更は不要。
  ただし帯は `(トークン幅/32)²` 倍で動くため、`P = 8` では推奨帯が 12〜20 MP になり、
  通常解像度の生成は毎回 `sensenova_resolution` 警告の対象になる。
- チェックポイントは `gen_patch_size` に実値を書き、ローダは宣言値を（4 の倍数である限り）
  受理し、構築後のツリーと一致することを検査する（`_assert_built_latent_geometry`）。
  `latent_config_dict` / `apply_latent_geometry` の `patch` は既定引数を持たない:
  既定 4 が紛れ込むと `P = 8` の run が自分の config に 4 を書き、次のロードで
  別の幾何として再構築される（無音の破壊）。
- **フロントエンドには未配線**（`TrainingConfig.tsx` の既定値と `PARAM_KEYS` にのみ存在）。
  UI から run を編集すると `update_training_run` が Pydantic 既定で上書きするが、
  その既定は `0`（継承）なので base の幾何は保たれる。UI に入力欄を出すときは
  `TrainingConfig.tsx` の state / `getRequestData` / `applyParamsToState` へ追加すること。

### 10.3 決定: 初期化

- **patch-embed `[1024, C, 2, 2]`（`P/2 = 2`、`vae_scale_factor` に依らない）: 切断正規分布、
  `std = 1/sqrt(C·2²)`**（anima `PatchEmbed.init_weights` `anima_models.py:494-496` と同じ規約）。
  却下: (C) チャネル平均複製 — 「潜在チャネルは交換可能」という前提が VAE 潜在では成り立たず、
  さらに 16×16→2×2 のカーネル再標本化が重なる。(D) 擬似逆合成 — オフライン当てはめが要り、
  デコーダの非線形性により高ノイズ域で悪化しうる。(B) ゼロ — 全トークンが入力内容に依らず
  bias のみの同一値になり、ヘッドが非ゼロになる step 1 まで本体は入力内容を一切見ない。
  小さい標準偏差の乱数は本体へ入る信号の大きさを bias と同程度に抑えつつ、step 0 から
  内容依存の特徴を本体に流す。上流への勾配が step 0 でゼロなのはヘッドのゼロ初期化に
  よるもので（次項）、patch-embed の初期化方式では変わらない。
- **`fm_head.conv2 [C, 256, 3, 3]` と bias: ゼロ初期化**（`k = P/4 = 1`、`ps3` は恒等、
  出力 `C`。`vae_scale_factor` に依らない）。理由: step 0 で `x_pred = 0` となり、初期状態が入力に依存しない
  定義済みの値になる（fresh random は `x_pred` に入力依存の任意のバイアスを載せる）。
  リポジトリの出力層ゼロ初期化慣習（`modeling_fm_modules.py:293-294, 451-452`）と整合する。
  このとき `v = (x_pred - z)/(1-t) = -z/(1-t)` であり、`t→1` での発散は
  `(1-t).clamp_min(t_eps)`（`modeling_neo_chat.py:655`）でのみ抑えられる。ゼロ初期化は
  この発散を避ける手段では**ない**（`x_pred` の値に依らず `-z/(1-t)` の項は残る）。
  **ゼロヘッドは step 0 で `conv2` より上流（`conv1` 以前、588 Linear、patch-embed）への勾配を
  ゼロにする**。`conv2` 自身の勾配は入力（`ps2` 出力）に比例して非ゼロなので、step 1 以降は
  上流にも勾配が流れる。§10.6 はこれを受け入れ条件で測る。
  却下: (D) ランダム — 初期 `x_pred` が入力依存の無意味な値になり、初期損失の大きさが初期化の
  乱数に依存する。(B) エンコーダ擬似逆 — 当てはめパスと PixelShuffle 展開基底での
  合成が要る。研究的には最有力だが v1 では採らず、`sensenova_latent_head_init: "zero"|"encoder_pinv"`
  の enum を予約して後続実験の口だけ残す（v1 は `"zero"` のみ受理）。(E) ピクセルヘッド保持＋後段
  エンコーダ — latent モデルにならない。
- `ConvDecoder.conv1`、`ps1`、`ps2`、`dense_embedding`、両 embedder、588 Linear は無傷
  （§10.2 で `P = 4` に固定したことで、どの `vae_scale_factor` でも保証される）。

### 10.4 決定: `noise_scale` と潜在の正規化

`compute_noise_scale` の式、`noise_scale_base_image_seq_len`、`noise_scale_embedder` は
**変更しない**。潜在は VAE の正規化（§8.4）で単位スケール付近に揃える。

**2026-09-07 追記（当初の保留を解除）**: RGB `[-1,1]` と単位分散潜在の分散差は測定された。
実バケット解像度・トレーナー自身の前処理で、画像 500 枚（本リポジトリの 20 データセット）の
RMS は **0.6842**（mean +0.2359、std 0.6423、データセット別 0.575–0.746）、
SDXL 正規化潜在は 60 枚で **1.0130**（チャネル別 RMS 1.359 / 0.845 / 0.946 / 0.805）。
std ではなく RMS を採るのは、平均が 0 でない（+0.236）一方でノイズは 0 平均であり、
フロー標本の信号項が `t * RMS(x0)` だからである。

`compute_noise_scale` はデータスケールの項を持たないので、この RMS はチェックポイントの
`noise_scale` 定数に焼き込まれている。したがって swap 後の run は較正時と異なる SNR で学習する。
補正は**式ではなく `config.noise_scale` に対する gain** として入れる:

- パラメータ `sensenova_noise_scale_gain`（`0` = 継承、`INHERIT_NOISE_SCALE_GAIN`）と
  `sensenova_noise_scale_auto`（run 自身のデータから測定）。既定はどちらも「何もしない」。
- gain は再較正**前**の値（`gen_noise_scale_base` として 1 度だけ記録）に掛ける。
  resume は `apply_vae_swap` を再実行するので、これが無いと gain が累乗する。
- 結果は checkpoint 自身の config ブロックの `noise_scale` に書かれる。モデルはそこから
  再構築されるため、**学習と推論が同じ 1 つの値を読む**（`latent_space.apply_noise_scale_gain`）。
- full fine-tune 限定。LoRA は config ブロックを保存しないので、run 中だけ有効で
  推論に伝わらない再較正になる（§10.2 と同じ、base 自身の `component.vae.*` 宣言経由で
  `apply_vae_swap` に入る経路を塞ぐ必要がある）。
- 名目値 `σ_latent := 1.0`（`scaling_factor` の定義）を採ると gain は `1/0.6842 = 1.462`。
  実測比 1.0130/0.6842 = 1.481 とは標本誤差の範囲で一致し、名目値の方が VAE 非依存。

0.6842 は本リポジトリのデータで測った**代用値**である。SenseNova の学習コーパスは非公開で
測定できない。また gain は `noise_scale_embedder` への条件入力
（`noise_scale / noise_scale_max_value`）も動かす。生成結果に対する効果は依然として未測定であり、
品質の主張は §10.6-5 のとおり行わない。`noise_scale_mode` の変更（ブリーフ §4.7 (iii)）は
引き続き行わない。

### 10.5 変更点一覧

- 緩めるガード: `_assert_pixel_head_fm_decoder`（`sensenova_ops.py:1048-1084`）、`vae_encode` の
  `shape[1] != 3`（`:1816`）、`train_step` の `images.shape[1] != 3`（`:1905`）、`vae_decode` の
  `NotImplementedError`（`training/arch/sensenova.py:126`）、`SENSENOVA_WIRING.latent_channels=0`
  （`wiring.py:187`）。
- **トークン幅 `4 × vae_scale_factor` 由来の配線**（画素幅 32 のリテラルを全て置き換える。
  リテラル 32 は残さない）:
  - `TOKEN_GRID_ALIGN = 32`（`sensenova_pipeline_ops.py:38`）と、それを既定引数に取る
    `align_to_grid`/`normalize_resolution`（`:68-76`）: ロード済み wiring の `pixel_align` を
    引数で受ける。§9.1 の `pipeline._sushi_wiring = SENSENOVA_WIRING.replace(latent_channels=C,
    vae_scale_factor=s, pixel_align=4·s, …)` が値の出所（`ComponentWiringSpec.pixel_align`、
    `wiring.py:249`）。`smoke.py:426` の重複定数も同じ値を引く。
  - 学習側 `pixel_align = 32`（`core/training/arch/sensenova.py:28`）: `apply_vae_swap`（§8.1）が
    `trainer.wiring.pixel_align = 4·s` を畳み込み、bucketing（`bucketing.py:642, 707`）はそれを読む。
  - `% 32` 整除チェック（`sensenova_ops.py:1818-1819`, `:1914-1915`, `sensenova_pipeline_ops.py:411-414`）:
    画素に対しては `% (4·s)`、潜在格子に対しては `% 4`。
  - 解像度帯の警告（`core/pipeline_backends/sensenova.py:429-440`、現在 3〜5 MP のリテラル）:
    `(s/8)²` 倍にスケールする（§10.2 の決定）。スケールしなければ 16× VAE での 4096² 生成が
    毎回帯外と警告される。
- リテラル `3` の全箇所（ブリーフ §4.2 の編集リスト）を `gen_in_channels` に置換。
- `trainer.vae` を `ResolvedVAE.module` に、`vae_encode`/`vae_decode` を実 VAE に。
- 生成側: `randn(B,C,H/s,W/s)`、Euler 更新は潜在上、最終 `clamp` は廃止して `vae.decode`。
  `_style_capture`（`:120-130, 849-873`）、img2img/inpaint init（`:1224, 1284-1285`）、RePaint
  マスクブレンド（`:1114-1116`）は潜在で行う（マスクは `s` 倍縮小）。
- 参照条件付け経路（理解タワー、ImageNet 正規化、`vendor/utils.py:153-159`）は**触らない**。
- `sensenova_train_fm_modules` を required value 化（§9.7）。再開時のグループ数変化
  （294 vs 310）は既存の per-group 先頭 prefix remap（`SENSENOVA_TRAINING_DESIGN.md:119-121`）で吸収。
- 保存: `fm_modules` の新形状テンソルはそのまま書かれる。`component.vae.*` を書き、VAE を `vae.` で同梱。
  int8 export（`sensenova_full_finetune_save_format`）は decoder Linear のみ量子化するので影響なし。
- 生成ローダ（`pipeline_backends/sensenova.py`）は `component.vae.*` を読んで `gen_patch_size`（= 4）/
  `gen_in_channels` を設定し、`component.vae.scale_factor` を wiring の `vae_scale_factor` と
  `pixel_align = 4·s` に畳み込む（任意の値を受理、D13）。`vae_override` の拒否
  （`arch_capabilities.py:607`）は latent 版のみ解除し、override 候補は `_check_vae_compat`（§9.5）で
  `scale_factor` 一致を要求する（`pixel_align` が変わる override は 400）。
- ViT `patch_embedding` のカーネルを 2、`fm_head.conv2` の出力を `C` で構築する（§10.2、
  `vae_scale_factor` に依らない）。`dense_embedding` と `ps1`/`ps2` は触らない。

**実装で確定した点（P8）**: 実装が §10.5 の想定と食い違った箇所を、後続の実験が
前提にできる形で残す。

1. **共有 `resize_latent_io` は使えない。** 変形はチャネル軸のスライスではなく
   *再構築*（ViT patch-embed はカーネルも 16×16 → 2×2 に変わる）なので、
   `SENSENOVA_WIRING.latent_io` は `None` のままで、`SenseNovaArchHandler.apply_vae_swap`
   が丸ごと override し `core/models/sensenova/latent_space.apply_latent_geometry` を呼ぶ。
   `SENSENOVA_WIRING` の `latent_channels=0` / `vae_scale_factor=1` も pixel 版の記述として
   残し、run 固有の値は P7 の minit2i と同じく `resolve_wiring` が答える（§10.5 は
   「`latent_channels=0` を緩める」と書いていたが、緩めるのは定数ではなく解決経路である）。
2. **`ComponentWiringSpec.pixel_align` は存在しない。** `pixel_align` は `ArchHandler` の
   クラス属性で、still 画像の bucketing は `arch.pixel_align` だけを読む。SenseNova は
   これをロード済みツリーから読む property にした（`gen_patch_size × gen_vae_scale_factor`）。
3. **`vae_scale_factor` は config キーではなくスタンプ。** 数値の住所は
   `component.vae.scale_factor`（§5.2）1 箇所であるべきなので、`NeoChatConfig` に足したのは
   `gen_patch_size`/`gen_in_channels` の 2 つだけで、縮小率はローダが
   `transformer.gen_vae_scale_factor` に書く。ローダは config ブロックと component ブロックの
   不一致（チャネル数・patch）をロード前に拒否する（`_assert_declared_latent_geometry`）。
4. **`_assert_pixel_head_fm_decoder` は緩める必要が無かった。** これはヘッドの*種類*
   （ConvDecoder か deep/plain か）を見ており、latent 版も ConvDecoder のままである。
5. **`_t2i_predict_v` は `image_size` の意味を変えず、任意引数 `token_hw` を足した。**
   `image_size` は画素、生成格子は潜在なので、両者を同じ引数で表すと黙って形が狂う。
   `SenseNovaPrefix` は `gen_size`（潜在格子の W,H）を持ち、denoise ループはそれを使う。
6. **`sensenova_train_fm_modules` の required value を宣言するには `arch_capabilities` の
   不変条件を method 単位にする必要があった。** 同じキーが LoRA では
   `TRAINING_FEATURE_UNSUPPORTED` に載っており、旧来の assert は method スコープを見ずに
   両表の同居を禁じていた。スコープが交わらないなら同居できる、に直した。
   要求は「rebuild が実際に走るとき」だけで、既に latent 版の base を学習し直す run
   （層は学習済み）には課さない。
7. RePaint のマスクは画素解像度でぼかしてから潜在格子へ area-average する
   （§10.5 の「s 倍縮小」の具体化）。羽根の*画素*幅が要求どおりに保たれる。
8. 推奨解像度帯のリテラル（3〜5 MP）は `latent_space.resolution_band_mp` に移し、
   生成側の警告とテストが同じ式を読む。

### 10.6 受け入れ条件（研究段階のゲート）

1. §6.6 相当の性質テストは適用不能（変形が部分コピーでない）。代わりに「形状不変テンソル
   （`conv1`、`dense_embedding`、588 Linear を含む）が bit 同一で保存・再ロードされる」テストを置く。
2. 形状の一致: `128 × vae_scale_factor` px 四方（8×: 1024px、16×: 2048px）の入力で flow matching 側の
   トークン数が 1024、ViT 側のマージ後トークン数が 1024、`fm_head` の出力が `[B, C, 128, 128]`
   （潜在格子）であること。8× と 16× の両方で確認し、形が変わるテンソルが両者で同一形状
   （patch-embed `[1024, C, 2, 2]`、`conv2 [C, 256, 3, 3]`）であること。
3. 3 ステップ smoke: `sensenova_train_fm_modules=True`、bf16、有限 loss、`noise_scale` が学習済みレンジ内
   （トークン数 1024 で 4、§10.4）。
   有限 loss だけでは足りず、次を同じ smoke で記録する:
   - `t` の端点付近（`t = 1 - t_eps` と `t = t_eps`）で `v` のノルムが有限であること
     （`(1-t).clamp_min(t_eps)` の下で `-z/(1-t)` が有界であることの確認）。
   - step 0 で `conv2` の勾配ノルムが非ゼロ、`conv2` より上流（`conv1`、patch-embed、decoder Linear の
     1 つ）の勾配ノルムがゼロであること（§10.3 のゼロヘッドの帰結どおり）。
   - step 1 以降で上流の勾配ノルムが有限かつ非ゼロであること（ヘッドが非ゼロになって勾配が
     届いたことの確認）。
4. 1 枚生成が VAE decode まで通り、出力が NaN でない。`normalize_resolution` が `4·s` の格子に
   スナップし、16× VAE で 4096² の要求に `sensenova_resolution` 警告が出ないこと（§10.5）。
5. 上記を満たしても**品質の主張はしない**。8× と 16× の優劣も主張しない。品質は所有者が実データで判断する。

#### 実測（SenseNova int8 checkpoint、42層 MoT、gen 側 294 Linear）

条件 1・2 は CPU テストで担保済み。条件 3・4 を実重みで実行した結果を記録する。
`registry:sdxl`（4ch）と `registry:flux1`（16ch）の両方、いずれも 8×。
変形後: `patch=4`, `vit_patch=2`, `head_shuffle k=1`, `token_pixel_width=32`、
`patch_embedding → [1024, C, 2, 2]`、`fm_head.conv2 → [C, 256, 3, 3]`（初期値の非ゼロ要素 0）。

| 項目 | sdxl (4ch) | flux1 (16ch) |
|---|---|---|
| loss（3 step、t=0.15/0.50/0.85） | 0.864994 / 2.501813 / 28.172358 | 1.142786 / 3.282179 / 37.014191 |
| `noise_scale`（1024 トークン） | **4.0** | **4.0** |
| ‖v_pred‖（t=0.05 → 0.95） | 1022.04 → 3982.81 | 2052.90 → 9077.06 |
| `conv2` 勾配（step 0 / 1 / 2） | 0.99921 / 1.66736 / 112.551 | 1.85672 / 0.039696 / 1.39526 |
| 上流 3 箇所の勾配（step 0） | **すべて 0.0** | **すべて 0.0** |
| 上流 3 箇所の勾配（step 1 以降） | 有限かつ非ゼロ | 有限かつ非ゼロ |
| 生成 → `vae.decode` | `[1,3,1024,1024]`、NaN 0 | 同左、NaN 0 |

- **速度を抑えているのはクランプであってゼロヘッドではない**ことが実測で確認された:
  `199.14 / 0.05 = 3982.81` と一致する。§10.3 の記述どおり。
- 上流勾配は step 0 で厳密に 0、`optimizer.step()` が `conv2` を 0 から動かした step 1 以降で
  有限かつ非ゼロ。ゼロヘッド初期化の帰結（§10.3）が実重みでも同じ形で現れる。
- ピーク: ホスト RSS 32.357 GiB / commit 65.6 GiB、VRAM allocated 27.802 GiB。
  int8 ファイルサイズ（17.58 GB）からの見積もりは誤りで、full FT 経路が gen 側を
  int8 コードから bf16 重みへ実体化する（7,728 MiB 解放 → 15,456 MiB 確保）。
  `SENSENOVA_TRAINING_DESIGN.md` の実測 gen アーム（32.101 GiB）と一致する。

**未達のまま残るもの**: 条件 4 のうち「16× VAE で 4096² に `sensenova_resolution` 警告が出ない」半分。
本ツリーに 16× の**画像** VAE が存在しない（16× は MiniMax-H3 の動画 VAE のみ）ため実重みでは
検証できず、CPU テストのみで担保されている。
また 8× では `4·s = 32` が pixel モデルの align と数値的に一致するため、
スナップ値そのものは「差し替え後の幾何を読んだ」ことの証拠にならない（値の導出元が
`token_pixel_width(transformer)` であることが根拠）。64px のケースも CPU テストのみ。

**smoke で再現していない条件**: 生成は in-memory の変形済みツリーで行っており、
チェックポイント往復（`pipeline_backends/sensenova.py` が `component.vae.*` から幾何を再構築する経路）は
通っていない（保存に約 33 GiB を要するため）。この経路は
`tests/sensenova_latent_migration_test.py` の往復テストと不一致拒否テストで担保されている。
また 294 の gen Linear のうち 292 は凍結したまま測定した（全解凍は bf16 勾配 16.2 GiB を要し
45.4 GiB の空き VRAM に収まらない）。optimizer は素の Adafactor。

---

## 11. 実装フェーズ

各フェーズは独立に検証・コミット可能で、前フェーズの上に積む。ネイティブ VAE の挙動を
変えないことを各フェーズの回帰条件とする。

| Phase | 内容 | 検証 | リスク |
|---|---|---|---|
| ✅ **P0 宣言と正直な伝播**（dc686c0b）| `component.vae.*` 拡張キー（§5.2、`struct_native`/`identity_native`/`provenance`/`locator`/`norm_pack` を含む）、`_apply_component_hints` の `sushi.*` フォールバック、`current_model_info` / `pipeline._sushi_wiring`、`/models/current`・`describe_vae`・`_fold_baseline` の読み替え、arch 判定の順序変更（§9.2）、`ModelInfo` 型宣言 | 既存の swap 済み SDXL チェックポイントで `/models/current.latent_channels == 16`、`_check_vae_compat` が 4ch override を 400、native モデルで全応答が不変。§9.2-2 の `label_emb` キーは実チェックポイントのヘッダで確認できた場合のみ有効化 | 低。読み取り経路のみ。SD/SDXL 判定の新シグナルは実機未検証（確認できなければ入れない） |
| ✅ **P1 変形の一般化**（2aa48f4f）| `latent_io.py` + `LatentIOSpec`（入出力別の kind/order、§5.1, §6）、性質テスト（§6.6）、`resize_unet_in_out` を委譲に変更、新規チャネルゼロ初期化 | `tests/latent_io_test.py`: 入力側は各 arch の実 pack 関数、出力側は実 unpack 関数で**別ケース**として等価性（anima の入力 outer / 出力 inner を含む）、SDXL 回帰 bit 同一、swap 済みチェックポイントの再ロードで `in_module`/`out_module` の重みが保存値と bit 同一（§6.2 の回帰条件） | 低〜中。SDXL の初期化変更は挙動変更（CHANGELOG）。既存 run の再現性は変わる、再ロード・再開は不変 |
| ✅ **P2 出所と第1波（sd15/sdxl）**（eedaf45b / 475b801b / bb884f2f / bf917adb）| `vae_source.py`（registry/file/model、§7）、表B → 表A 統合、`vae_swap_source` の全層配線（§5.3、TRAINING_PARAMS_GUIDE Case B）、`GET /training/vae-sources`（openapi 先行）、`apply_vae_swap`（§8.1）、cache namespace（§8.5）、`strict_validation` 拡張（§8.6）、同梱 `vae.` と locator（§8.7）、生成ロードの同梱読み・locator 解決（§9.1）、swap 済み base の学習ロード（§8.2）、capability 登録と `VaeSwapSourceSelector`（§9.7）。**`shift_scale` 系 VAE のみ**を対象にし、BN 系（`norm=batchnorm`）は §7.4 で拒否 | sdxl: `registry:flux1`（16ch）/ `file:`（16ch standalone）/ `model:` で 3 ステップ smoke → 保存 → 生成ロード → 1 枚生成。`model:` の初回検証は (i) zimage フルモデルから抽出した 16ch `first_stage_model.`（`shift_scale`、C 変更あり）と (ii) 別の SDXL フルモデルから抽出した 4ch VAE（同 C・別 hash: `struct_native="1"`, `identity_native="0"`、resize はコピーのみ、cache namespace が分離、生成ロードで抽出 VAE が使われる）の 2 本。sd15 同様。`registry:`/`file:` + `bundle_vae=False` で locator 解決と hash 不一致時の拒否、`model:` + `bundle_vae=False` が preflight で拒否。flux2 フルモデルからの抽出は §7.4 で拒否されることを確認（解除は P7） | 中。配線層が多い。`model_fields_set` 判定の漏れ、old YAML の `sdxl_vae_type` エイリアス |
| ✅ **P3 アダプタ整合**（db99085e）| 書き側 identity（全 arch）、diffusers 経路ゲート、`AdapterSession` ゲート、`GET /loras` 拡張、フロント灰色表示（§9.4） | 標準 SDXL LoRA を swap 済み SDXL に当てて `lora_incompatible`; swap 済み base で学習した LoRA が通る; 同 C 別 hash で warning | 中。無メタデータ refusal は既存ユーザーの LoRA を swap 済みモデルで拒否する（設計意図） |
| ✅ **P4 生成側の残り**（146ea21b）| TAESD ルーティング、inpaint `2C+1`、`keep_hot` キー、`height//8` 読み替え、ロード時警告の再生（§9.3, §9.6） | 16ch SDXL でプレビューが RGB 射影/`taef1` に切替、inpaint が 33ch ゲートを正しく判定、`vae_path` 変更で hot VAE が無効化 | 低 |
| ✅ **P5 共有正規化層**（93a73f93 / 556febc6）| `normalize(spec)` 3 方式と正規化領域 `vae_norm_pack`（§8.4）、flux2/lens ops の「normalize → backbone patchify」2 段化、anima/krea2/ltx2 ops の置き換え、`or 1.0` 削除、§7.4 の BN 系ゲート解除 | 各 arch でネイティブ VAE の潜在が置き換え前後で bit 同一（同一入力・同一 dtype）。sdxl に flux2 由来の 32ch BN VAE（`registry`/`file`）を当てて `normalize` の出力が 32ch で、flux2 経路で BN 適用後に unpack した値と一致 | 中。5 arch の学習経路に触る。dtype 行列（fp16/bf16）で検証（verify-in-production-dtype） |
| ✅ **P6 第2波（zimage/krea2）**（ltx2 は別理由で拒否継続）| `LatentIOSpec` 宣言、各ローダの宣言読み・同梱読み、capability 解除。**ltx2 は解除しない**: full FT 保存が `net.` prefix の safetensors を書くが、これを読むローダが無い（`detect_model_type` は ltx2 を diffusers ディレクトリとしてのみ認識する）ため、学習できて生成できない成果物になる（556febc6 と同じ判断）。`ComponentWiringSpec.vae_scale_temporal`（P2a が保留した判断）は本波で追加し、ltx2=8 / minimax_h3=4 を宣言する — 宣言の無い 5-D arch（anima）は従来どおり拒否する。krea2 は `in_channels` がパック後の幅（C·p²）なので `LatentIOSpec.config_channels_packed` で区別する | 各 arch で smoke → 保存 → 生成。zimage は 16ch→4ch（既存 4ch 版 VAE）と 4ch→16ch の両方向 | 中。zimage は入出力とも `inner` 順の唯一の実例 |
| ✅ **P7 第3波（anima/flux2/lens/minit2i）** | anima `+1` と出力 `inner`、flux2/lens は P5 前提、minit2i は `vae_type` config と統合。実装で 3 点が設計と食い違った: (a) `config_channels_packed` は**入出力で別フラグ**が要る（lens は `in_channels=128` がパック後・`out_channels=32` が生、`vendor/transformer.py:426-451`）ので `config_in_channels_packed` / `config_out_channels_packed` に分割した。flux2 は両側パック（`patch_size=1`、2×2 パックは transformer の外）。(b) anima の `vae_scale_temporal` を 4 と宣言（`QWEN_IMAGE_VAE_CONFIG.temperal_downsample` の True 2 個）。宣言前は全候補が「比較対象が無い」で拒否されていた。(c) **minit2i の潜在ジオメトリは arch 定数ではなくチェックポイント単位の config 値**（pixel 3ch/patch16 と latent 4-or-16ch/patch2）なので、`MINIT2I_WIRING` を読む `vae_source.arch_native_vae` は latent 版にも pixel の拒否を返す。`ArchHandler.resolve_wiring` / `ArchHandler.check_vae_compatibility` の 2 フックを足し、minit2i だけが base の config（`minit2i_loader.peek_io_config`、preflight では `base_model_path` から）で答える。pixel → latent は patch_size も変わるので従来どおり拒否 | `tests/vae_swap_wave3_test.py`（CPU のみ、実重み不要）: 4 arch の両方向 resize、anima の padding-mask 行移動・`pos_embedder` 不変・**両側同順序なら落ちるケース**、lens の非対称 config 往復、minit2i の P 解決（pixel の 768=256·3 が P=4 でも割り切れることを含む）、各 arch の保存 → `load_declared_latent_io` 再読、preflight の capability 強制 | 中〜高。flux2/lens は BN 以外の VAE を初めて通す |
| **P8 SenseNova**（実装済み・ゲートは閉じたまま）| §10 全体（`P = 4` 固定、任意の `vae_scale_factor`。トークン幅 `4 × vae_scale_factor` 由来の配線 §10.5 を含む）。実装と設計の食い違いは §10.5 末尾の 8 点 | `tests/sensenova_latent_migration_test.py`（CPU のみ、実重み不要）: 形が変わるのは 2 テンソルだけで 8×/16× で同形状、他の全テンソルが bit 同一、ゼロヘッドと切断正規分布、128 セル格子＝1024 トークンで `fm_head` 出力が潜在格子、保存→再ロードで形状不変テンソルが bit 同一＋VAE 同梱、`t` 両端の `v` ノルム、step 0 の上流勾配ゼロ／step 1 で有限非ゼロ、ゲートが閉じていること。**未達**: §10.6-3 の 3 ステップ smoke と §10.6-4 の 1 枚生成は 16.2B の実重みと GPU が要る | 高。研究段階 |
| 保留 | acestep（§6.4） | — | RVQ 再学習を含み本書の範囲外 |

各フェーズのコミット前に `git diff --cached` の比較レビュー（CLAUDE.md 大規模変更手順）と、
`py_compile` に加えて実 import（`python -c "import core.models.components.latent_io"` 等）を行う。
フロントのビルドは所有者が実施する。

---

## 12. 範囲外

- **ideogram4 / minimax_h3**: full FT が拒否されている（§2）。開放されたときの変形仕様は §6.5 と
  `LatentIOSpec` の複数モジュール拡張で足りる。
- **minimax_music3**: 学習非対応。
- **acestep**: 変形自体は §6.4 で定義できるが、凍結 RVQ・`silence_latent`・`chunk_masks` の再設計を
  含むため本書では保留。
- **縮小率の変更**（8× → 16× 等）: legacy zero はD5で拒否。現在のpaired_spatial対応範囲は冒頭に記載。SenseNovaのpixel → latent経路は§10.2を参照。
- **生成側 override でのフルモデル抽出**: 提供しない（§7.2）。
- **重みスケール補正・warmup/freeze スケジュール**: 行わない（D4）。効果の主張は実測後に限る。
- **SenseNova の `encoder_pinv` ヘッド初期化**: 実験結果待ち（§10.3）。
- **SenseNova の `noise_scale` 再較正**: opt-in で実装済み（§10.4、2026-09-07）。既定は無効。
  生成品質に対する効果は未測定。

---

## 13. 不変条件（実装者向け）

1. 既定値は `api/param_defaults.py` にのみ置く。Pydantic は参照する。
2. API 変更は `openapi.yaml` を先に更新する。
3. capability 判定は `api/arch_capabilities.py` と `adapters/capability.py` のみ。フロントは served
   `archCapabilities` を読み、`isXxxModel` で gate を書かない。
4. VAE のスケーリング数値は表A（`vae_store.py`）と各 VAE の `config.json` にしか存在しない。
   コードに数値リテラルを増やさない。
5. cache namespace への追加は加算的（`base_arch.py:431-433`）。
6. 「拒否」と「警告」の境界: 形状・チャネル・ndim・縮小率の不一致（`struct_native="0"` 側）は拒否、
   同形状で identity が異なるもの（`struct_native="1"`, `identity_native="0"`）は警告、証明できないが
   破損の蓋然性が高いもの（無メタデータ × `struct_native="0"`）は拒否。
7. `struct_native` と `identity_native` を混用しない: 構築・hard refusal・capability は前者、
   cache namespace・アダプタ identity・warning は後者。
8. 正規化は VAE 側の領域（`vae_norm_pack`）で閉じ、呼び出し側は常に生の C ch を扱う。backbone の
   パック（`LatentIOSpec`）と VAE の正規化パックを同じ物として書かない。
9. 表示用（`provenance`）を解決に使わない。解決は `locator` + hash 照合のみ。
10. UI・コミットメッセージ・本書に主観的形容詞と未測定の数値を書かない。

### MOSS native latent IO (2026-10-17)

MOSS `video_embedder` consumes `[B,H*W,128]` after native packed BCHW latents
are flattened; `final_linear_video` emits the same packed width without bias
(`backend/core/models/moss_image/vendor/pipeline_moss_image.py`). Both sides use
C-outer 2x2 packing, established by `conditioning.pack_latents/unpack_latents`
and `vae_registry._pack_2x2/_unpack_2x2` (`[C,py,px]` flatten order).
`MOSS_IMAGE_LATENT_IO` therefore declares4 pack elements, C-outer input/output
and packed config channel widths, with paths relative to the transformer root.
The native codec still uses BN normalization and outer2x2 packing; a hidden
parent topology does not change the diffusion state or imply VAE-swap acceptance.


MOSS paired Full migration is now connected through the public training contract.
Fresh swaps start from an unequipped native base, calibrate both flow boundaries
and install the shared preserve-N/D parent grid. Full artifacts restore the
bridge, parent weights and embedded/locator target codec together, without the old
native VAE directory. Tiny CPU/CUDA tests cover channel contraction/expansion,
scale2/16, packed-base materialization, previews/generation, ordinary and MNT/GAS
continuation, inherited LoRA/ReLoRA/Control and corrupt artifact rejection.
Legacy zero remains refused; official-weight swap quality remains unaccepted.
See `docs/audits/MOSS_IMAGE_PUBLIC_TRAINING_2026_10.md` for bounded evidence.

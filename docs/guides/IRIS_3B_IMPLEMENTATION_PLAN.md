# Iris-3B integration plan

> This is the initial plan with chronological receipts. Current shipped capabilities and pending gates are summarized in [the implementation table](IRIS_3B_DESIGN.md); later receipts supersede earlier admission/refusal notes.

作成日: 2026-10-09。本書は初期計画。現在の実装・検証状態は
[IRIS_3B_DESIGN.md](IRIS_3B_DESIGN.md) の実装表に記録する。
本書の実装候補は対応済みを意味しない。各段階を検証してから能力宣言を開く。

## 目的と作業境界

Iris-3BをSushiUIのgeneration/trainingへ接続し、既存training optionを一通り
評価する。適用可能な機能は実装し、未対応・非適用はモデルロード前に理由付きで拒否する。
最後に実装表を提出し、CPU確認、実重みGPU確認、owner UI/build確認を区別する。

作業ブランチは `codex/iris-3b`。分岐基点は
`11ed9527` (Wire hybrid U-Net into Qwen native execution and checkpoints)。
mainの作業・実行中run・未追跡cacheには手を加えない。
重みは依頼されたモデル用ディレクトリに置く。ローカル絶対パスはコード既定値にしない。
この最初のコミットは調査に基づく計画を保存する。実装は後続の段階別コミットで進める。

## 公式ソースの固定と確認済み事項

- Code: https://github.com/speridlabs/iris-3b
  - 調査revision: `a8d15239dea469aba042cfa56ca3bb4e450d5ebc`
- Weights: https://huggingface.co/speridlabs/iris-3b
  - 調査revision: `7445443349bc9abe3c96f01ff793e2098ca012b3`
- Model config: https://huggingface.co/speridlabs/iris-3b/blob/main/config.yaml
- Flow: https://github.com/speridlabs/iris-3b/blob/a8d15239dea469aba042cfa56ca3bb4e450d5ebc/src/iris3b/flow/transport.py
- Forward: https://github.com/speridlabs/iris-3b/blob/a8d15239dea469aba042cfa56ca3bb4e450d5ebc/src/iris3b/models/dit.py
- Text: https://github.com/speridlabs/iris-3b/blob/a8d15239dea469aba042cfa56ca3bb4e450d5ebc/src/iris3b/text/qwen3_vl.py

公式releaseはRGB pixel-spaceモデルでVAEを持たない。trunkはwidth 2560、
24 blocks (8 dual + 16 single)、GQA 20 query/5 KV heads、patch size 16。
4段PiT pixel headと学習可能な12-layer text aggregation adapterを持つ。
Qwen3-VL-4B-Instructのlanguage stackは公式では凍結され、300 token、
hidden states [2,5,8,11,14,17,20,23,26,29,32,35]を集約する。
chat prefix/suffix、caption truncation、attention maskを公式どおり維持する。

公式flowは `x_t=(1-sigma)*x0+sigma*noise` に対応するvelocity
`noise-x0` を対象とする。releaseはv-prediction、logit-normal、shift 4。
モデル時間のスケール、離散indexとsigmaの向きはschedule実装を追加精査する。
RGBの正規化と出力clampは公式データ・sampling経路で照合する。
公式推論設定は1024角、100 steps、DPM-Solver++ order 2、CFG 3。
これらをAPIの既定値へ採用する際は `backend/api/param_defaults.py` にのみ定義する。

重み一覧で確認した本体は11,950,112,680 bytes (約11.95 GB)。
別のdepth本体は11,952,738,184 bytes、upscaler本体は11,950,112,680 bytes。
両downstream packageには各36,864,468 bytesのempty-prompt artifactがある。
TEの重みは別取得・再利用の確認が必要であり、この本体サイズには含まれない。
コードは固定revisionのLICENSE本文でApache License Version 2.0を確認した。
Iris weightsは固定HF revisionのREADME frontmatter `license: apache-2.0` と
License節のApache License 2.0宣言を確認した（2026-10-09）。
TEのQwen3-VL-4B-Instructも公式モデルカードで `license: apache-2.0` を確認した。
upstream NOTICEはSperidlabsのcopyrightと、別取得のQwen3-VL/DINOv2はApache-2.0、
DionはMITと記載する。vendor時にLICENSE/NOTICEを保存し、改変ファイルには変更表示を付ける。
確認元: [code LICENSE](https://github.com/speridlabs/iris-3b/blob/a8d15239dea469aba042cfa56ca3bb4e450d5ebc/LICENSE)、
[weights card](https://huggingface.co/speridlabs/iris-3b/blob/7445443349bc9abe3c96f01ff793e2098ca012b3/README.md)、
[NOTICE](https://github.com/speridlabs/iris-3b/blob/a8d15239dea469aba042cfa56ca3bb4e450d5ebc/NOTICE)、
[TE card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/README.md)。
公式依存はPython >=3.11、torch >=2.7.1、transformers >=4.57.0。
インストール済み環境の互換性を確認してから最小依存だけを採用する。

## 設計方針

- `core/models/iris_3b/` にrevision固定のnative model/flow/text処理とloaderを置く。
  upstream trainerのFSDP/WIDSループを丸ごと移植せず、共有training spineへ接続する。
- `ModelType`、directory/single/sharded detection、pipeline backend、ArchHandler、
  training adapter、cache namespace、concept-order contractをまとめて配線する。
  名前やディレクトリ名だけで判定せず、configとtensor signatureを照合する。
- RGBを扱う明示的なpixel-space契約を用意する。既存のVAE scale/latent channel仮定を
  監査し、identity処理が必要でもVAEが存在すると偽って能力を宣言しない。
- text cacheはlayer次元とmaskを保持し、encoder/tokenizer/revision/template/層選択を
  fingerprintへ含める。学習可能なaggregation adapterの出力を凍結cacheにしない。
- adapter algebraは `core/adapters/` を使用し、generation/training両capability表に
  検証済みの組だけを追加する。独自のLoRA algebraや拒否表を増設しない。
- checkpointは共通single-file/shard writerを使う。native config、TE参照・由来、
  flow、量子化、rewiringを保存し、不足tensor・形状・非有限値をstrictに検査する。
- APIはopenapi-first。defaults/schema/実ルート/frontend typesと操作状態を同期する。

## 段階と完了条件

| 段階 | 作業 | 完了条件 |
|---|---|---|
| P0 | 計画・公式revision・main変更確認 | 本書を独立ブランチにcommit |
| P1 | 公式ソース詳細監査・依存/ディスク確認・重み取得 | pinned download manifest、サイズ/hash、header census、TEの解決先を記録 |
| P2 | native model/loader/flow/text、最小generation | tiny CPUで公式参照とのforward/solver比較、検出/不正package拒否、load/unload/cancel |
| P3 | API/UIと画像操作 | txt2img、img2img、mask系、preview/gallery/metadata、既定値省略と明示値を確認 |
| P4 | Full/LoRA trainingと保存復元 | 実forward/backward、対象parameter更新、sample、export再ロード、optimizer/batch境界resume |
| P5 | option全件評価・適用可能機能実装 | defaults/API/UIの全公開項目を列挙した実装表、拒否理由、各optionの証拠 |
| P6 | 必要な量子化とmemory対応 | 元重み保持、ConvRot export/load一致、量子化基底LoRA勾配、誤差/VRAM/時間の測定 |
| P7 | main U-net化統合 | 確定mainを取込み、native Iris topology/parameter/artifact契約と回帰を検証 |
| P8 | 実重み受入・docs同期・最終表 | API/画像/学習/resume証拠、未検証項目とowner build結果を別記 |

P2以降は数値契約→CPU→API→実重みGPUの順で検証する。
GPUがowner runで使用中の場合はCPUと静的監査を進め、GPU完了を偽らない。
既存サーバーがこのワークツリーを指しているか確認する。mainのサーバーへのAPI試験を
Iris branchの試験と取り違えず、必要な起動はownerに依頼する。

## 機能評価表（事前評価、全行未実装）

「候補」は構造上実装を目指せるという意味。「要検証」は数値・artifact契約の確認後に判断。
P5で公開training request、defaults、trainer consumer、UIの項目を全件突き合わせ、
このグループ表を個々のoptionの実装表へ展開する。単に受理できることを対応と数えない。

| 機能群 | 事前評価・実装方針 | 対応宣言に必要な確認 |
|---|---|---|
| txt2img / negative CFG / seed / batch / 非正方形 | 優先候補。native flow/samplingを基準 | mask、16px整列、公式参照、進捗/cancel |
| sampler / schedule / CFG schedule / rescale / NAG | 共通flow互換を要検証 | sigma/time/velocityの変換、各許可sampler、非対応拒否 |
| img2img / inpaint / outpaint / hires | pixel-spaceで候補。latent専用操作は精査 | strength端点、RGB mask、keep領域保存、寸法/再noising |
| depth / restoration 4x | 別重みの公式機能。T2I基底と区別して評価・可能なら接続 | empty-prompt、one-pass、depth非metric、tile blend/color fix |
| Full fine-tune / block選択 / LR groups | 優先候補 | dual/single/PiT/text adapterのparameter censusと勾配 |
| ordinary LoRA / rank / alpha / dropout | 優先候補。fused/GQA targetを精査 | trainer→generation delta一致、merge/additive、resume |
| DoRA / LoHa / LoKr / OFT / BOFT /他公開adapter pair | pairごと要検証 | 両capability表、round-trip、量子化/ブロックswap順序 |
| ReLoRA | floating基底で要検証 | merge/resetとoptimizer/保存/resume、packed基底の拒否 |
| ControlNet / reference / style注入 | 公式専用分岐なし。既存注入interfaceを要評価 | conditioning hookと学習対象、未対応時は明示拒否 |
| 外部TE学習 | 公式は凍結。既存optionとの意味を要評価 | no_grad解除、cache無効化、TE保存復元、VRAM |
| VAE decoder/encoder学習・VAE swap/tiling | native Irisには非適用 | VAE指定/学習を事前拒否。PiTをVAEと扱わない |
| dataset / captions / buckets / crop / augmentation | 共有datasetへ接続候補 | RGB正規化、16px整列、非正方形、caption変更反映 |
| latent/pixel cache / TE cache | pixelキャッシュとlayerwise TE cacheを実装候補 | namespace/hash、augmentation競合、mask/dropout、stale拒否 |
| optimizer / scheduler / accumulation / clip / EMA | 共有機構を候補。Muon等も既存登録から評価 | 対象group、finite更新、EMA ownership、state resume |
| mixed precision / grad checkpoint / activation offload | native block/PiTへ接続候補 | recompute勾配、offload lifetime、dtype安定性 |
| block swap / CPU offload / quantized base LoRA | topologyを要検証 | dual/single/PiT分割、adapter導入順、CPU/GPU移送と保存 |
| FP8 / INT8 / INT8 ConvRot /他公開quantization | 層・format別に要検証。必要時ConvRot優先 | 回転group整列、floating除外層、marker、reload、誤差 |
| timestep/noise/loss weighting / Min-SNR / MNT等 | 公開optionを全件評価 | pixel velocityと数値定義一致、mask、loss正規化、RNG |
| REPA / iREPA / teacher選択 | native feature tapあり。共有REPAへ接続候補 | patch grid、teacher契約、projector学習とcheckpoint |
| save / sample / validation / resume / pause / cancel | 必須候補 | checkpoint完全性、batch cursor、RNG、optimizer、解放 |
| partition / global-summary / residual・hybrid U-net | main共通基盤で要検証 | 原寸grid/RoPE/PiT整合、halo、core loss、strict artifact |
| tagger/style専用training / video/audio option | Iris diffusion学習とは別の用途 | capabilityから非適用を明示、既存独立機能を壊さない |

## INT8 ConvRotと重み配置

P1で空き容量と既存Qwen3-VLの再利用可否を確認し、公式revisionの
`model.safetensors`/`config.yaml`/ライセンス・取得manifestをモデル用保存先へ配置する。
downstreamを実装する場合はdepth/upscalerも独立packageとして配置する。
TE/tokenizerはローカル解決可能な形で配置・参照し、実行時の暗黙downloadに依存しない。

FP32 sourceを保存し、必要ならfloating実行用castとConvRot派生を別名にする。
共通ConvRotのgroup size 256と対象Linearの入出力幅、PiTの小幅層やnorm、embedding、
modulation等の除外を実tensor censusで決める。rotationはFP32で行う。
ConvRot marker/scale/rotationをloaderとexportで同一契約にし、plain INT8へ誤認させない。
packed基底のFull trainingは明示dequantizationを必要とし、LoRAとは独立に検証する。
最終配置表にはrevision、ファイル、bytes/hash、dtype/quantization、用途を記載する。

## mainのU-net化改良の取込み

確認済みcommits: `a4a63b0e` 共通基盤、`3551fdfb` Anima、`9ddd47f6` partition、
`1ed048c6` Ming、`11ed9527` Qwen native配線。
契約は [HYBRID_UNET_SSDIT.md](HYBRID_UNET_SSDIT.md) と
`core/rewiring/hybrid_spec.py` / `hybrid_modules.py` / `runtime.py` を参照する。

schema v2 `hybrid_unet_ssdit`はlearned down/up/local refinement/compressed skipsを持ち、
module-layout hashとstrict weight復元を要求する。zero-init correctionで初期同等性を確認する。
main調査時にはparameter census/preview、graph表示、editor/types/OpenAPIの未commit変更も
進行していた。これらはコピーせず、owner側でcommitされたrevisionをP7でmergeする。
取り込み直前にmainの差分と最新ガイドを再確認し、進行中変更のhashを固定する。

Irisではimage/text stream分離とsingle-stream結合区間を区別し、空間演算にtext tokensを
混ぜない。trunkの縮小後は最終pixel headまでに必要gridを復元し、PiTのper-pixel位置・
modulation・cross-patch attentionを保つ。全trunk/PiTを同じblockと仮定しない。
parameter census、optimizer/EMA/offload所有、LoRAとの組合せ、保存→生成→resumeを検証する。
partitionではnative full-canvas RoPE、patch-to-pixel対応、halo/core lossを確認する。
有限haloだけでglobal attentionのfull-frame等価性を宣言しない。
この段階で満たせない組合せは実験的または理由付き拒否として最終表に残す。

## 検証・報告・コミット

- backend編集ごとにrepo venvで変更ファイルのpy_compileと実importを行う。
  CUDA triggerをAGENTS.mdの方法でstubし、owner GPUに触れないimport確認を行う。
  worktreeでvenvが利用できない場合は元checkoutのrepo venvを用い、import先はworktreeに固定する。
- tiny native modelで独立forward/loss/solver、勾配、adapter delta、strict reload、
  optimizer/EMA/RNG/data cursor、非対応事前拒否を検証する。
- 実重みは公式設定を基準に生成・少数step学習・保存再ロード・continuationを検証し、
  peak allocated/reserved VRAM、処理時間、条件、画像品質比較を記録する。
- frontendはtypes/API/defaults/submit/edit復元/cancel/error/操作経路を静的レビューする。
  build/type-checkはowner担当。結果未取得をruntime対応済みと混同しない。
- architecture件数・MODEL_FACTS・MODEL_ARCHITECTURES・ARCHITECTURE_MAP・DOC_MAP・
  API例・OpenAPIを実装と同期し、古いガイドの記述差も実コードを根拠に修正する。
- 最終実装表の列は `option / generation / training / floating・quantized条件 /
  実装状態 / CPU証拠 / 実重みGPU証拠 / UI静的・owner確認 / 制約・理由` とする。
  `実装済・CPU確認のみ・GPU確認済・要owner確認・非対応・非適用` を区別する。
- 各段階はdiffレビューと適切な検証後にimperative summaryとagent trailerでcommitする。
  mainへのmergeはこの計画コミットでは行わない。

### Generation placement update (2026-10-11)

Generation Block Swap is wired through the immutable shared conductor, including
main/pixel units, residual/hybrid models, scheduled encoder phase suspension,
request cleanup, and all four frontend panels. Loaded-model metadata supplies
the exact slider maximum and clamps persisted settings. CPU transport acceptance
is recorded in the generation-swap audit; official-weight CUDA/encoder/Control
combinations and owner frontend build/browser acceptance remain open.

### Reference style foundation update (2026-10-11)

Main-stream Q/K/V capture/injection now has an Iris-specific interwoven RoPE
curve and explicit conditional-batch ownership, with GQA and native/residual/
hybrid CPU evidence. The initial foundation receipt was internal-only. The public
executor update below supersedes its pending sampler/API/UI boundary.

### Public reference style update (2026-10-11)

Iris now prepares native RGB style references with private deterministic noise,
captures at every predictor/corrector sigma, injects only into the conditional
branch, honors step gates and linear late release, combines ordered references,
and clears stores/hooks on cancellation or exceptions. API intake splits style
entries from actual controls, validates loaded block bounds before generation,
and publishes image/gallery metadata through all four image routes. The common
frontend selector exposes style and loaded main-block bounds, clarifies cost,
and disables/clears unavailable independent guidance and reference RoPE offsets.
Style disables Spectrum/FBCache with warnings. CPU composition receipts cover
packed/residual/hybrid, NAG, immutable swap, actual LoRA and Standard/LLLite RGB/
RGBA controls. Official-weight CUDA memory/quality/speed, scheduled text-adapter
composition and owner frontend build/browser acceptance remain open gates.


### Public RGB Reference Guide update (2026-10-11)

Reference Guide is wired through post-step native RGB blending, signed strength,
ordered references and effective-step bounds, with private noise, mask restoration
and request cleanup. Public Base64, direct upload and prepared-input reuse are
covered; direct condition uploads now reach all four image routes. Shared gallery
sanitization accepts reuse placeholders. The frontend exposes Guide creation,
signed strength and source preview/reuse with central defaults. CPU acceptance
covers actual solvers, public routes, packed and residual/hybrid models, mixed
Style/Control/NAG and frozen conductor. GPU/owner UI acceptance remains open;
training reference/vision refusals remain unchanged. Full task completion is
still pending; the latest implementation table is in IRIS_3B_DESIGN.md.


### Native floating RGB loop update (2026-10-11)

Iris Txt2Img/Img2Img now cache clean FP32 RGB for loop_decode none and Img2Img
input-ID continuation, avoiding the 8-bit PNG round-trip. Typed metadata prevents
VAE/RGB confusion, detached CPU copies own cache memory, and a shared 256 MiB byte
LRU complements the existing entry bound. Public chaining and final-only gallery
publication are CPU verified. Frontend labels and queued native source conditions
are aligned; preceding-image Style reuse retains publication via lookahead.
Official GPU, owner browser/build and loaded-patch-aware loop dimension controls
remain open. Full task completion is not claimed by this slice.


### Loaded loop geometry update (2026-10-11)

The loop editor, enqueue path and RGB/image scale compounding use the loaded
Iris axis-specific grid. The new model-info field includes native patch stride
and cumulative residual/hybrid main/pixel reductions, with nested and rectangular
CPU API coverage. Frozen queue geometry is checked before dispatch; the API
rejects invalid dimensions before encoding. Hybrid learned boundaries remain
isotropic2x. Owner browser/build/type-check and physical GPU acceptance remain
open. The full task remains active; see the latest design implementation table.


### Native generation compile update (2026-10-11)

Iris now consumes the existing generation compile flag with request-scoped
main/pixel block kernels. Sampler/topology/transfer/reference ownership stays
in the existing Python path, and CUDA graphs are explicitly disabled. Compiler
failures warn and revert to eager; native errors and cancellation propagate.
The central default is unchanged. Public capability and four image panels are
aligned with workload-dependent compile advice. CPU AOT and composition evidence
is bounded; physical GPU/Inductor and owner frontend acceptance remain open.


### Vision/reference feasibility update (2026-10-11)

Real tiny Qwen Vision/DeepStack caption states can feed the existing Iris RGB
flow objective with finite decoder/Vision gradients and checkpointing off/on.
This establishes an extension route; public reference/Vision training, artifacts,
runner/generation/frontend and physical GPU acceptance are still outstanding.
Native decoder training is already public, and its stale pending entries in the
option review have been corrected. Raw component guards now reject malformed
false-like flags before loading. The ranked remaining implementation plan and
option table are in
[the feasibility audit](../audits/IRIS_3B_VISION_REFERENCE_FEASIBILITY_2026_10.md).
The full requested integration remains active.


### Actual reference encoder update (2026-10-11)

The image-prefix route is now implemented in a separate IrisReferenceTextEncoder
using actual local processor assets and one shared Qwen multimodal parent.
Native no-reference batching is preserved; ordered RGB references, mixed rows,
caption/suffix masks, token/context limits, cancellation cleanup and semantic
recipe hashing have bounded CPU evidence. Final encoder/native regression is
92 passed with CUDA untouched. Public reference flags remain refused until
artifacts, dataset/runner, preview/generation and frontend contracts are wired.
See [the encoder audit](../audits/IRIS_3B_REFERENCE_ENCODER_CPU_AUDIT_2026_10.md).
Vision/conditioning artifact restoration is covered by the later artifact update below; public operation wiring remains required.


### Vision/reference artifact update (2026-10-11)

Dense Vision, dense decoder and the strict versioned image-prefix recipe now
round-trip through the internal single/sharded writer and reference loader.
Joint restoration validates before either component mutates and rolls both back
on failure; re-export cannot silently discard Vision or rebind conditioning.
Actual RGB sampling, next optimizer updates and residual/hybrid topology have
bounded CPU evidence: 135 combined cases passed with CUDA untouched. See
[the artifact audit](../audits/IRIS_3B_REFERENCE_ARTIFACT_CPU_AUDIT_2026_10.md).
Public reference/Vision flags remain refused. The next required work is dataset
and shared-trainer ownership, complete continuation/EMA, public generation and
frontend wiring; the overall user objective remains active.


### Shared training reference update (2026-10-11)

Ordered reference paths now flow through the shared Iris caption/Full/MNT path.
Caption CFG null drops images before IO, owned RGB images close on failure or
cancellation, and decoder-or-Vision gradients keep live conditioning connected.
Reference-capable encoders resolve all requested text cache modes to live and
stage both modules together. Full weight saves retain Vision and decoder. Actual
shared-loop CPU fixtures cover mixed rows, frozen/trained decoders, MNT1/2,
nulls and complete weight export; public constructor selection and complete
continuation are not yet admitted. See
[the shared-reference audit](../audits/IRIS_3B_TRAINING_REFERENCE_CPU_AUDIT_2026_10.md).
Next required work is Full Vision optimizer/resume/receipt ownership and public
loader/runner selection, then corresponding generation/API/frontend wiring.

Final shared-reference receipt:243 CPU cases passed in120.24 seconds; two
Qwen fixture failures reproduced against committed baseline are separately
recorded, not claimed passing. Isolated native Full/LoRA regression passed12
cases in19.53 seconds. Changed files compiled and production imports kept CUDA
uninitialized. The385-option census remains synchronized; public reference
admission, complete continuation and owner frontend/GPU acceptance remain open.


### Dense Full Vision ownership update (2026-10-11)

Reference-capable Full preparation now owns dense Vision separately from decoder
and DiT, including its optimizer/LR group, metric bucket, named EMA/pending
parameters and complete save-capacity budget. Actual tiny-Qwen shared-loop
Vision-only/joint updates, EMA bundles, latest optimizer/RNG continuation,
external pending gradients and preview cleanup have bounded CPU evidence.
At this historical receipt, public admission/selection was substituted in the
test fixture. The later source-loading update below removes loader substitution. See
[the Full Vision audit](../audits/IRIS_3B_FULL_VISION_CPU_AUDIT_2026_10.md).
Next implement public Full constructor/runner selection, reference source/budget
and complete semantic receipt refusals, then preview/generation/API/frontend;
LoRA/ReLoRA/Control and official-weight GPU compositions remain in scope.

Final Full Vision receipt:192 CPU cases passed in145.17 seconds, including real
private latest optimizer-moment/EMA/RNG continuity and native Full/LoRA/ReLoRA/
Control regressions. Changed backend/test files compiled and real imports left
CUDA uninitialized. The385-option census is synchronized:282 CPU partial,5 GPU
partial,3 shared notifications,86 foreign,1 nonapplicable and8 public refusals.
Public admission, complete semantic receipts, image-conditioned preview and
generation/frontend plus physical GPU/owner acceptance remain required.

### Actual reference source selection and budget update (2026-10-11)

Production Iris ops now select an actual local reference source factory for
native/learned-decoder and strict Vision bundles. Full Vision acceptance removes
the loader substitute and retains only public admission substitution. The nullable
positive iris_reference_max_tokens field is wired through centralized defaults,
OpenAPI, strict API validation, four training YAML modes/edit restoration and
frontend types/gated input. Auto inherits an immutable bundle budget or resolves
the centralized native limit within local Qwen context. Public reference/Vision
admission remains refused; external Vision selection, semantic receipts,
reference-conditioned preview/generation and other method Vision ownership are
still required. See [the source loading audit](../audits/IRIS_3B_REFERENCE_LOADING_CPU_AUDIT_2026_10.md).
The current census contains386 defaults, including283 CPU partial entries;
remaining status counts are unchanged. Earlier385-option receipts are historical.

Final source-loading regression receipt:319 CPU cases in117.09 seconds; changed
backend py_compile and real imports passed with CUDA uninitialized. Frontend
static review completed; owner build/type-check/browser acceptance is pending.

### Reference Full semantic continuation update (2026-10-11)

Full reference state now records the validated complete conditioning recipe and
hash, effective reference switch and actual trainable parameter names/shapes.
Missing receipts or semantic/ownership changes are refused before checkpoint
scheduler/RNG/optimizer restoration; native legacy state remains supported.
See [the continuation audit](../audits/IRIS_3B_REFERENCE_RESUME_CPU_AUDIT_2026_10.md).
This closes the conditioning/ownership state gap, while complete dataset/content
and interrupted-window acceptance, public admission, preview/generation,
external Vision and other methods/GPU/UI remain in scope.

Continuation verification:122 combined CPU cases in69.86 seconds, followed by
8 strengthened receipt/runner cases in4.75 seconds. Real imports and compilation
passed with CUDA uninitialized; public/GPU/owner gates remain open.

### Internal reference-conditioned preview update (2026-10-11)

Ordered internal sample reference_image_paths now reach actual Qwen prefix
encoding and the RGB sampler through shared step-zero/scheduled dispatch, with
ordered PNG metadata and recipe hash. Singular reference_image_path stays a
separate diagnostic GT input. CFG/NAG negatives are text-only; image conditions
bypass the text-only cache. Modes/residency/rope state restore after cancellation,
Qwen/sampler failure and success. See [the preview audit](../audits/IRIS_3B_REFERENCE_SAMPLING_CPU_AUDIT_2026_10.md).
Public typed sample prompts, upload ownership/live validation and frontend
controls must still be extended; the public generation mixin supplies no prefix
paths yet. Public admission, other method Vision and GPU/owner gates remain open.

Preview verification:135 combined CPU cases in44.15 seconds, followed by10
final string/Path publication cases in5.07 seconds. Compilation and real imports
passed with CUDA uninitialized. Public upload/API/frontend admission remains open.

### Ordered sample reference transport update (2026-10-11)

OpenAPI/request validators, create/edit YAML/asset ownership and live sample
RPC now preserve nullable ordered reference_image_paths separately from the
diagnostic singular path. Missing ordered temp uploads refuse saving; existing
config remains intact. Actual ASGI/SQLite/upload-to-preview tests substitute
only public admission. Frontend types and live edit preservation are wired;
new UI controls and normal public Full flag admission remain pending. See
[the transport audit](../audits/IRIS_3B_SAMPLE_REFERENCE_TRANSPORT_CPU_AUDIT_2026_10.md).
The old List[Dict[str,str]]/singular-only transport restriction is superseded,
but this does not enable public reference/Vision training by itself.

Transport verification:174 CPU cases in24.95 seconds; compilation and real
imports passed with CUDA uninitialized. Frontend static review completed; owner
build/type-check/browser and ordinary public reference Full admission remain open.

### Public Full reference/Vision update (2026-10-11)

Full-only reference conditioning and optional dense Qwen Vision training now
pass ordinary API admission, generated YAML, runner preflight and actual shared
training. Vision training requires use_reference_images; Vision-only scope is
valid. The Full fixtures no longer replace admission. This supersedes the
historical public-Full refusal notes in the earlier foundation audits.

The UI exposes Vision learning rate, token budget and ordered preview reference
uploads, thumbnails, reorder/remove, and live edits gated by server capability.
Singular diagnostic GT remains separate. Frontend static review and syntax-only
parsing passed; owner build/type-check/browser acceptance remain pending.
See [the public Full audit](../audits/IRIS_3B_PUBLIC_REFERENCE_FULL_CPU_AUDIT_2026_10.md)
for receipts and remaining generation, other-method, content/window and GPU gates.

### Ordinary reference bundle generation loading (2026-10-11)

The public Iris loader now recognizes learned Vision bundles and restores their
strict dense decoder/Vision/processor recipe for ordinary text generation.
Compatible text-encoder overrides retain learned Vision and atomically restore
the original bundle on reset; mismatched processors refuse. Single/sharded
Txt2Img/Img2Img/Inpaint and override ownership have actual tiny-Qwen CPU evidence.
See [the generation-loading audit](../audits/IRIS_3B_REFERENCE_GENERATION_LOADING_CPU_AUDIT_2026_10.md). This supersedes the earlier
ordinary-loader refusal; public ordered image-prefix generation API/UI transport
and official-weight GPU acceptance remain pending.

### Public ordered image-prefix generation (2026-10-11)

Existing ref_images multipart inputs now condition the positive Qwen prefix in
Txt2Img/Img2Img/Inpaint/Outpaint. Native sources are promoted without replacing
learned/runtime-packed decoder parameters; learned Vision bundles retain their
recipe/budget. Negative CFG/NAG is text-only. All three image panels have ordered
uploads, persistence and queue/loop File snapshots; owner UI/build is pending.
See [the public reference generation audit](../audits/IRIS_3B_REFERENCE_GENERATION_API_CPU_AUDIT_2026_10.md) for the 134-case
CPU receipt, temporary promotion RAM cost and remaining composition/GPU gates.
Earlier public image-prefix generation transport refusals are superseded.

### Selective native reference source (2026-10-11)

Native image-prefix generation now constructs the Qwen parent on meta, retains
the existing learned/runtime-packed decoder, and loads source Vision only.
Safetensors avoids language tensor reads and language-only shards. PyTorch zip
uses mmap; old non-zip fallback still reads full source storage. FP16/BF16
nonpersistent rotary buffers match the full loader.120 CPU cases passed;
official source RSS/GPU and owner UI acceptance remain pending. See
[the selective-source audit](../audits/IRIS_3B_SELECTIVE_REFERENCE_SOURCE_CPU_AUDIT_2026_10.md). Earlier duplicate-decoder promotion
cost notes are superseded for Safetensors sources.


### Public reference adapter training (2026-10-11)

Public frozen-Vision LoRA and ReLoRA now have shared API/YAML/runner/sample and
latest/semantic continuation wiring. ReLoRA merged/EMA bases preserve the full
reference conditioner and account for it in initial save capacity. See the
[LoRA audit](../audits/IRIS_3B_PUBLIC_REFERENCE_LORA_CPU_AUDIT_2026_10.md) and
[ReLoRA audit](../audits/IRIS_3B_PUBLIC_REFERENCE_RELORA_CPU_AUDIT_2026_10.md).
This supersedes earlier Full-only admission notes. Reference Control,
external Vision routing, real subprocess, official GPU and owner UI gates remain.


### Public reference Control (2026-10-11)

Iris Standard/LLLite Control now admits frozen-Vision image prefixes through
public API/YAML, ordered shared previews and frontend controls. Dense decoder
training is optional; the RGB transformer and Vision remain frozen. Control
headers record the reference recipe and frozen Vision identity. Retain matching
original Qwen source or a learned reference bundle: Control does not bundle Vision.
Reference runs require schema-v4 complete continuation receipts even with a
frozen decoder. LoRA and Control selections share one compatible prefix budget,
and generation checks Vision before installing a private decoder.
See [the implementation table](../audits/IRIS_3B_PUBLIC_REFERENCE_CONTROL_CPU_AUDIT_2026_10.md).
Earlier reference-Control refusal/pending notes are superseded. Official-weight
GPU, real subprocess/live TCP, owner UI/build/type-check, external Vision
paths/routing and complete content/window receipts remain pending. Existing
386-option status counts are unchanged; this is bounded CPU acceptance.


### Reference Control real runner (2026-10-11)

The Control main runner now forwards reference/Vision settings to trainer.train.
Previously it reset dataset reference conditioning to false while reference
previews still rendered, producing incomplete continuation declarations. See
[the real-worker audit](../audits/IRIS_3B_REFERENCE_CONTROL_WORKER_CPU_AUDIT_2026_10.md)
for actual manager/subprocess/DB acceptance and precise remaining gates. Other
reference methods' worker lifecycles and live TCP remain pending. Source review
also found Control worker parameter-tracking/priority forwarding still missing.


### Iris Control priority and parameter tracking (2026-10-11)

Control runner now forwards priority/tracking options. The tracker measures the
trained branch and selected decoder, with dedicated Control update/drift metrics;
frozen RGB/Vision are excluded. Public stop before the current batch's first MNT
step no longer skips that batch on restart. See [the implementation table](../audits/IRIS_3B_CONTROL_PRIORITY_TRACKING_CPU_AUDIT_2026_10.md).
This supersedes the Control forwarding-gap note. Priority's central None default
adds its evaluation to the census (387 rows); broader epoch/crop priority
accounting, GPU, uninterrupted equivalence and owner frontend gates remain.


### No-bucket priority epoch accounting (2026-10-11)

No-bucket image priority setup now counts repeated batches before scheduler,
DB target and saved-state initialization. Real Iris Full two-epoch RGB training
and step4-to6 normal-tail continuation have bounded CPU evidence. See
[the implementation table](../audits/IRIS_3B_PRIORITY_EPOCH_ACCOUNTING_CPU_AUDIT_2026_10.md).
Bucket/crop priority accounting and other methods' epoch worker acceptance
remain pending; this supersedes only the no-bucketing image portion above.


### Priority bucket/crop epoch plans (2026-10-11)

Iris priority now retains assigned canvases and complete crop/reference metadata
for prefix and normal tail. Crop per-epoch counts include repetitions and bucket
rounding before scheduler/DB/save setup; saved-epoch count selection preserves
mid-epoch continuation. A shared loop fix keeps configured batch size intact
after small tails. Full/LoRA and variable-count batch2 CPU receipts are in
[the implementation table](../audits/IRIS_3B_PRIORITY_CROP_BUCKET_CPU_AUDIT_2026_10.md).
Resolution curriculum priority, other methods' crop/epoch workers, GPU and
owner frontend gates remain pending. This supersedes the ordinary bucket/crop
priority accounting gap, not the broader composition gates.


### Priority resolution curriculum plans (2026-10-11)

Iris priority now counts repeated buckets in warmup and normal resolution phases,
rounds warmup against its repeated MNT plan, and initializes accurate epoch/step
targets. Path-seeded selection matches phase re-bucketing and saved-epoch counts
avoid false structure-change resumes. Native Full/LoRA max/random and checkpoint
suffix receipts are in [the implementation table](../audits/IRIS_3B_PRIORITY_CURRICULUM_CPU_AUDIT_2026_10.md).
This supersedes that fixed-dataset accounting gap. Control/ReLoRA workers,
reference/Vision/hybrid, changed recipes, GPU and owner frontend gates remain.


### Control priority crop/curriculum and constructor continuation (2026-10-11)

Iris Control now inherits a constructor checkpoint request into train() unless
the call explicitly overrides it, matching Full/LoRA continuation behavior.
Standard/LLLite priority crop/bucket and max/random curriculum run real RGB
condition oracles, frozen-base checks and Control weight continuation comparisons.
See [the implementation table](../audits/IRIS_3B_PRIORITY_CONTROL_TRANSFORMS_CPU_AUDIT_2026_10.md).
This supersedes the native in-process Control transform acceptance gap; real
workers, decoder/reference/Vision combinations, ReLoRA, GPU and owner UI remain.

### ReLoRA priority crop/curriculum continuation (2026-10-11)

Native ReLoRA step-unit merging now has 12 CPU continuation cases for priority
crop/bucket and resolution curriculum. Exact RGB suffixes, phase/merge counts,
merged base and adapter states match continuous training. ReLoRA frontend
fallbacks now read startup API defaults. See
[receipt](../audits/IRIS_3B_PRIORITY_RELORA_CPU_AUDIT_2026_10.md) for scope and remaining worker/GPU/UI gates.

### Control priority transforms through the public worker (2026-10-11)

Standard/LLLite crop and resolution curriculum each pass public manager/runner
stop/latest continuation with priority repeat2 and MNT2/GAS2. Four cases verify
actual condition RGB, crop windows, phase canvases, frozen base and persistent
metrics through12 worker launches. See [receipt](../audits/IRIS_3B_PRIORITY_CONTROL_TRANSFORMS_WORKER_CPU_AUDIT_2026_10.md).
Live WebSocket, official-weight GPU and broader compositions remain separate.

### Reference gradient-routing assessment (2026-10-11)

Four actual Qwen/Iris CPU prototype cases establish decoder/Vision gradient
separation under ordinary and checkpointed mixed reference batches. Public
routing remains refused pending lifecycle integration; output detach is not a
valid implementation because it drops Vision gradients. See
[assessment](../audits/IRIS_3B_GRADIENT_ROUTING_FEASIBILITY_2026_10.md). Earlier reference/Vision refusal descriptions
are historical; public reference conditioning and Full dense Vision are shipped.

### Public reference gradient routing (2026-10-12)

Full/LoRA/ReLoRA/native Control now accept gradient_routing_ve with references.
Production batch-wide decoder freezing retains Vision/RGB/Control gradients;
plain/CFG-null batches retain decoder learning. Semantic receipt v2 records the
policy, treating legacy v1 as false. Frontend checkbox/submission and API defaults
are wired. See [CPU acceptance](../audits/IRIS_3B_GRADIENT_ROUTING_TRAINING_CPU_AUDIT_2026_10.md) for the tested scope,
checkpoint recomputation memory constraint and remaining worker/GPU/UI gates.

### Native Control reference-routing worker acceptance (2026-10-12)

Standard/LLLite reference routing now has public API/DB/process-manager evidence:
six real workers preserve exact decoder weights at priority steps2/4, then update
the decoder on ordinary data at step6. Persisted TE metrics are0,0,positive;
latest checkpoints retain semantic receipt v2/routing=true. Two routing cases
pass in82.40s; two routing-disabled reference regressions pass in81.46s.
See [worker receipt](../audits/IRIS_3B_GRADIENT_ROUTING_CONTROL_WORKER_CPU_AUDIT_2026_10.md).
Full/LoRA/ReLoRA routing workers, live WebSocket, official GPU and owner UI
acceptance remain pending; this does not establish worker numerical continuation parity.

### Public routing worker completion and ReLoRA entry fix (2026-10-12)

Full/LoRA/ReLoRA and Standard/LLLite Control now have bounded actual worker
routing receipts: priority decoder freeze, normal-data recovery, SQL TE metrics,
public stop/latest continuation, ordered previews and v2 policy persistence.
ReLoRA's worker passed uninitialized priority_training/concept_batch_order;
the runner now reads both from YAML/central defaults and preserves legacy paths.
Four matrix cases pass before that branch-local fix; corrected ReLoRA passes1
with a merge at6. Routing-disabled worker regressions pass2; related shared
regressions pass21. See [all-worker receipt](../audits/IRIS_3B_GRADIENT_ROUTING_ALL_WORKER_CPU_AUDIT_2026_10.md)
for failed-run history and exact scope. Live TCP/WebSocket, dense Vision workers,
worker numerical parity, official GPU and owner UI remain separate gates.

### Separate compatible Qwen Vision training source (2026-10-12)

Public Full/LoRA/ReLoRA/native Control accept vision_encoder_path with references.
Only Vision weights come from the compatible local Qwen3-VL directory; decoder,
tokenizer and conditioning recipe are retained. Shared training/save/latest,
Full learned-Vision reload, frozen-weight resume guards and request/YAML/edit
have bounded CPU receipts. Frontend source input/defaults/submission is wired.
See [source receipt](../audits/IRIS_3B_TRAINING_VISION_SOURCE_CPU_AUDIT_2026_10.md).
Public generation now accepts the same Vision directory per request and restores
the loaded source on success, failure or cancellation. Adapter identity is checked.
See [generation source receipt](../audits/IRIS_3B_GENERATION_VISION_SOURCE_CPU_AUDIT_2026_10.md).
Real frozen-Vision source workers now pass Full/LoRA/ReLoRA/Standard/LLLite
public stop/latest acceptance (5 CPU cases, 15 worker launches). See
[worker source receipt](../audits/IRIS_3B_TRAINING_VISION_SOURCE_WORKER_CPU_AUDIT_2026_10.md).
Mixed Full dense Vision now passes public worker stop/latest, learned-Vision
restoration/generation and ve parameter tracking after fixing source reset on
resume. See [dense worker receipt](../audits/IRIS_3B_DENSE_VISION_RESUME_WORKER_CPU_AUDIT_2026_10.md).
Broader worker scopes, official GPU/compositions and owner UI remain pending.


### Vision-only public Full worker (2026-10-12)

Explicit frozen denoiser/decoder/bridge with dense Vision now passes public
create/stop/latest worker acceptance after fixing the adapter-only admission
rule. Ordered references in every update retain a Vision gradient path; native
RGB/decoder remain frozen. Vision metrics, complete bundles and learned-Vision
generation are CPU verified. OpenAPI example and UI guidance agree. See
[Vision-only worker receipt](../audits/IRIS_3B_VISION_ONLY_PUBLIC_WORKER_CPU_AUDIT_2026_10.md).
Broader combinations, official-weight GPU and owner UI remain pending.


### Vision source changes on resume (2026-10-12)

Full reference resume preserves all checkpoint Vision tensors, frozen or learned;
the separate source is an initializer with compatibility validation. Frozen
LoRA/ReLoRA/Standard/LLLite Control resume refuses changed Vision weight identity.
Real CPU workers verify checkpoint preservation or refusal without advancing
metrics/artifacts, plus manager/coordinator cleanup. API detail/status preserve
the diagnostic; TrainingList/TrainingMonitor expose failed-run reasons and a new
start clears the previous error. See [source-change worker receipt](../audits/IRIS_3B_VISION_SOURCE_CHANGE_WORKER_CPU_AUDIT_2026_10.md).
Official code, Iris weights and Qwen3-VL-4B-Instruct cards were reconfirmed as
Apache-2.0. Broader GPU/compositions, source restore-and-retry and owner UI remain
pending.


### Frozen Vision recovery worker acceptance (2026-10-12)

LoRA/ReLoRA/Standard/LLLite now have a real-worker recovery receipt: restore the
original source after the identity refusal, start the same run without editing,
stop at4 and resume latest to6. Error detail/status clear, original artifacts
remain intact and loss steps stay contiguous. Four CPU cases pass (16 worker
launches). See [recovery receipt](../audits/IRIS_3B_VISION_SOURCE_RECOVERY_WORKER_CPU_AUDIT_2026_10.md).
This closes the earlier source restore-and-retry CPU gap for these fixtures;
official GPU, broader combinations and owner UI/build remain pending.


### BF16 reference Full CPU acceptance (2026-10-12)

Six actual trainer cases cover Vision-only, Vision+decoder and mixed DiT/decoder/
Vision scopes, with BF16 weights/training/export and autocast off/on. Exact CPU
checkpoint/optimizer/EMA/RNG continuation and learned-reference generation pass.
See [BF16 receipt](../audits/IRIS_3B_BF16_REFERENCE_CPU_AUDIT_2026_10.md).
Owner run176 was active; official CUDA, public BF16 workers, broader compositions
and owner UI/build remain pending.


### Saved summary Full base → additive LoRA (2026-10-12)

The earlier refusal is superseded: Full summary weights stay frozen and LoRA
trains a separate zero-output summary payload. Generation and resume validate
the recorded summary-base identity. Six adapter families, native/residual/hybrid
partition continuation and a genuinely trained native Full-to-LoRA lifecycle
pass CPU checks; OpenAPI/API and UI guidance agree. See
[additive-base receipt](../audits/IRIS_3B_GLOBAL_ADDITIVE_BASE_CPU_AUDIT_2026_10.md).
Official GPU, public workers, packed conversion/reference combinations and owner
UI/build remain pending.


### Packed saved summary bases (2026-10-12)

A 26-case CPU matrix accepts INT8/ConvRot/FP8 E4M3/E5M2 original summaries with
separate floating additive payloads. Direct LoRA/LoHa/LoKr and native/residual/
hybrid shared LoRA continuation, plus native training-time FP8 companions, pass.
The summary output layer is genuinely packed; frozen bytes and matching converted
base identity are verified. See [packed summary receipt](../audits/IRIS_3B_GLOBAL_PACKED_BASE_CPU_AUDIT_2026_10.md).
Official GPU, BF16 packed compute, public workers, reference/swap compositions and
owner UI/build remain pending; earlier packed-composition CPU pending notes are
superseded only for this matrix.

### Saved-summary inspection and settings (2026-10-12)

The rewiring inspection endpoint now reports saved Iris summary dimensions and
storage from headers, including floating/packed single/sharded checkpoints.
The editor displays them; the training panel offers an explicit setting action
and dimension mismatch notice. New CPU inspection tests: 25 pass; existing
inspection/packed-summary regression tests: 32 pass. Frontend syntax/static review
passes; owner build/type-check/browser remain pending. See
[inspection receipt](../audits/IRIS_3B_GLOBAL_INSPECTION_CPU_AUDIT_2026_10.md).

### Native region stochastic depth (2026-10-12)

Native Full/LoRA and Standard/LLLite region training now share one full-canvas
drop mask, including Control branch and seam replay. A Standard no-grad branch
dispatch mismatch was fixed from the independent gradient oracle. New 32-case
CPU matrix and existing region/stochastic-depth/Control regressions pass; native
global-summary updates, public configuration restoration and actual continuation
are included. Residual/hybrid and the other refused region combinations remain
pending, as do official GPU and owner frontend acceptance. See
[region dropout receipt](../audits/IRIS_3B_PARTITION_STOCHASTIC_DEPTH_CPU_AUDIT_2026_10.md).

### Full-image region regularization (2026-10-12)

SNR/Energy/both now use the original full-image statistic losses on reconstructed
RGB, reusing full-canvas derivative and sequential region replay. A second pass
per region is required, shared with seam replay when both are active. CPU oracles
and actual native/residual/hybrid Full/LoRA, Standard/LLLite, dropout/global-summary
subsets are recorded in the [regularization receipt](../audits/IRIS_3B_PARTITION_REGULARIZATION_CPU_AUDIT_2026_10.md).
API/OpenAPI/frontend help is synchronized. This supersedes earlier region
regularization pending notes; the remaining refused region combinations and
official GPU/owner frontend acceptance remain pending.

### Full-image region crop loss (2026-10-12)

RGB crop loss now chooses one rectangle on the full reconstructed image with the
existing MSE/L1/YCbCr DC/LPIPS metrics and shifted-sigma SNR band. The auxiliary
canvas derivative and sequential replay are shared with seam/regularization; the
final RNG snapshot includes crop selection. CPU oracles, cached LPIPS, actual
native/residual/hybrid Full/LoRA, Standard/LLLite and global-summary subsets are
in the [crop receipt](../audits/IRIS_3B_PARTITION_CROP_LOSS_CPU_AUDIT_2026_10.md).
API/OpenAPI and both frontend panels are synchronized. This supersedes earlier
region crop pending notes; other refused combinations, official GPU and owner
frontend acceptance remain pending.

### Control saved-summary settings (2026-10-12)

Control now inspects saved RGB summaries and explicitly applies their dimensions
while preserving region/DiT ownership settings. The resolved Control method is
recorded before Iris checkpoint preflight, correcting public region admission.
See [Control settings CPU](../audits/IRIS_3B_CONTROL_GLOBAL_SETTINGS_CPU_AUDIT_2026_10.md). Official GPU and owner frontend acceptance remain pending.

### Public Control inherited topology and editor (2026-10-12)

Standard/LLLite Control now shares topology inspection, inherited graph/preview
and header retry with Full/LoRA. Matching explicit topology assertions can be
saved and restored through the public path; validation is model/method scoped.
Control configure is refused consistently: save a new Full base before learning
Control on that structure. See [public topology CPU](../audits/IRIS_3B_CONTROL_PUBLIC_TOPOLOGY_CPU_AUDIT_2026_10.md). Official GPU and owner frontend acceptance remain pending.

### Native region folded BlockSkip (2026-10-12)

Native Full/LoRA and Standard/LLLite now carry resolved folded configuration
through each region and full-canvas auxiliary preparation/replay. Scope includes
core gradient oracles, crop/regularization/seam, actual continuation and API aliases.
See [region BlockSkip CPU](../audits/IRIS_3B_PARTITION_BLOCKSKIP_CPU_AUDIT_2026_10.md). This supersedes earlier native region BlockSkip refusal notes; remaining region
REPA/TREAD/Block Swap, residual/hybrid folding, GPU and owner UI remain pending.

### Native region TREAD (2026-10-12)

Native Full/LoRA and Standard/LLLite reuse one local route per region through
primary and auxiliary replay. Per-region active spans are excluded from shared
stochastic depth; mixed/no-op regions retain correct ordinary dropout. See
[region TREAD CPU](../audits/IRIS_3B_PARTITION_TREAD_CPU_AUDIT_2026_10.md). This supersedes earlier native
region TREAD refusal notes. Region REPA/Block Swap, routing residual/hybrid,
folded combinations, official GPU and owner UI remain pending.


### Region REPA and current main review (2026-10-12)

Full/LoRA and Standard/LLLite now align area-weighted core taps against one full
teacher grid on native/residual/hybrid. Projector ownership, saved sidecars and
latest optimizer restoration are reused; API/OpenAPI and frontend help agree.
The [region REPA receipt](../audits/IRIS_3B_PARTITION_REPA_CPU_AUDIT_2026_10.md)
supersedes earlier region REPA refusal notes. Block Swap/fused backward,
extended compositions, official GPU and owner UI remain pending.

Read-only main review: HEAD `7d24f2933e2fbfeb6c39ce16bd625a2d5564e375`, only the
preexisting untracked cache. Eight newer rewiring commits are not ancestors of
this Iris branch. In particular `25ce07eb` introduces declarative full-rank
boundary fusion across modules/spec/API/editor; `d78be0e7` adds deterministic
multi-grid recipes/provenance; `1e85d2e7` wires those recipes for Anima/Ming/Qwen;
`81da6cdc` adds the measured Anima full-width candidate. Earlier prototype
commits are `bede3ecd`, `cb1b4ad4`, `a45853c1`, `a1a14f9c`. These need a separate
integration/compatibility pass for Iris, including parameter/optimizer/artifact
ownership and region REPA tap restoration. No main work or commit was changed.


### Fixed current-main U-Net integration (2026-10-12)

The previously identified newer main work is now merged at `7d24f293` into Iris
parent `4ad50846`. Overlapping fusion, multigrid/defaults, CPU offload, source/
export and editor paths preserve both owners' contracts. The measured Anima
candidate remains opt-in and absent for Iris. Full-rank region REPA and actual
four-method projector continuation have additional CPU evidence. See
[main merge CPU](../audits/IRIS_3B_MAIN_UNET_MERGE_CPU_AUDIT_2026_10.md).
The main checkout remains unchanged. Official GPU, extended compositions,
public worker/live network and owner frontend gates remain pending.


### Iris region Block Swap follow-up (2026-10-12)

Native/residual Full/LoRA and Standard/LLLite region training now uses host
gradient accumulation with fixed weights until the conventional optimizer
boundary. MNT/GAS save/latest continuation and token-threshold full-frame
fallback have mutable CPU-engine receipts. Public Control memory forwarding
and frozen U-Net checkpoint replay are corrected. The Full REPA oracle now
unfreezes the entire body; earlier body-gradient evidence is superseded by its
strengthened rerun. See [CPU receipt](../audits/IRIS_3B_PARTITION_BLOCK_SWAP_CPU_AUDIT_2026_10.md).
Extra host buffers/blocking copies are required; AdamW/groups0 is the tested
optimizer scope. Hybrid/fused remains refused; physical CUDA, broader
compositions and owner UI acceptance remain open.


### Iris native folded-region swap follow-up (2026-10-12)

Native Full/LoRA and Standard/LLLite permit Folded BlockSkip with region Block
Swap using the conventional host-gradient accumulation path. Full/Control
stitched-core gradients and auxiliaries, MNT/GAS and threshold continuation,
summary/REPA updates and public setting restoration have bounded CPU evidence.
See [folded swap audit](../audits/IRIS_3B_PARTITION_FOLDED_BLOCK_SWAP_CPU_AUDIT_2026_10.md).
Non-region/foreign folded swap, residual/hybrid folding and fused region updates
remain refused. Host RAM/blocking copy costs persist; physical CUDA, broader
compositions and owner frontend acceptance remain pending. UI help is corrected.

## Packed region Block Swap acceptance (2026-10-12)

Four packed source formats now have native/residual Full/LoRA and native folded
CPU continuation evidence. Full explicitly materializes lossy floating weights;
LoRA retains frozen bytes. Native runtime FP8 conversion, MNT2/GAS2 save2→4,
checkpoint generation and exact adapter restoration on success/exception are
verified. See [packed swap audit](../audits/IRIS_3B_PARTITION_PACKED_BLOCK_SWAP_CPU_AUDIT_2026_10.md).
Physical CUDA, Control/reference/summary compositions and owner UI remain open.

## Packed Control region swap and UI recovery (2026-10-12)

Standard/LLLite now have four-format packed native/residual and native folded
CPU save/latest and generation evidence with REPA, crop and regularization.
Frozen base bytes remain unchanged; Standard writes back its trainable branch
and LLLite correctly has no base D2H writes. Iris UI explains region constraints
and offers explicit schema-default recovery for a carried H2D-only=true flag.
See [packed Control swap audit](../audits/IRIS_3B_PARTITION_PACKED_CONTROL_BLOCK_SWAP_CPU_AUDIT_2026_10.md).
Physical CUDA, broader compositions, full workers and owner UI remain open.

## Packed Control swap numerical continuation (2026-10-12)

Four packed formats and Standard/LLLite native/residual/native-folded profiles
now compare separate step2→4 resume with a continuous step4 shared-trainer run.
Control/projector, optimizer/scheduler and Python/PyTorch RNG match within the
stated CPU scope. Older optimizer sidecars are explicitly retained.
See [Control continuation audit](../audits/IRIS_3B_PARTITION_CONTROL_SWAP_CONTINUATION_CPU_AUDIT_2026_10.md).
Physical CUDA, broader compositions/full workers and owner UI remain open.

## Common REPA auxiliary acceptance correction (2026-10-12)

Full/LoRA actual-projector helpers now initialize configured regularizers and
forward crop arguments to train. Public Standard/LLLite region helpers verify
positive crop/SNR/Energy execution, including native/residual/hybrid and scoped
swap/folding. Earlier constructor-only auxiliary claims are corrected;
production runner already had the wiring.
See [common REPA auxiliary audit](../audits/IRIS_3B_COMMON_REPA_AUXILIARY_CPU_AUDIT_2026_10.md).
Physical CUDA, broader compositions/full workers and owner UI remain open.

## Training memory recipe UI recovery (2026-10-12)

Iris memory settings now offer explicit checkpointing enable and region groups
schema-default reset, alongside H2D-only recovery. Canonical/legacy region flags
are recognized; readiness/loading guards and restored fields are preserved.
Region optimizer help now describes conventional groups0 updates. Served API
defaults and actual TSX predicates/callbacks pass16 Node cases; related runtime
regression passes17 Python cases.
See [memory UI recovery audit](../audits/IRIS_3B_TRAINING_MEMORY_UI_RECOVERY_AUDIT_2026_10.md).
Owner build/type-check/browser and physical CUDA extended acceptance remain open.

## Inspected Block Swap count (2026-10-12)

Iris UI uses inspected main/enabled-pixel counts and count-1 bounds, replacing
the fixed30 estimate. Stale/missing metadata has no guessed bound/percentage;
non-editor methods use scoped header inspection with cancellation/error/retry.
Backend stream widths/counts and preset selection honor pixel.enabled=false.
Six actual single/sharded package responses feed the TSX/helper tests;63 related
Python regressions and the final focused2 tests pass.
See [inspected count audit](../audits/IRIS_3B_INSPECTED_BLOCK_COUNT_UI_AUDIT_2026_10.md).
Owner build/type-check/browser and physical CUDA extended acceptance remain open.

## Patch-only RGB runtime acceptance (2026-10-12)

Pixel-disabled layouts now have12 Math SDPA FP32 CPU Full/LoRA native/residual/
hybrid and supported swap/folding cases: positive crop/SNR/Energy, MNT2/GAS2
save2→4 versus continuous state, checkpoint/LoRA generation through3 solvers,
source/mask preservation and sampler cancellation. Default CPU attention hybrid
Full exceeds the unchanged3e-7 continuation bound at3.3155e-7; it remains open.
See [patch-only CPU audit](../audits/IRIS_3B_PATCH_ONLY_TRAINING_CPU_AUDIT_2026_10.md).
Physical CUDA, packed/Control/reference/summary compositions and owner UI remain
open. Production attention/defaults are unchanged.

## Resident region optimizer guidance (2026-10-12)

UI now scopes CPU-capable optimizer requirements to active region Block Swap;
resident region updates use conventional backward/groups0 and the selected
optimizer device contract. Eight Full/LoRA canonical/legacy GPU-optimizer
request/YAML/preflight restoration cases pass without GPU updates. Related25
Python tests and16 served-default frontend cases pass.
See [resident optimizer UI audit](../audits/IRIS_3B_RESIDENT_REGION_OPTIMIZER_UI_AUDIT_2026_10.md).
Owner UI/build and physical GPU optimizer acceptance remain pending; owner
main GPU training is active. No production optimizer/default changes are made.

## Short native model inspection (2026-10-12)

Valid short native layouts now return physical inspection metadata without
requiring a configurable U-Net. initial_spec/hybrid_default_spec are null
when streams cannot satisfy existing topology bounds. OpenAPI/type parity and
editor null guards preserve native inspection and restored recipes. Depth1/2/3
with pixel on/off, actual header responses and TSX logic pass58 regressions.
See [small inspection audit](../audits/IRIS_3B_SMALL_NATIVE_INSPECTION_CPU_AUDIT_2026_10.md).
Owner UI/build and broader runtime/GPU acceptance remain open; topology minimum
and protected boundaries are unchanged.

## Loaded quantized export job (2026-10-12)

The shared API job now uses the strict Iris native writer for all four packed
formats, retains owned learned conditioner bundles and publishes only new
destinations. CPU API/round-trip/failure evidence passes135 tests plus12 subtests;
five actual TSX callback/count/error tests pass. Earlier UI export job pending
notes are superseded. Owner UI/build and official-weight GPU export remain open.
See [export job CPU audit](../audits/IRIS_3B_QUANTIZED_EXPORT_JOB_CPU_AUDIT_2026_10.md).

## Owned runtime FP8 decoder export (2026-10-12)

Ordinary and reference learned bundles now export a floating snapshot of the
runtime E4M3/E5M2 decoder without changing live packed modules. Eight FP32/BF16
CPU job reloads preserve exact decoder outputs; three policy/scale failures leave
no artifact. The combined suite passes146 tests plus12 subtests. The earlier
packed-decoder export refusal is superseded for this dequantized runtime scope.
Larger floating bundles and CPU staging are explicit; official CUDA/resource
measurements and owner UI/build remain pending.
See [runtime decoder export audit](../audits/IRIS_3B_RUNTIME_DECODER_EXPORT_CPU_AUDIT_2026_10.md).

## Packed export topology and CPU alignment (2026-10-12)

Actual API exports now cover native/residual/hybrid, four packed formats and
learned global summary on/off. Exact stored state/declarations and72 sampler
comparisons pass, with measured zero output difference in these CPU fixtures.
The loader repairs an unaligned floating Linear view discrepancy amplified by
ConvRot activation rounding, copying only affected packed-artifact CPU Linears.
The combined export suite passes162 tests plus12 subtests. Official CUDA, memory
measurements and owner UI/build remain open.
See [packed export topology audit](../audits/IRIS_3B_PACKED_EXPORT_TOPOLOGY_CPU_AUDIT_2026_10.md).

## Hybrid region Block Swap (2026-10-12)

Full/LoRA and inherited Standard/LLLite hybrid region recipes now admit Block
Swap with conventional backward/groups0 and no encoder replay. CPU gradient,
MNT/GAS/optimizer latest, REPA/crop/regularizer and four-format packed subsets
pass121 tests across the stated runs;14 frontend inspection/recovery tests pass.
Legacy aliases are preserved through API/YAML/edit without injecting omitted
canonical defaults. Earlier hybrid refusal notes are superseded for this scope.
Standalone non-region swap, replay/ReLoRA/folding/fused updates remain refused.
Physical CUDA and owner UI/build remain open.
See [hybrid swap CPU audit](../audits/IRIS_3B_PARTITION_HYBRID_BLOCK_SWAP_CPU_AUDIT_2026_10.md).

## Hybrid packed Control numerical continuation (2026-10-12)

Eight Standard/LLLite hybrid cases cover four packed formats, MNT2/GAS2,
REPA/crop/SNR/Energy and six streamed blocks. Step2 explicit cross-directory
resume to4 matches continuous step4 Control/projector/optimizer/scheduler at
the existing3e-7 bound; Python/PyTorch RNG and frozen base bytes match exactly.
The earlier hybrid numeric-continuation pending note is superseded. Physical
CUDA, official-weight quality/resources and owner UI/build remain pending.
See [hybrid Control continuation audit](../audits/IRIS_3B_HYBRID_CONTROL_SWAP_CONTINUATION_CPU_AUDIT_2026_10.md).

## Full-frame hybrid Block Swap (2026-10-12)

Full/LoRA and inherited Standard/LLLite now use host gradient accumulation with
region disabled, conventional CPU-capable optimizers and groups0. Four packed
formats have actual update/continuation evidence.116 unique backend cases and18
frontend helper/callback cases pass across the stated runs. Saved topology is
resolved during Control preflight and UI inspection; default/readiness/error
guards retain valid recipes. The old region-enable requirement is superseded.
Replay/ReLoRA/folding/fused updates, physical CUDA and owner UI/build remain
refused or pending as specified.
See [full-frame hybrid swap CPU audit](../audits/IRIS_3B_FULLFRAME_HYBRID_BLOCK_SWAP_CPU_AUDIT_2026_10.md).

## Accumulated Adafactor and floating CPU alignment (2026-10-12)

Iris region and full-frame hybrid Swap now use ordinary Adafactor updates with
groups0; automatic fused selection no longer rejects this CPU-capable optimizer.
Floating CPU Linear checkpoint views receive the same alignment repair as
packed loads, resolving a residual Full continuation discrepancy without changing
optimizer algebra, attention or numerical bounds.83 backend and20 frontend
cases pass. Actual clipping guidance, inherited topology and old fused policies
are preserved. CPU-copy cost and physical CUDA/precision/owner UI acceptance
remain open.
See [accumulated Adafactor CPU audit](../audits/IRIS_3B_ACCUMULATED_ADAFACTOR_CPU_AUDIT_2026_10.md).

## Patch-only default CPU attention (2026-10-12)

The floating CPU Linear alignment repair also resolves the earlier default
attention hybrid Full continuation gap at the unchanged3e-7 bound.14 Full/LoRA
patch-only default-attention cases include hybrid Swap, positive crop/SNR/Energy,
MNT2/GAS2, saved generation with three samplers, masks and cancellation/rollback.
The combined default/inspection/rewiring suite passes45 tests. No Math SDPA is
forced, and production defaults remain unchanged. Physical CUDA, extended
compositions and owner UI/build remain pending.
See [patch-only default CPU audit](../audits/IRIS_3B_PATCH_ONLY_DEFAULT_CPU_AUDIT_2026_10.md).

## Hybrid conventional Swap EMA (2026-10-12)

AdamW/Adafactor with region off/on now has19 EMA CPU cases across Full/LoRA and
public Standard/LLLite Control. Update cadence, named FP32 shadows, complete
EMA generation artifacts and shadow/counter optimizer continuation are checked
with unchanged bounds. Control uses ConvRot, MNT2/GAS2 and auxiliary losses.
This adds scoped evidence; production EMA/default/API/frontend are unchanged.
Physical CUDA/precision, other formats/components and owner UI/build remain open.
See [hybrid Swap EMA CPU audit](../audits/IRIS_3B_HYBRID_SWAP_EMA_CPU_AUDIT_2026_10.md).

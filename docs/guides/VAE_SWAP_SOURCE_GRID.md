# Native-codec VAE swap and parent-token U-Net

`vae_swap_token_policy: preserve_nd` is the default for new swaps. The replacement
VAE owns the diffusion state's channels, spatial compression, normalization and
frame/hop policy. N adjustment happens **inside the backbone**, without changing
that codec state. Native block widths D are retained. `target_native` omits hidden
grid adjustment. `dit_rewiring_mode: inherit` still means no new pooled regions.

This supersedes the v3 default introduced in `be977663`. Existing v3 declarations
remain inspectable, but runtime codec facades refuse source-grid diffusion states;
they need an explicit conversion before training or generation. Saved native v1/v2
artifacts keep their declared behavior. No run or checkpoint is silently migrated.

An independent channel-layout option now selects native target-channel IO for
fresh paired swaps. Fresh Anima additionally fits an R-free clean readout; saved
artifacts keep their declared prediction behavior. This does not change the
diffusion-state or hidden-grid contract; see
[VAE_SWAP_TARGET_CHANNEL_IO.md](../decisions/VAE_SWAP_TARGET_CHANNEL_IO.md).
Legacy channel layouts are restore-only for new paired swaps.

## Geometry and initialization

Let S be the source codec scale times effective source patch, and T the target
codec scale times model patch. Native target patch grid `(h,w)` is converted to
hidden grid `(h*T/S,w*T/S)`. A valid physical canvas therefore retains the source
spatial token count. Joint-attention text/reference tokens receive the same number
of copies as image tokens; otherwise their softmax mass would change. Parent
positions and key/query visibility are copied with them. D does not change.

`ParentGrid` owns this ratio and its divisibility checks. The alignment declaration
stores `hidden_grid`; transformer topology stores the same `parent_grid`. Neither
field changes external latent C/H/W. `model_grid_alignment` converts cumulative
hidden pooling divisors back into native codec tile boundaries.

For integer expansion, initialization repeats each parent hidden vector. New local
input and phase parameters start at zero. Native prediction rows remain available:
the image IO port uses phase readout instead of truncating target codec channels.
Anima's verified v2 2x2 lift retains its existing parameter names, arithmetic and
parent-average/nearest transport. Other ratios use the common IO and block runtime.

Parent copies are initially identical. Average pooling a complete parent group,
running the middle blocks once, and restoring their residual by nearest expansion
therefore preserves the flat lifted prediction, to floating-point accuracy. No
teacher replay or zero gate is needed. Learned local/phase features can subsequently
differentiate children; their residual skip reaches the native codec head.
Generic ports multiply the zero local path by fixed nonzero-mean phase carriers.
This breaks the training symmetry of identical children without changing their
initial values; a backward/update test verifies that their features diverge.

When tokens are independent (equal strides, contraction, fractional ratios, or
pooling below the parent resolution), coarse execution is **approximate**. Pooling
and a nonlinear attention block do not commute in general. New native presets
execute the coarse path immediately. Optional offline calibration and held-out
generation review assess preserved outlines and pretrained knowledge, allowing
subsequent fine tuning. Exact original-stream replay is an explicit, costly
option rather than the default. Saved topologies retain their selected behavior. See
[native initialization](../decisions/NATIVE_UNET_OUTPUT_INITIALIZATION.md).
Codec calibration does not establish original-VAE zero-shot equivalence.

## Execution ports

| Port | Native state / hidden transport |
|---|---|
| Anima, Flux2, Krea2, Lens, Ideogram4, Z-Image, Qwen-Image 2.1, Ming | Native latent IO, parent image grid, joint condition copies and native patch readout |
| MOSS-Image | C-outer packed 2x2 native target latents, calibrated flow boundaries, parent image grid with image-first RoPE and variable text-prefix transport; tiny Full export/reload/resume and adapter inheritance verified on CPU/CUDA; official-weight swap quality remains unaccepted |
| MiniT2I | Migrated native patch convolution, parent coordinates inside image/text RoPE, native output patches |
| SenseNova | Generation decoder hidden lift; immutable understanding KV copied per parent phase; understanding execution remains native |
| SD1.5, SDXL, Chimera | Fine outer convolutional features, phase-wise convolution, native coarse middle and native output grid |
| LTX-2, MiniMax-H3 | Frame-local spatial hidden lift; codec's temporal clock stays native; auxiliary audio retains its native clock |
| ACE-Step | Native replacement hop, one-dimensional hidden parent grid, source-hop positions and native audio output length |

Video spatial N is specified per native target frame; differing codec frame clocks
are not forced into the source clock. ACE's temporal N is adjusted independently.
Generation-only/non-codec training paths do not gain new swap capabilities.

The shared initializer consumes the architecture's native config, topology port
and latent IO declaration. A future architecture needs its block callback, native
coordinate/mask context and codec boundary; it can reuse ratio validation, zero
initialization, prefix transport, pooling, residual restore and artifact validation.
Hybrid learned topology remains opt-in. Anima/Qwen/Ming can add zero-output
SDXL-like modules to the selected residual parent topology while retaining its
regions and operators; see [the hybrid option](HYBRID_UNET_SSDIT.md#native-codec-parent-u-net-option).

## Noise and prediction contract

Training and generation predictions depend only on `(x_t,t,c)`. New Gaussian
corrections use v2 estimated input/output noise from the calibrated `RadialNoisePrior`.
Every velocity/epsilon/v output receives the current native x_t and actual path
coefficients. x0 output uses the affine clean boundary. Chimera retains its linear,
endpoint-residual and polar prediction contracts.

Pixel-base MiniT2I/SenseNova patch corrections use `patch_noise_estimate`, including
their actual scaled-noise coefficient. The prior is captured in the bounded paired
calibration pass and saved with the bridge. Teacher image/noise tensors are not
runtime inputs. Saved legacy exposure-noise declarations retain their explicit
legacy requirements rather than being reinterpreted as estimated contracts.

For partitioned Anima, estimates are still computed on the full noisy canvas and
cropped for both bridge directions. Hidden pooling alignment and codec convolution
halo are applied to tile inputs. VAE decode tiling is independent of DiT tiling.

## Cost and restoration

For Anima → Qwen VAE at 1472x896, the diffusion state is `64x56x92`. Flat preserved
hidden N is 5152 at D=2048; the verified U-Net uses `[5152]*2 + [1288]*24 + [5152]*2`.
Its block token budget is 35.7% of the full source-density flat model; the quadratic
self-attention token budget is 19.6%. These are operation-count ratios, not an
end-to-end latency prediction. Each of the 28 blocks executes once from step zero.

Parent parameters are structural full-parameter weights, installed before optimizer
construction and checkpoint loading. Strict readers reject missing/nonfinite parent
weights. An adapter cannot create this structure on an unequipped base checkpoint.
Anima split IO restores parent hooks after replacing projection modules. SenseNova
includes the generation parent parameters in its optimizer scopes. SD exports parent
weights beside bridge weights, outside the CompVis native-key conversion.

The optional local refiner remains off by default. Its existing explicit removal
path is unchanged; loading its historical equipped checkpoint does not attach it to
fresh swaps. Generic parent layouts do not silently enable an unsupported refiner.

## Verification

See [native parent audit](../audits/VAE_SWAP_NATIVE_PARENT_20261017.md) and
[Anima parent U-Net training](ANIMA_PARENT_TOKEN_UNET_TRAINING.md). CPU integration
tests exercise native forwards/backward, media/reference conditions, immediate
coarse execution, calibrated defaults, native codec shapes and artifact reload.
Real-weight Anima → Qwen parity compares the accepted v2, flat parent lift and
production U-Net against `a9f88584`; it does not claim exactness for approximate
pooling or predict the quality of an untrained swap between arbitrary codecs.

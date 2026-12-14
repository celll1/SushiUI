# Iris-3B upstream

Source: https://github.com/speridlabs/iris-3b
Revision: a8d15239dea469aba042cfa56ca3bb4e450d5ebc
License: Apache-2.0; original LICENSE and NOTICE are preserved here.

Vendored model, neural layers, flow, text and downstream implementations retain
upstream numerics. Imports use `core.models.iris_3b.vendor` instead of `iris3b`.
The upstream distributed trainer, dataset and optimizer are not vendored; SushiUI
owns the training loop and adapter subsystem. `config.py` retains upstream typed
model/flow definitions; public API defaults belong to api/param_defaults.py.

`models/dit.py` adds optional native training-only patch-trunk stochastic depth
and image-token routing.
It samples outside activation-checkpoint regions and rescales both streams' residuals.
The pixel stack is unchanged; default/off/eval forwards retain upstream numerics.
SushiUI owns its RNG checkpoint record in `training_rng.py` outside this vendor tree.

Routing gathers image tokens and their RoPE rows together, retains every text
token, and scatters image tokens back before pixel refinement. Stochastic depth
excludes the routed span. Selection is outside checkpoint recomputation; inference
and default forwards do not route tokens. Both features share the RNG record.

Trunk checkpoint regions may be limited to a training-configured prefix; pixel
regions retain the global policy. Mutable-swapped trunk blocks always retain
checkpointing. The same prefix resolver is used by SushiUI rewired forwards.


`text/qwen3_vl.py` restricts tokenizer/model loading to local files. Generation
encoder overrides reuse the native template and selected-layer conditioning;
SushiUI owns header preflight and atomic selection outside the vendor tree.

Checkpointed trunk/pixel regions dispatch through SushiUI `checkpointing.run_region`.
Optional saved-tensor CPU storage preserves native recomputation and RNG ownership.
Pinned mode uses blocking packing and non-blocking restoration; defaults stay native.

Native training forwards may dispatch a two-stream folded trunk through SushiUI
`blockskip.folded_trunk`; dropout masks are replayed and pixel refinement stays
outside the fold. Eval forwards retain the original complete trunk.


`models/dit.py` accepts optional Iris partition patch-canvas geometry. SushiUI
selects both trunk and PiT rotary rows from the full-canvas tables; omitted
geometry retains native behavior. Partition training dispatch remains outside
this vendor tree. This changes the attention canvas for local regions and is
not an assertion of full-frame attention equivalence.

The optional SushiUI RGB global-summary adapter adds a zero-initialized residual
before trunk attention. PiT consumes the resulting trunk conditioning. Region
forwards carry full noisy pixels explicitly in immutable partition input; no
mutable model context is used. Public training enablement remains gated.

The optional SushiUI control context receives native noisy pixels, time and
text so an independent Standard DiT branch can produce zero-initialized
image-block residuals. Omitted contexts retain native forwarding.

The optional SushiUI `block_capture` callback exports native main/PiT image
block outputs after checkpoint regions. Standard control uses these explicit
outputs; backward replay does not depend on temporary block hooks.

`models/dit.py` embeds text through `_embed_text` (upstream code, moved). When
SushiUI arms `_iris_negative_attention` for one inference forward, it appends
the negative and empty-prompt texts, each embedded the same way and with its own
text RoPE positions; SushiUI's attention dispatch then routes trunk attention.
Unarmed forwards retain native behavior.

SushiUI native Control training marks its frozen eval-mode base for requested
checkpoint replay under enabled autograd. No-grad inference and other eval models
retain no checkpoint regions. Other training features have independent gates.

SushiUI native Control TREAD uses one sorted image-token index set for the frozen
base, LLLite condition features and Standard's independent DiT branch. Routed
trunk residuals retain that sparse geometry; PiT residuals return to the full
grid. Eval/no-grad Control calls retain every token and draw no routing RNG.
The shared-index keyword is optional and does not change the upstream API path.

SushiUI native Control stochastic depth draws a trunk drop mask once and shares
it with the independent Standard branch. Protected and TREAD-routed blocks
always execute; other retained block deltas share the inverted keep scaling.
The frozen eval base activates this policy for a training Control context under
autograd or an explicitly supplied shared mask, including no-grad seam replay.
Ordinary no-grad/eval Control sampling retains every block. The private
shared-state keyword is appended to preserve existing positional arguments.

SushiUI native Control can fold the same base/Standard trunk spans. The full
controlled pass captures all declared image-block outputs without gradients;
replay replaces middle outputs with trainable captures and preserves full-pass
RNG. The detached prefix/suffix keep identity gradient bridges, including the
Control contributions. PiT and inference retain complete native execution.


The Qwen text encoder exposes one optional component-retention hook. The native
language-only encoder still discards Vision; the separate reference encoder
retains the shared multimodal parent without loading a second decoder. Public
Vision/reference training remains gated until artifact and runner integration.

Explicit region TREAD indices also activate Standard Control routing during
no-grad canvas preparation; ordinary eval sampling without explicit indices
retains every token.

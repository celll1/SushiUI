# Iris hybrid region Block Swap CPU audit (2026-10-12)

Iris hybrid region training now accepts Block Swap for Full/LoRA and inherited
Standard/LLLite Control with conventional backward and zero optimizer groups.
Encoder-prefix replay, hybrid ReLoRA swap, folded hybrid graphs and standalone
non-region hybrid swap remain refused. A token-threshold full-frame fallback
inside the admitted region recipe is supported. Existing CUDA/checkpointing/
mutable H2D-D2H/CPU-capable optimizer requirements still apply.

Resident spatial and skip parameters retain normal gradients; streamed block
parameters use the existing region host-accumulation context. No offloader,
optimizer algebra or transfer implementation is replaced. The common gate now
admits this Iris path while retaining the existing Anima and other-architecture
boundaries. OpenAPI, runtime field descriptions and frontend notices are updated.
An Iris Pydantic rewiring check previously included omitted canonical defaults
and conflicted with explicit legacy aliases. It now validates explicitly provided
fields, whose missing values resolve from central defaults. Explicit conflicts
remain errors; request/YAML/edit round-trips preserve the recipe.

CPU evidence (repository virtualenv and CUDA-init stubs):

- Eight gradient comparisons use real mutable CPU rings1/2: main/PiT, resident
  hybrid spatial/skip weights, text/input, REPA projector and both Control kinds
  match the resident oracle, including SNR/Energy auxiliary replay.
- Four actual Full/LoRA MNT2/GAS2 continuous/resumed lifecycle cases cover fixed
  region execution and token-threshold fallback. Two Full/LoRA REPA/crop/
  regularizer runs preserve projector optimizer groups, sidecars and latest.
- Two public Standard/LLLite constructors update, save and restore Control and
  projector optimizer state. This is not continuous/resumed numeric Control parity.
- Four canonical/legacy public requests preserve topology and memory fields
  through generated YAML, checkpoint-contract application and edit restoration.
  Five refusal cases cover region-off, alias conflict, nonzero groups, ReLoRA
  and encoder replay.
- Eight packed Full/LoRA cases cover INT8/ConvRot/E4M3/E5M2, six streamed blocks,
  explicit Full materialization or frozen LoRA bytes, crop/regularizer calls,
  actual MNT/GAS update/save/generation rollback and optimizer continuation.
- Eight packed public Standard/LLLite cases cover all four formats with real
  inherited hybrid layouts, frozen packed planes, REPA/crop/regularizer updates,
  checkpoint generation/mode restoration and latest constructor/optimizer restoration.

The hybrid test module has41 cases. The non-packed module plus native/residual
swap and shared rewiring regressions pass105 tests; the two packed subsets each
pass8, totaling121 successful tests across these runs. Changed backend files pass
py_compile and real API imports without initializing CUDA. Existing frontend
inspection/recovery callback tests pass14; changed TSX/API sources parse cleanly.
Static review checks memory bounds, defaults/readiness guards, preserved loaded
recipes, editor validation, submit/edit flows and API errors. No frontend build
or type-check was run by the agent.

Physical CUDA transfer/ring reuse/memory and official-weight hybrid acceptance,
packed Control numeric continuation and owner UI/build remain pending. CPU rings
exercise real gradient/storage ownership but emulate the CUDA admission/device
contract. Owner run176 and main7d24f293 were left untouched. Earlier hybrid
region Block Swap refusal notes are superseded only for this admitted scope.

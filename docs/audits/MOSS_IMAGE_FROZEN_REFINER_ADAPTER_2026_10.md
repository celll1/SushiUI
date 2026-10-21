# MOSS source-bound frozen-refiner adapter training

MOSS LoRA/ReLoRA/Control can inherit an equipped local refiner while training
their existing scopes. The refiner remains frozen in `base_only`; gradients
through its prediction and restored-grid features remain active. This extends
the previous generation-only adapter/refiner composition and retains Full
ownership of branch creation, parameter updates, resizing and removal.

The decoder-only adapter rebind pending note below is superseded by
[the decoder binding migration acceptance](MOSS_IMAGE_FROZEN_REFINER_REBIND_2026_10.md).
Declared decoded-weight ConvRot inheritance is subsequently accepted in [the packed follow-up](MOSS_IMAGE_PACKED_FROZEN_REFINER_2026_10.md). Other ownership, optimized quantization and streaming boundaries remain separate.

## Configuration and artifact contract

Use `latent_refiner: inherit` with an equipped resident floating DiT. Omitted
mode resolves to `base_only` regardless of the saved Full training mode;
explicit joint/refiner_only refuses. A width override must equal the saved
width. Legacy 128/256 first-attach presets keep their saved profile,
normalization, Parameters and tensor values on inheritance. No branch is rebuilt.
Packed ConvRot/FP8 DiT, runtime FP8 conversion, streaming and training prediction
caches remain separate unaccepted combinations. Decoder-only rebind of these
newly bound adapter artifacts still needs a matching binding migration; current
conversion validates the target before publication and rejects mismatches. Frozen/refiner-only Full keeps
its existing packed and streaming paths. No API defaults or parameters change.

`moss_frozen_refiner` declares format `moss-frozen-refiner-v1`, a canonical
manifest SHA-256 and an exact refiner state SHA-256. Manifest identity includes
the codec, clock, feature tap and topology contract. Configure freezes the
branch; runtime checks frozen ownership/manifest, and checkpoint export
re-hashes weights to reject silent mutation. Refiner Parameters are excluded
from optimizer and EMA ownership. Input checkpointing remains available through
the frozen DiT and refiner for text-only LoRA/ReLoRA scopes as well as body runs.

LoRA/Control headers retain the binding; ReLoRA's exact companion recipe also
contains it. Normal resume requires the declaration when equipped; generation
validates declared bindings before adapter installation or Control placement.
Wrong/missing refiner, altered weights/manifest and malformed declarations refuse.
Explicit weights-only new-run initialization may use an older unbound adapter;
existing unbound generation adapters remain readable under their prior contracts.
Direct Control load/save retains a declared binding and refuses conflicting
replacement metadata. Refiner weights are supplied by the equipped base, not
copied into every adapter checkpoint.

## CPU acceptance

Existing regression: **238 passed**. New primary suite: **89 passed**. Final
ownership/input-checkpoint cases: **26 passed**; legacy-profile cases: **8 passed**;
final refusal/profile/source checks: **14 passed**. Case-identity reconciliation
covers **330 unique passing cases**, with no unresolved failures or skips.
See the CPU receipt（非公開証跡）.

Actual native and Parent-hybrid LoRA/ReLoRA/Control runs cover reference images,
frozen/live language conditioning, ordinary and EMA branches, MNT2/GAS3 pending
continuation, optimizer state and exact frozen-refiner preservation. Saved body
adapters and Control are loaded onto the original source and their predictions
are compared with the trained models. Text-only LoRA/ReLoRA additionally check
native and refiner input checkpoint flags with EMA/pending continuation.

Independent explicit base-plus-feature refiner graphs compare predictions,
input/time/text gradients and all adapter/Control parameter gradients for
LoRA, LoHa, LoKr and floating DoRA, FP32/BF16/FP16, native/Parent-hybrid and
Control off/on. These are numeric oracles, not convergence or image-quality
claims. Actual optimizer acceptance is FP32 ordinary LoRA/ReLoRA/Control;
unlisted algebra/precision/optimizer products remain pending.

Public ASGI create/edit/YAML checks verify omitted-mode resolution for all
three methods. Refusal tests cover invalid ownership/update requests, caches,
streaming, FP8 and changed source bindings. Legacy preset tests reload real
saved 128/256 branches and preserve normalization and weights. Existing Full
refiner, generation conditioning and reference training regression remains green.
Python checks compile changed files and import real API/trainer modules with
CUDA initialization triggers stubbed, asserting CUDA stays uninitialized.

The first fixture incorrectly combined multiple dictionaries through `update`;
the second negative fixture supplied duplicate keyword arguments before reaching
validation. Both fixture errors were corrected and their logs retained. The
legacy-preset review found an implementation issue: profile hints resolve to a
custom label even when width is unchanged. Frozen inheritance now validates
width and retains the saved branch exactly, matching existing inherit semantics.
No numerical tolerances were increased to pass these corrections.

## UI and limits

Method capability advisories and a frozen-source selector expose inheritance.
The source-settings action clears stale Full width/profile requests and selects
base_only explicitly. Imported attach/detach selections remain visible as Full
only; H2D controls are not offered for this resident adapter/refiner scope.
Source review includes defaults, presets, edit/YAML transport, mode resolution,
error and cancellation paths. Existing Full controls are retained.

The first standalone MOSS UI invocation lacked its required TypeScript-path
environment variable. After supplying the installed dependency, an existing
H2D test failed on an obsolete source-string assertion, also absent at baseline
`fd51aae87`. It now evaluates the actual capability expression against LoRA,
Control, Full refiner, ReLoRA and non-MOSS ownership cases; checks were not
suppressed. Common contracts: **63 passed**. MOSS contracts: **67 passed**. Semantic
type-check: **zero diagnostics**. Isolated production build: **exit 0**. No package was installed or upgraded.
Browser interaction and official-model GPU quality/VRAM/speed remain pending.
Servers and production model storage were untouched.

## Probe lifecycle

All synthetic/build roots are registered to
`codex-moss-frozen-refiner-adapter-20261021` before creation. The main checkout's
ignored ledger, CSV and local archive hold configuration, source, tokenizer/input
assets, logs, JUnit reports and embedded checkpoint/optimizer metadata. Only
owner-authorized synthetic tensors and isolated build payloads are selected for
cleanup. Fresh root/path/link/stat/hash and process checks precede individual
removal; protected regular-file hashes are verified afterward.

Cleanup completed across **12 registered roots**: **4,025 files / 3,045,773,227
logical bytes** removed. All 5,684 protected paths remain and 5,681 regular-file
hashes match. Remaining registered payload is 46,489,418 bytes. Metadata from
2,527 safetensor files and 1,054 optimizer files was preserved without read
errors. All twelve roots are refreshed and marked `cleaned`; official models,
other agents' artifacts, serving caches and worktree source were not candidates.

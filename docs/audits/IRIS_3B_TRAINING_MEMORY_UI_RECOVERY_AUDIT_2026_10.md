# Iris training memory recipe UI recovery (2026-10-12)

The training memory panel now exposes explicit recovery for two existing Iris
runtime constraints: Block Swap needs gradient checkpointing, and region
training requires zero optimizer groups. This does not change backend behavior,
API parameters or central defaults.

## Behavior

An Iris recipe with active Block Swap and resolved checkpointing=false shows
an Enable gradient checkpointing button. It changes only that required flag
to true; true is the runtime requirement rather than a new UI default. Unknown
schema state does not produce a false disabled-checkpoint warning.
An Iris region recipe with positive groups shows a schema-default reset button.
The existing central default is zero. Canonical and legacy region flags are
recognized; unsupported alias conflicts still belong to backend validation.
Neither action silently enables region training, changes the optimizer,
rewrites topology or clears other restored settings. Both wait for schema
readiness and refuse changes while loading. Existing H2D-only recovery remains.

The panel previously said streamed trainable weights require fused backward or
fused groups even for Iris region training. Region-specific help now describes
conventional CPU-capable updates with zero groups, bounded AdamW CPU evidence,
native/residual swap and existing hybrid/fused refusal. Physical CUDA memory
and speed remain unverified for those compositions. Full-frame and other
architecture guidance retain their previous scope.

## Evidence

The actual TSX predicates, disabled expressions and callbacks execute through
TypeScript/VM in `frontend/tests/iris-block-swap-recovery.test.cjs`. Eight cases
cover H2D-only recovery, checkpoint explicit/schema state, canonical/legacy
region flags, group counts, single-field actions, schema/loading guards and
region versus full-frame/foreign optimizer help. The served capability-contract
Python test supplies real ASGI training defaults, verifies H2D=false/groups0/
checkpointing=true, compares the existing OpenAPI capability example and runs
the eight recovery cases alongside eight prior capability cases. All16 Node
cases pass with zero skips.

Repo-venv regression:17 Python tests passed in20.18s. This includes the served
frontend contract, seven mutable-memory rejection cases, three block/group
pre-load refusals, two fused-region ownership refusals and four real public
Standard/LLLite native/residual conventional swap/projector continuation cases.
Those runtime cases use the existing CPU-emulated mutable engine and active
crop/SNR/Energy/REPA helpers, not physical CUDA. Changed Python test compiles;
real API/training imports complete with CUDA-trigger stubs and CUDA remains
uninitialized. The only warning is the existing anyio assertion-rewrite warning.

Static review covers field types, central default resolution, restored state,
button type/visibility/loading guards, updateParam's single-field merge, existing
request pass-through and error handling. TS/TSX syntax parsing passes for the
training form, rewiring editor and api.ts. No server starts/restarts or agent-run
frontend build/type-check. Owner build/type-check/browser acceptance remains
open; expression tests do not establish rendered-browser interaction.
Main's checkout is unchanged.

## Subsequent optimizer-scope correction

The CPU-capable qualifier applies to region Block Swap. Resident region updates
need conventional backward/groups0 and follow the optimizer device contract.
Current dynamic help and request/YAML/preflight evidence are recorded in
[resident-region optimizer audit](IRIS_3B_RESIDENT_REGION_OPTIMIZER_UI_AUDIT_2026_10.md). No optimizer capability is added
or removed by this UI correction.

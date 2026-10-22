# Iris reference gradient routing — public training CPU receipt (2026-10-12)

| Surface | Implementation / acceptance |
| --- | --- |
| Public selection | gradient_routing_ve accepts Full/LoRA/ReLoRA/native Control with use_reference_images=true. It remains false by default; active routing without references fails before weights load. API/OpenAPI/default schema and YAML generation agree. |
| Active reference batch | load_rows applies CFG nulls first. If any active reference remains, freeze all decoder parameters for the whole batch, including plain rows, while retaining Vision and RGB/Control gradient paths. Conditioning values are unchanged. |
| Plain/CFG-null batch | With no active images, ordinary decoder gradients remain enabled. Null paths are not opened. |
| Checkpointing and errors | Record/restore decoder parameter flags and checkpoint flags; bypass decoder recomputation only during routed forward. Vision checkpointing remains active. Ownership and pending decoder gradients survive exceptions and routed backward. Official-weight activation cost is unmeasured. |
| No gradient path | Decoder-only routed reference updates with frozen Vision/RGB are refused with a descriptive error. Other batches and selected trainable components retain their normal paths. |
| Optimizer/EMA | Temporary forward freezing preserves permanent parameter groups, ownership and existing accumulated decoder gradients. Full Vision/DiT and adapter/Control update loops use the shared optimizer/save/EMA path. |
| Resume | Reference semantic receipt v2 records the effective routing boolean. Changing routing or tampering with its type is refused before state restoration. Legacy v1 means false; it can resume only with routing false and cannot carry an injected routing field. Generation recipe/artifact identity is unchanged. |
| Frontend | Iris reference panel exposes the routing checkbox and memory/decoder-only semantics. Submission forwards it only with active references. Existing SD selection also reads schema defaults. Controlled checkbox state, YAML edit, startup defaults and cancellation/error ownership were statically reviewed; owner build/type-check is pending. |

Production encoder/ops tests cover referenced/mixed batches with decoder
checkpointing off/on, CFG-null output, decoder-only refusal, exception ownership
restoration and already accumulated decoder gradients. The original prepared
prototype now calls production ops and the production routing context.

Full continuation tests cover referenced/mixed batches × MNT1/GAS1 and MNT2/GAS2,
real positive Vision/DiT updates, unchanged decoder weights, state policy and
exact restored Torch RNG. Full weight equivalence uses the existing Full
continuation bound rtol2e-5/atol1e-6; a mixed MNT1 fixture showed one1.19e-7
FP32 difference and exceeded the earlier3e-8 bound. Decoder freeze stays exact. Four adapter cases cover LoRA, ReLoRA, Standard and LLLite;
frozen Vision, unchanged effective decoder weights and final RGB/adapter/Control
state agree with continuous execution at the same tolerance. ReLoRA uses fixed
training total4 and stop2 before its merge4; the first fixture extended total2→4,
which deliberately changes its LR schedule and failed equivalence. Corrected
adapter cases pass4 in15.94s.

Combined routing/component/reference-resume acceptance passed159 in24.27s;
the first combined run failed20 and passed138 in27.22s. Four new config fixtures
omitted duration, two old component assertions referred to a variable absent in
their scope, and earlier component tests still expected public reference flags
to be refused. These were corrected against the current shipped contract.
All successful parent/child imports keep CUDA uninitialized. Tiny real local
Qwen weights/processors and native Iris CPU models are used; no official-weight
GPU memory, worker/TCP/WebSocket, generation quality or owner UI acceptance is
inferred. Dense Vision remains Full-only; frozen-Vision methods can route into
their RGB/Control branch. External Vision path and separate image encoder support
are still pending. No server was started, stopped or restarted.

Batch-wide follow-up: the shared loop encodes per item. Routing now defers even
single-pass Iris caption encoding until aligned nulls are known, freezes the
whole per-item sequence, and also freezes live sigma-null encoding when another
row retains a reference. The positive referenced/mixed Full cases, shared
sigma-null case and no-gradient-path guard cover these execution branches.
The first batch/null matrix failed2 and passed20 in36.13s (single-pass mixed
routing and an inactive-guidance sigma fixture). The subsequent matrix passed21
and failed1 in40.75s solely on the one-ULP continuation comparison described
above. After using the existing Full numerical bound, the latest combined
routing/component/resume plus Full/LoRA decoder regression passed215 and failed1
in100.87s: that last decoder-only helper forced Vision=true despite a frozen
Vision constructor, so the preload contract refused before the intended guard.
The corrected guard fixture explicitly selects Vision=false and passes1 in1.83s.
These receipts establish216 unique cases across those two runs, not a single
all-green run. Earlier four reference Full/LoRA/ReLoRA/Control suites passed59
in161.57s before the final batch-wide shared-loop refinement; that receipt is
bounded to the earlier source state and is not claimed as a final re-run.

Final gates: the added legacy-field injection check passes1 in1.23s. All changed
Python files compile and actual API-first imports complete without CUDA. The
OpenAPI routing description/default exactly matches the Pydantic field and
central default. TrainingConfig/api.ts TS/TSX syntax passes; owner build and
interactive UI remain pending. The387-row census passes generation/check, now
287 CPU-partial rows and5 refusal-tested rows. git diff --check passes.

Native Control worker follow-up: [bounded CPU receipt](IRIS_3B_GRADIENT_ROUTING_CONTROL_WORKER_CPU_AUDIT_2026_10.md) closes the reference-priority to ordinary-data worker gap for Standard/LLLite; other worker/GPU/UI gates above remain open.

Later [all-method worker receipt](IRIS_3B_GRADIENT_ROUTING_ALL_WORKER_CPU_AUDIT_2026_10.md) supersedes the bounded Full/LoRA/ReLoRA worker gap. Live transport, dense Vision, official GPU, numerical worker parity and owner UI remain unaccepted.

# Iris generation compile CPU audit (2026-10-11)

Dedicated codex/iris-3b worktree, main read-only at7d24f293. Owner active-training
GET reports run176 running. All import/test processes installed CUDA trigger
stubs before API imports and assert CUDA uninitialized. No production servers,
owner frontend build/type-check or GPU workloads were started.

## Runtime contract

The existing use_torch_compile generation flag compiles main and pixel block
bound forwards after attention, adapters and model placement are prepared.
Registered modules, parameter identities and state-dict prefixes remain native.
The sampler, native/residual/hybrid stream loops, transfer hooks, reference
lifetimes and forecast logic stay in their existing Python execution paths.
Existing FBCache block wrappers can skip compiled forwards; actual module hooks
remain around individual block calls. Control branch placement is unchanged.

CUDA graphs are disabled through the per-call Inductor option rather than a
global config change. Shape handling uses PyTorch automatic dynamic mode;
partial graph capture and normal compiler guard/cache behavior remain allowed.
Each block/request owns an isolated function code object to avoid shared-frame
recompile limits dropping later blocks. Production does not reset Dynamo or
change its global limits. The local runtime is PyTorch2.10.0+cu130. The official
[PyTorch2.10 compile documentation](https://docs.pytorch.org/docs/2.10/generated/torch.compile.html)
records callable compilation, automatic dynamic mode, graph breaks, guard-based
recompilation and the triton.cudagraphs option. Compatibility with mutable slot
storage is the implementation's reason for disabling graphs; this audit does
not claim physical CUDA acceptance from CPU evidence.

Compiler setup errors warn once and switch the request to eager. A Dynamo
forward error restores CPU/device Torch RNG, retries its original block once,
and disables compiled execution for remaining blocks. The original call is
retained per block; existing instance forwards are restored exactly on teardown.
Other model/input errors and cancellation propagate. Cancellation is checked
before setup/calls and after compilation; cancellation during a compiler failure
precedes eager retry. No global Dynamo reset/config change occurs in production.
The default still comes from central GENERATION_DEFAULTS and remains false.

Compilation may be slow and may recur for shape, attention, style or adapter
changes. No performance multiplier or cross-request graph reuse is promised.
Snapshots and request teardown add cost. Compiler/runtime errors that are not
Dynamo errors propagate, including native CUDA allocation/kernel failures.
This keeps ordinary errors distinct from compiler fallback.

## API and frontend

Served capabilities no longer mark Iris compilation unsupported. Existing
multipart flags reach all four image generation operations; response warnings
report compiler fallback and ordinary image/gallery publication continues.
OpenAPI documents the architecture-specific lifecycle and existing default.

All four panels retain their developer compile checkbox and persistence/reset
behavior. Iris gets a shared rendered notice covering slow initial compilation,
recompile causes, eager fallback warnings and workload-dependent speed/memory.
Txt2Img/Img2Img/Inpaint replace the generic fixed-speed claim for Iris; Outpaint
shows the same notice. Existing queue freezing and loop inheritance continue
carrying the flag. Static review covers flag/default transport, parameter/types,
capability warnings, developer state reset, queue handoff, cancellation and
response-warning/error paths. Actual Node rendering/TSX parsing is distinct from
pending owner build/type-check and browser acceptance.

## Verification and limits

Initial CPU acceptance:21 passed in134.03 seconds, one existing pytest plugin
rewrite warning. Actual AOT-eager backend graphs (not a no-op compiler) covered
native/residual/hybrid geometry changes, ConvRot/FP8, NAG/forecast wiring and the
real frozen conductor with CPU transfers. Compiler setup/forward failures,
request-local fallback/RNG recovery, restoration and cancellation also passed.

Expanded acceptance adds actual graph-kind coverage for main and pixel blocks,
active Spectrum/FBCache pass skipping, composed Style/Guide/Control, scheduled
LoRA activation, all four multipart operation paths and a rendered frontend
contract. Final receipts below supersede the initial run where scope grew.

Official-weight Inductor/CUDA compilation, physical transfer/cache/memory cost,
image quality, actual browser execution and owner build/type-check remain
pending. CPU AOT-eager verifies Dynamo graph execution and numerical/ownership
contracts; it does not compile CUDA Inductor kernels. Reference/vision training
flags remain refused. The full Iris integration goal remains active.


### Intermediate receipts

The first expanded run and an accompanying ordinary regression run were stopped
intentionally after detecting an incorrect Outpaint test canvas parameter:
width/height were used instead of canvas_width/canvas_height, selecting the large
route default. Only the two identified owned CPU-test processes were stopped;
owner servers/training were untouched. No success receipt is claimed for those
interrupted runs. The repaired operation test verifies actual64x64 Outpaint output.

An isolated forecast recheck reported1 failed/2 passed because a short untrained
FBCache fixture did not skip its late trunk. The final fixture uses the existing
trained-cache test recipe, first independently confirms eager skipping, then
checks compiled execution counts and exact float output. Production FBCache was
not changed and the active-skipping requirement was retained.

After these corrections,49 expanded cases passed in168.31 seconds. This includes
all four public image routes, actual AOT Style/Guide/Control and scheduled LoRA,
active forecasts and the14 actual Node assertions (zero skips). A separate
ordinary regression/failure/cancel run passed409 cases in72.80 seconds. Both
reported CUDA initialized False. The composed reference test emits a Dynamo
list.append tracing warning; partial graph capture is allowed and numerical/
ownership assertions passed. One other warning is the existing pytest plugin
rewrite warning. Final source additionally isolates block/request code objects
and verifies official block counts without resetting compiler limits.


### Final source receipt

**50 passed**,199.32 seconds, with the same two warnings. All31 generation
compile cases and19 GEMM/frontend cases passed. Changed production/test files
passed py_compile and real API/pipeline/compile imports with CUDA stubs; CUDA
initialized False. The per-call triton.cudagraphs option is present in the local
Inductor option registry. OpenAPI parsed and its compile description/default
were verified. Training census --check agrees on385 unchanged classifications.

The additional count test uses a tiny-width Iris with official8 dual +16 single
+4 pixel blocks. It makes two consecutive compiled requests:56 distinct code
objects, each observed by a real Dynamo/FX backend, exact eager float equality,
no fallback warning and native forwards restored. Global compiler limits are
not increased and no reset occurs between those requests. Other numerical
composition cases use actual AOT-eager graphs, including all main/pixel block
kinds. These tests establish block-count/cache isolation, not official-weight
GPU precision/performance.

Main remains7d24f293 with only its pre-existing untracked cache. Worktree edits
are limited to compile lifecycle/capability, four panel notices, contract tests,
OpenAPI and matching docs. `git diff --check` is clean. The broader integration
and its remaining acceptance gates remain active.

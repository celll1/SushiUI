# MOSS streamed frozen-refiner adapter training

Equipped frozen refiners now compose with conventional H2D-only LoRA/Control
Block Swap and conventional ReLoRA merge-refresh with H2D-only disabled.
Refiner and trainable adapter leaves remain resident. The joint-block base is
streamed through the existing transfer engine; ReLoRA refreshes its CPU merge
masters under its established policy.

## Contract

An explicit inherited frozen branch remains base_only, with the same codec,
clock, feature manifest and exact weights. Attach/update/resize/removal still
require Full. Mutable fused/grouped adapter-refiner streaming, H2D-only ReLoRA,
optimized ConvRot kernels and training prediction caches retain their refusal
rules. Floating, declared decoded ConvRot and source-bound FP8 bases keep their
existing parameter and base-function contracts.

The actual conductor must provide frozen base storage and conventional backward.
Trainable factors are excluded from its managed tensor inventory, and refiner
parameters lie outside its joint blocks. A root guard checks the frozen-refiner
binding/manifest/ownership before joint layers execute, including missing branches
or bindings. Per-slot acquire retains the existing trainable-base refusal.
The runtime recipe records stream policy, resident ownership and source refiner
binding; altered pending recipes refuse before restoring gradients/optimizer.
Existing resident adapter checkpoints keep their prior runtime recipe.

A finished conductor is treated as inactive after its hooks and weight views are
restored. Previously its stale model attribute incorrectly refused post-training
refined prediction. This also aligns the refiner guard with the existing component
move behavior for closed conductors. Active incompatible conductors still refuse.

OpenAPI and the existing method-specific H2D controls expose the accepted paths.
Selecting inherited LoRA/Control no longer clears H2D; ReLoRA still clears it and
uses merge-refresh. Defaults and API parameters are unchanged. Source-setting,
preset/edit transport, mode changes, stale state, error and cancellation paths
are reviewed separately from interactive browser acceptance.

## CPU verification

**108 new + 296 existing = 404 unique latest passing CPU cases**; no unresolved
failures or skips. See the CPU receipt（非公開証跡）.
The acceptance run passed 106 cases and found two PNG-fixture assertions while
valid WebP previews were saved. The final preview-only run replaces those case
identities with explicit PNG requests and direct dispatch mode/RNG assertions.
Product sources were unchanged between these final evidence runs. Python syntax
and real API/trainer imports pass with CUDA initialization stubbed and asserted
inactive. UI contracts: **63 common + 81 MOSS passed**; semantic type-check:
**zero diagnostics**; isolated production build: **exit 0**. The training census
retains **410 top-level defaults / 450 nested rows**.

Independent resident models and explicit base-feature-refiner graphs compare
FP32/BF16/FP16 outputs, image/time/text gradients and every adapter/Control gradient.
LoRA/LoHa/LoKr/floating DoRA cover native/Parent-hybrid and Control on/off. The
adapter is attached to an actually swapped slot and ring size one forces reuse.
Frozen CPU masters remain identical; trainable and refiner tensors are outside
the managed inventory. Engine D2H eviction is zero; that does not count save or
ReLoRA factor/merge copies outside the engine.

Actual FP32 resident-versus-streamed runs cover native/frozen-Qwen and
Parent-hybrid/live-Qwen, floating/ConvRot/FP8 E4M3FN, all three methods and
full-frame/partition execution. E5M2 has additional partitioned acceptance.
EMA, MNT2/GAS3 pending gradients, optimizer moments, updates, source-bound
checkpoint continuation, cold generation and refiner/FP8 storage preservation
are checked. Additional Qwen-only runs test frozen backbone/refiner input
checkpointing; previews exercise generation inside training and mode restoration.
Public create/edit/YAML, root ownership drift, altered pending source recipes
and unsupported stream policies are exercised.

The first numeric fixture passed a CPU device to the production CUDA-only
conductor constructor instead of using the transfer substitute's CUDA request.
Existing UI fixtures also expected inherited adapters to clear H2D. They now
check the admitted behavior. The first trained-generation failures exposed the
closed-conductor refusal described above. Failed logs are retained; numerical
tolerances and ownership guards were not widened to make comparisons pass.
The preview fixture also needed an explicit PNG request instead of the served
WebP default; its direct state observer now uses the actual `_dispatch_sample`
entry point instead of the compatibility `generate_sample` method.

Transfers use host-backed CPU substitutes for CUDA placement/streams. These tests
prove graph, ownership, lifecycle and continuation behavior, not physical CUDA
DMA, overlap, peak VRAM or throughput. Official-weight quality/performance,
physical GPU and browser interaction remain pending. No server or package was
started, restarted, installed or upgraded.

## Probe lifecycle

All synthetic/build roots are registered before creation under
`codex-moss-streamed-frozen-refiner-20261021`. The main checkout's ignored
`local/moss-streamed-frozen-refiner-20261021/` retains configuration, source,
inputs, logs, JUnit and checkpoint/optimizer metadata. Only user-authorized owned
tensor/build candidates are removed after fresh path/link/stat/hash/process
checks; retained path existence and regular-file hashes are verified afterward.

Final root-guard verification adds a healthy finite prediction on valid image,
time and text inputs before each mutation. Refusal must match ownership/binding/
manifest errors and occur before joint layers; input-shape errors cannot satisfy
these five cases. Their latest verdicts replace the prior same case identities.

Cleanup completed across nine registered roots: **8,368 files / 8,206,192,998
logical bytes** removed. All 7,227 retained paths exist and 7,226 retained
regular-file SHA-256 hashes match. Registered retained payload is 43,646,592
bytes. The ignored archive preserves 5,074 safetensor headers and 3,146 optimizer
metadata records with no read errors. Official models, other sessions and
worktree source were not deletion candidates.

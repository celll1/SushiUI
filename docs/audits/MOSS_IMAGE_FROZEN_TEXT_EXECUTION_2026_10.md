# MOSS fixed-Qwen structural execution on CPU

2026-10-20, `codex/moss-image`, after `f5730b1b6`.

## Change and numerical evidence

Inherited equipped gated, hybrid and Parent-hybrid sources can keep Qwen adapter
factors fixed while learning DiT/caption and structural payloads through CPU
checkpoint input storage, partition replay and selected streamed/compiled paths.
The acceptance covers ordinary FP32 LoRA and FP32 ReLoRA under their existing
ownership contracts; no new API/default/metadata fields were added.

One packed Parent-hybrid case exposed a CPU storage-layout dependence: loading
safetensors left some floating parameters unaligned, whereas newly constructed
structural modules and transfer planes had aligned storage. Training and
saved-adapter generation had identical Qwen features but DiT outputs differed
by max absolute 0.00038492679595947266. Aligning both complete DiTs reduced that
same diagnostic difference to zero. The generation tolerance was not relaxed.

The structural source loader now applies the existing CPU parameter alignment
helper, and structural generation adapter factors receive the same treatment.
Tensor values, dtypes, keys and source-file hashes are preserved. Only floating
Parameters needing alignment/contiguity are cloned; INT8 code/scale/bias buffers
are untouched. Native source loading without structural metadata is unchanged.
This is CPU numerical stabilization, not evidence of a CUDA discrepancy.

## Acceptance matrix

| Cases | Scope | Count |
|---|---|---:|
| Floating learning/continuation/generation | Gated LoRA/ReLoRA CPU offload; hybrid partition stream LoRA/ReLoRA; Parent-hybrid partition AOT LoRA/ReLoRA; hybrid pinned-mode CPU fallback; hybrid LoRA and Parent-hybrid ReLoRA partition stream plus AOT | 9 |
| Packed learning/continuation/generation | Gated and Parent-hybrid LoRA, packed DiT and Qwen, partition plus frozen transfer simulation | 2 |
| Storage and artifact preservation | Three structural profiles, floating/packed sources, FP32/BF16 loader dtypes; exact tensors and file SHA | 12 |
| Invalid ReLoRA stream policy | Immutable H2D-only refused with merge-refresh guidance | 1 |
| Invalid continuation | Changed checkpoint offload, partition enablement or compile mode refused before body forward with unchanged model state | 3 |

The eleven learning cases compare with resident eager execution under the same
partition recipe, then restore a pending MNT2/GAS3 checkpoint after deleting the
initializer. They compare model and AdamW state, EMA values/cadence and cache
identity; Qwen stays bit-exact throughout. Normal trained artifacts reproduce
conditioning and predictions through a real adapter session, and release
restores original generation tensors. ReLoRA additionally preserves its merge
history and excludes fixed Qwen factors from merge/reset targets.

Ordinary LoRA uses immutable frozen H2D-only streaming with unchanged masters.
ReLoRA uses conventional merge-refresh streaming so merged base weights can
refresh. The existing preflight refusal now explains this supported alternative.
CPU logical H2D/D2H counters do not measure physical DMA or merge-time transfers.

AOT cases use actual torch.compile graphs with the aot_eager backend; every
reported compiled block must execute, and serialized keys exclude _orig_mod.
The pinned mode uses the CPU pageable fallback. No physical pinned allocations,
CUDA transfers, CUDA compiler or official-weight images are covered here.

## Verification

The new standalone matrix passed **27/27**. Final CPU regression: **231 passed,
0 failed, 0 skipped** (204 existing cases). Frontend static contracts: **200
passed**; isolated type-check and production build both exited 0. Exact
commands, hashes, JUnit/log paths and isolated frontend results are recorded in
data（非公開証跡）.
Changed Python files receive py_compile and the real API/trainer stack is
imported with CUDA initialization guarded; CUDA remains uninitialized. Existing
Adafactor scheduler, Pydantic and pytest warnings were retained (21 warnings).

UI source review: existing initializer, text ownership, checkpoint storage,
partition, compile and block-swap options remain the public transport. No
frontend/default/submit/restore/cancellation/error-path code changed. The only
user-visible runtime change is the structural ReLoRA preflight error detail.
No endpoint or parameter schema changed. Live browser testing was not performed.
Main remains `31d89e2e4`, an Anima velocity Parent continuation documentation
update; no newer shared production U-Net implementation was identified. The
branch retains its selective ports rather than claiming a full main merge.

## Remaining scope

The new combined learning matrix is FP32 LoRA algebra with AdamW and fixed
cached Qwen. Loader-only BF16 preservation does not establish combined BF16
structural learning. Unlisted algebras, optimizers, precision and execution
products remain unverified. Native-base adapters that introduce structure only
when attached are outside this inherited equipped-source matrix. Physical GPU
transfer/order, memory/speed and official-weight quality remain pending. No
server lifecycle action or GPU use occurred.

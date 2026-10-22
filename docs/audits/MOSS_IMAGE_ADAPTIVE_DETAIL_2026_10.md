# MOSS adaptive boundary detail port

2026-10-20, `codex/moss-image`, base `7098d03bd`. Shared source: main
`2b58c66a8`; the later `6207fbc28` contains documentation only. Main was read-only.
No GPU context/query, server lifecycle change or dependency installation was used.

## Implementation table

| Surface | Implementation | Boundary |
|---|---|---|
| Native operator | Main's four zero-initialized FP32 coefficients condition a parent-constant gain on encoder mean/detail energy and decoder features. Correction has zero parent mean. | This permits attenuation/amplification; it does not establish useful semantics or quality gains. |
| Native geometry | MOSS joint image/text transport, parent IO, residual and Hybrid paths reuse the common runtime. Owner identity survives parent recursion and encoder replay. | Prefix tokens stay outside the correction; aligned partitions keep parent cells intact. |
| Defaults/API/UI | Region SSOT chooses adaptive gates for new presets; schema exposes it. Legacy absent fields retain identity and hashes. Editor supports explicit selection; parameter counts separate already-installed Hybrid, detail and teacher-preservation weights to avoid double counting. | Existing checkpoints require explicit Full transitions. A pending preview displays unknown counts, not zero. |
| Full | All owned DiT parameters include gates; native full saves keep their FP32 masters even with low-precision body weights. Strict missing/unexpected/nonfinite gate checks compose with existing structure validation. | Existing materialization, codec and ownership rules remain. |
| LoRA variants | New native structures carry complete gate tensors with a required ownership marker, independently of low-rank algebra. Frozen native structures remain exportable during caption/Qwen updates. | One structural owner, strength one, full step range and no layer scaling. Parent-only layouts with zero regions require no empty gate payload. |
| FP32 ReLoRA | Gate payloads train outside Linear merge/reset. Structural optimizer slots and exact companions persist; source identity excludes newly attached gate weights. | Existing FP32/materialization/source rules apply. |
| Native Control | Equipped gates remain frozen and source-bound; optional Qwen adapters do not own them. API/YAML may explicitly name the identical inherited spec. | New Control structure edits remain refused. |
| Transitions | Explicit Full conversions classify detail gates as structural weights, retain compatible named moments and allocate fresh gate moments; flattening removes them. | Ordinary resume requires the saved layout. |
| Shared initialized exports | Main's appended gate tensors, verification and Ming shard-index handling are carried into the shared publisher. | Native MOSS Hybrid teacher initialization is still a separate unimplemented product surface. |

`detail_adapters.py` handles request-owned installation and pointer restoration;
the paired topology transaction removes temporary modules on success and failure.
The loader validates full gate tensors before execution. Model/frame/codec
parameterization and all existing API default values are unchanged except the
new shared region preset policy from main.

## CPU evidence

Accepted CPU cases: **277 unique** (270 shared/native regression cases, seven
precision/count additions, and a final 45-case native rerun after the Full cast
fix). Frontend contracts: **214 passed**; isolated type-check: **0 diagnostics**;
production build: **exit 0**. Browser operation was not run. Counts and commands are recorded in
`data/moss_adaptive_detail_cpu_2026-10.json`. The independent main tests cover
zero correction, conditioned gains, anisotropic parent means, native ports,
legacy hashing, loaded-state failures and state transitions. MOSS tests use actual
small DiT/Qwen/codec models for residual/Hybrid/parent identity and gradients,
Full/LoRA/ReLoRA/Control pending MNT/GAS/EMA continuation, packed and BF16 adapter
algebras, artifact generation, public jobs, corrupt payloads and cancellation.

Parent features that initially repeat one value across children contain no
boundary detail; the gradient fixture enables an existing learned fine-input
path before testing nonzero gate gradients. This does not change gate
initialization. CPU artifact comparisons canonicalize fixture storage with the
existing alignment helper rather than relaxing the strict output check.
Pipeline cleanup checks preserve all state values and parameter pointers;
RoPE buffers may be regenerated during normal residency transitions.

Actual CPU BF16 autocast covers LoRA, Full and fixed Control. A nonrepresentable
FP32 warm start exposed Full's root body cast rounding the coefficients; the
adapter now snapshots the small gate state and restores FP32 values after that
cast. Tests assert exact warm-start values, FP32 finite gradients and checkpoint
tensors, and unchanged fixed Control gates. FP16 storage/identity is also tested;
this is not physical CUDA FP16 acceptance. The preview and rendered summary count
both four adaptive coefficients and the existing one teacher coefficient per
region, including when those parameters are already installed.

Frontend source review covers SSOT/schema/defaults, legacy editing, disabled and
pending states, request/preset/restore paths, structural ownership copy and
parameter-count rendering. Contract tests, type-check/build and browser operation
are reported separately. The serving frontend/backend are unchanged.

## Remaining acceptance

Physical MOSS GPU gradients/residency/transfer peaks, speed and quality are not
measured. CPU transfer simulations and existing streaming policies are not GPU
acceptance. Owner browser interaction, more depth/codec/refiner/compile/sampler
cross-products and MOSS native teacher initialization remain open. The broader
vision-update/reference-cache work remains in `MOSS_IMAGE_DESIGN.md`.

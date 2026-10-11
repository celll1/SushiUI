# Iris packed region Block Swap CPU acceptance (2026-10-12)

The existing region accumulation implementation accepts native/residual Full
and LoRA packed inputs in the bounded cases below. Native Folded BlockSkip
also works with these inputs. No production behavior or API default changes
were necessary for this acceptance extension.

## Verified scope

`backend/tests/iris_3b_partition_packed_swap_test.py` adds 28 actual shared-trainer
cases: INT8, INT8 ConvRot, FP8 E4M3 and FP8 E5M2 inputs × Full/LoRA × native,
native folded and residual (24); runtime FP8 E4M3/E5M2 LoRA conversion × native
folded on/off (4). Hidden width256 ensures packed trunk linears; six of seven
blocks are swapped, and tests assert packed planes belong to managed swapped
blocks rather than only to resident modules. The actual mutable CPU engine
records acquisitions and D2H bytes under emulated CUDA staging requirements.
This does not execute physical CUDA transfers.

Full explicitly enables `full_finetune_dequantize_int8_base`, materializes
packed inputs once into floating trainable parameters and records lossy source
initialization. LoRA preserves every frozen parameter and buffer byte through
training; folded skipped prefix weights also retain their original bytes.
Existing checkpointing, conventional CPU-capable optimizer, zero optimizer
group, mutable transfer and region restrictions remain in force.

Each case trains MNT2/GAS2, saves at step2, resumes to4 and compares model and
optimizer continuation with an uninterrupted step4 run at the existing 3e-7
state tolerance. Source-packed cases also combine RGB crop loss and SNR/Energy
regularization. Each of the initial, resumed and uninterrupted trainers reloads
its exported generation artifact and matches the trained model forward output
(rtol1e-5/atol1e-6). LoRA generation loads the packed base and applies the saved
adapter; normal exit and injected exception both restore the exact base state
bytes. Full generation reloads its floating checkpoint. These are model-forward
and artifact checks, not full sampler, live API or official-weight GPU tests.
The checks preserve training RNG and module training flags.

## Validation

Repo-venv run: 74 tests passed in212.58s, comprising the28 new cases, existing
quantized training tests and native runtime-FP8 region continuation tests.
Changed test compiled; real API/training imports completed with CUDA triggers
stubbed and CUDA remained uninitialized. The only warning is pytest's existing
anyio assertion-rewrite warning.

Frontend static review confirmed the existing Iris LoRA FP8 selector, central
default reset, Full ignored-setting notice and method-scoped packed-Full opt-in
transport. No frontend or public contract was changed in this extension.
Owner build/type-check/browser acceptance remains pending.

Physical CUDA/BF16 transfer numerics, peak memory and speed, official-weight
packed region training, Control/reference/summary combinations, other adapter
algorithms and broader option compositions are not established by these cases.
Hybrid region swap, residual/hybrid folding and fused region updates remain
refused. Host gradient buffers and blocking copies retain their existing RAM
and transfer cost. Main's checkout is untouched.

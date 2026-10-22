# Ring-buffer CUDA partial-block correction

Updated2026-10-17 on the isolated MOSS worktree.

MOSS Full block-swap continuation with ring-buffer AdamW produced two different
32-element bias/normalization vectors from uninterrupted training, despite
bitwise-equal step1 checkpoints and82 restored optimizer entries with none
fresh. The largest step2 difference was9.645e-5.

The common AdamW and Lion kernels returned inactive lanes before CUB block
reductions. A partial256-element block therefore left threads absent from a
collective that expects the complete block. The fix keeps padded lanes through
all collectives with zero moment/gradient contributions, guards global reads,
and returns before final state/parameter stores. AdamW cautious mask means use
the valid count rather than256. Full256-element blocks keep their arithmetic.
Optimizer/checkpoint layouts and Python hyperparameters are unchanged.

`backend/tests/ringbuffer_partial_block_cuda_test.py` has64 actual CUDA cases:
AdamW/Lion, sizes1/31/32/33/255/256/257/511, FP32/BF16 and cautious off/on.
Independent first-step arithmetic and FP32 moment-scale maxima are checked.
BF16 first-step results allow the adjacent representable value for CUDA FMA
rounding; FP32 uses atol2e-6/rtol2e-5. A second update after optimizer save/load
must reproduce parameters and every state tensor bitwise.

The combined MOSS probe passes104 cases, including all64 kernel cases, all four
fused optimizers in actual tiny MOSS training/preview/export/resume tests,
resident-update oracles, API/preflight and legacy bias-correction checks.
See [MOSS acceptance](MOSS_IMAGE_PUBLIC_TRAINING_2026_10.md) and its receipt.
This does not establish other schedule-free kernels, FP16 GradScaler behavior,
all optimizer/architecture combinations or official-weight quality.

For the standalone kernel tests, select the repository virtualenv, set
`PYTHONPATH=backend` and run `-m pytest backend/tests/ringbuffer_partial_block_cuda_test.py -q`.
They require CUDA and compile/load the repository optimizer extensions.

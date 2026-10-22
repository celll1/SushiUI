# MOSS Control BF16 and conditioning receipts

Baseline `3f60c7b29`, branch `codex/moss-image`. CPU only.

## Contract

Automatic v3 conditioning receipts now identify artifact format, declared caption/Qwen-language/Qwen-visual components and stored factor dtypes. Dtypes are read from safetensors slices without reading tensor payloads. They describe stored adapter factors, independently of model/runtime dtype. Existing file/global-strength fields and explicit-selection override remain intact. Legacy v1/v2 receipt shapes are unchanged; API/default fields are unchanged. Actual generation receipts survive PNG serialization.

## CPU acceptance

The new BF16 suite compares trained and cold-restored prompt embeddings and complete Control-conditioned velocities with zero absolute/relative tolerance. It checks actual caption updates, finite FP32 factors and all frozen DiT buffers, including ConvRot codes/scales. The matrix covers Native/Parent-hybrid, floating/ConvRot DiT+Qwen, caption-only/Qwen ownership and LoRA/LoHa/LoKr. Floating DoRA has a separate matrix. Each case also executes production generation and reads back the PNG receipt.

Additional matrices cover exact MNT2/GAS3 pending continuation, named AdamW moments, caption EMA shadows, final raw predictions and fixed-seed scheduled preview pixels. Equipped floating/decoded-ConvRot frozen refiners retain unchanged weights and match cold predictions. The refiner fixture's packed flag denotes packed DiT; its external Qwen remains floating. General packed fixtures pack both DiT and Qwen.

The first preview test omitted the initial step-zero sample and then used an unrecognized per-prompt seed field. It was corrected to check steps 0/2/4/6 and the canonical sample_seed field before claiming preview parity. Source defaults and preview scheduling were not changed.

The receipt（非公開証跡） records 185 passing CPU cases: 44 new precision cases and 141 existing caption/Qwen/frozen cases. Direct embedding/velocity tolerance is zero. All changed Python compiled; actual API/trainer/pipeline/model imports passed with CUDA uninitialized. Existing pytest/Pydantic/swig warnings remain in the logs; no final failures.

Frontend contracts: 64 passed. Isolated type-check exited 0 with zero diagnostics; production build exited 0. Source review and browser operation are separate; browser was not run. No packages or server lifecycle changed.

## Retention

Removed 2,798 owner-authorized synthetic/build payloads (2,536,008,666 logical bytes). All 5,205 protected paths survived; 5,204 regular-file hashes matched. Registered probe roots retain 29,623,242 logical bytes, plus the separately registered protected archive. Preserved complete logical tensor headers for 1,707 files and 944 optimizer metadata records without final read errors. Four deliberate malformed incomplete-checkpoint fixtures remain raw with hashes. Configuration/source/baseline snapshots, logs/XML, images, trace, full headers, optimizer metadata and lifecycle scripts are retained under ignored main local/moss-control-precision-20261021 and registered roots. Both probe entries are cleaned; the source/log archive entry is protected and refreshed. Production models and other owners' artifacts were untouched.

Physical GPU/optimized-kernel behavior, official-weight quality/convergence, browser interaction and unlisted precision/optimizer/codec/residency products remain pending. CPU equality under these fixtures does not establish those results.

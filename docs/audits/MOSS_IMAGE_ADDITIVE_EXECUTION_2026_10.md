# MOSS additive FP32 materialization: execution policies

Baseline `fc50b8d50`, branch `codex/moss-image`. CPU only.

The additive-v2 implementation already uses the shared execution subsystem after decoding owned ConvRot bases to FP32. This change extends its acceptance to the existing execution policies. Production behavior, API fields/defaults, capability tables and precision/ownership contracts are unchanged.

The ordinary materialized-LoRA fixture now accepts an explicit adapter family and alpha while retaining its existing default behavior. The new suite creates a one-update LoHa/LoKr additive-v2 seed with rank2/alpha3, selects the exact live checkpoint filename and delegates to the same resident-oracle and continuation tests. The existing ordinary suite is also rerun to verify the helper change.

Twenty-four positive cases cover two families across twelve execution recipes: checkpoint CPU input offload; pinned save_on_cpu hooks; logical H2D-only frozen-base swap for DiT/caption, joint and text-only ownership; fixed partition plus swap; actual AOT eager; partition plus AOT; partition/swap/AOT; and selected Parent swap/partition variants. AdamW and Adafactor appear in the matrix. Reference runs retain the same partition recipe while disabling offload/swap/compile, so this is execution-equivalence evidence rather than a claim that partition training equals full-depth training.

Each case performs six batches with MNT2/GAS3, compares transformer/Qwen state, optimizer state and EMA against its resident reference at atol/rtol 2e-6, saves at batch two, removes the original initializer and resumes from the run-owned pending checkpoint. The resumed run compares to uninterrupted execution and retains the same source/materialization declaration. Checkpoint hooks must unpack real tensors; compiled blocks must execute real captured AOT graphs and retain canonical state keys. Logical streamed bases must have nonzero H2D bytes, zero D2H bytes, unchanged CPU masters, no optimizer-owned tensor in the managed base set and no active transfer engine at completion. Four negative cases change checkpoint offload or partition configuration and must refuse continuation before model updates, then clean up transfer state.

These checks use CPU transfer substitutes and aot_eager. They do not exercise physical pinned allocation/CUDA transfers, CUDA memory, Inductor/Triton kernels or GPU throughput. Official-weight quality/convergence, browser and remaining option products also remain pending.

Changed backend test files compile and actual API/trainer/pipeline imports run with narrow CUDA-init stubs. The runner asserts CUDA stays uninitialized. OpenAPI/defaults and reproducible option census are checked separately. No frontend code changes; type-check/build/browser are not rerun for this test/documentation change. Final counts and cleanup are in the receipt（非公開証跡）.

Registered synthetic probes are released only after all verification jobs are terminal. Source/baseline snapshots, configuration, logs/XML, tensor headers and optimizer metadata are preserved. A fresh dry run, exact owner/root, file identity/size/mtime/hash and process checks fix the deletion scope; protected hashes are verified afterward and the shared ledger refreshed.

Final CPU verification: **42 passed, zero skipped** (28 new cases in 188.17 seconds; 14 existing cases in 74.08 seconds). Compile/import/static checks passed with CUDA uninitialized. Authorized cleanup removed **1,672 files / 1,164,140,022 logical bytes**; all **1,312 protected paths and hashes** matched afterward. Remaining CPU probe data totals 6,188,834 logical bytes. Preserved 878 tensor headers and 794 optimizer metadata records have zero read errors.

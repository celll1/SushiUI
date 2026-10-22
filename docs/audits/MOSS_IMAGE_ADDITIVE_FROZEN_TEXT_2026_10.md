# MOSS additive materialization: frozen inherited Qwen

Baseline `c829d7909`, branch `codex/moss-image`. CPU only.

The additive-v2 implementation already carries inherited materialized Qwen factors into a new DiT/caption run. This change adds explicit acceptance for that path; it does not introduce a new API parameter or broaden the precision/algebra contract.

Twenty-four new cases cover LoHa/LoKr and Native/Parent sources. Sixteen cases exercise onthefly_gpu, swap_onthefly, cpu_prefetch and pre_encoded_cache on the CPU device. They prove distinct conditioner cache identities, byte-identical frozen Qwen parameters/factors, exclusion from optimizer groups, actual body updates, declared materialization ownership, self-contained exports and cold original-INT8-source prediction parity at atol/rtol 1e-5. Disk cache mode additionally proves cache files were created. Generation unload restores the original model state.

Eight cases use AdamW/Adafactor with MNT2/GAS3, save at batch two with pending accumulation, remove the initializer and continue in a fresh trainer from its own checkpoint. Transformer, Qwen, optimizer and EMA state compare exactly; the conditioner signature remains stable, frozen Qwen stays unchanged and original-source generation still agrees. This validates logical CPU behavior, not physical GPU transfer or memory use.

The initial fixture used a wildcard matching both live and EMA checkpoints. It compared an EMA artifact against live factors in some filesystem orders. Explicit live checkpoint names and exact saved-versus-live tensor comparisons now prevent that ambiguity; the initial failure/reproduction logs are retained. No production defect was inferred from that fixture error.

Changed Python files are compiled and actual API/trainer imports run with CUDA initialization disabled by narrow stubs; CUDA must remain uninitialized. The existing frozen-Qwen and additive-v2 suites run alongside the new matrix. Final counts, main-source review, static checks and authorized artifact cleanup are recorded in the receipt（非公開証跡）.

No frontend source or REST contract changed. Previous isolated frontend acceptance remains recorded in the additive-v2 audit; type-check/build/browser are not rerun for this test-and-documentation change. Official-weight GPU quality/convergence, physical execution policies and unlisted option products remain pending.

Configuration, source/baseline snapshots, logs/XML and complete logical tensor/optimizer metadata are preserved before owner-authorized deletion of synthetic weights. The deletion scope is pinned by exact owner/root, file identity, size, mtime and SHA256, with a fresh dry run and protected-file hash verification. The shared inventory is refreshed after cleanup and commit.

Final regression: **151 passed, zero skipped**, 311.68 seconds (24 new / 127 existing cases). Static checks and real imports passed with CUDA uninitialized. Authorized cleanup removed **3,014 files / 1,707,585,998 logical bytes**; all **3,458 protected paths and hashes** matched afterward. Remaining CPU probe data totals 13,686,224 logical bytes. Preserved 1,768 tensor headers and 1,246 optimizer metadata records have zero read errors.

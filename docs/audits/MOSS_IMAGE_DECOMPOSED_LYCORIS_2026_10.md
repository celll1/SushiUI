# MOSS dense DoHa and DoKr

Baseline `b572691a6`, branch `codex/moss-image`. CPU only.

## Feature and boundary

Both authoritative MOSS capability rows now enable LoHa/LoKr with weight_decompose=true, alongside LoRA/LoHa/LoKr/DoRA. The existing shared DoRALinearLayer epilogue wraps each algebra; no new factorization or normalization math is introduced. Other architecture rows remain unchanged. The API advertises doha/dokr as supported and trainable; the existing two-axis form and versioned checkpoint metadata preserve the pair through create/edit/params/YAML. UI family labels and availability come from this payload; help now states the MOSS floating-target and compatible transfer boundary. No defaults or new request fields are introduced.

Existing method gates remain: ordinary LoRA and explicit Control caption/Qwen/visual conditioning scopes support the extended pairs; Full, ReLoRA and Control without selected conditioning branches refuse. Scalar training and FP8/quantized-target decomposition remain refused. LoRA with DiT/caption ownership retains its floating-DiT-artifact preflight; owned packed Qwen refuses at TE installation. Control retains its owned floating-conditioning-target checks. Visual-only floating targets may keep DiT/language complements packed. Further mixed-representation ownership cases are not inferred from this acceptance.

## Acceptance

The independent FP32 reference constructs Hadamard/Kronecker deltas and normalized effective weights without using the implementation's kernels. Every native target compares output and all factor/magnitude gradients at positive, negative, zero and unit strengths. Real optimizer steps must change factors as well as magnitudes. Save/reload, checkpointing, LoKr factor/decompose_both options, malformed magnitudes/factors and atomic refusal are covered separately.

Real LoRATrainer continuation covers ordinary and pending MNT2/GAS4 state on native/parent sources. Configured gated/hybrid FP32/BF16 adapters cover weights-only initialization with frozen Qwen, optimizer/EMA/pending continuation after removing the initializer and native-base generation restoration. Control covers all six nonempty proper caption/language/visual subsets on Native/Parent-hybrid BF16 graphs; frozen factors retain dtype/bytes and cold reference embeddings/Control velocities match exactly. Floating visual targets also cover frozen ConvRot complements.

CPU mutable transfers compare resident updates and master storage, including magnitude and Hadamard/Kronecker factors. Production streamed generation covers txt2img/img2img/inpaint/outpaint with Control/CFG/SLG, cancellation and forward-error recovery. Catalog parsing preserves doha/dokr; a six-family stack verifies positive/negative strengths, step windows and unload. Public create/edit/YAML and the actual ASGI capability endpoint verify the same advertised pairs. Quantized DiT/Qwen ownership and generation targets refuse through their existing gates, before prompt encoding where applicable.

The receipt（非公開証跡） records final unique case counts and retention. Actual API/trainer/pipeline imports and changed-file compilation run with CUDA uninitialized. Frontend source review, contracts, standalone type-check, production build and browser operation remain separate evidence.

Initial fixture fixes include using declared_pairs for the training axis, ASGITransport for the installed httpx/Starlette combination and complete trainer ownership fields in the mixed-stack stub. The shared cheap gate also had a pre-existing architecture-census drift: Qwen's separate boundary and newer individually gated MING/MOSS/YuE2/Chimera rows were absent from its old exhaustive assertion. The updated census preserves exact set equality, closed-family refusals and links to real separate gate files. It changes no other architecture capability. Failed probe logs are retained.

Final accepted CPU run: **845 passed, 18 skipped** (all skips require actual CUDA); 139 new cases and 706 existing cases passed. Frontend: 65 contracts passed, isolated type-check exit 0 with zero diagnostics, production build exit 0; browser not run. OpenAPI parsing, example and unchanged defaults passed. The option implementation table remains 410 top-level options / 450 rows.

Deployed Base/SFT header-only checks verified all four DoHa/DoKr packed-DiT ownership refusals through public preflight with zero weight loads and no CUDA initialization. Main source review at `511b075d868fad4990df1435efd942810b051944` found no newer backend/core, backend/api or frontend/src commits after the already ported `2e811ec57`; main source paths were clean and untouched.

## Retention and remaining work

All synthetic/build outputs are registered before creation. Settings, source/baseline snapshots, logs/XML, inputs/previews, full logical tensor headers and optimizer metadata are retained under ignored main local/moss-decomposed-lycoris-20261021 and registered roots before authorized deletion. Fresh owner/path/link/file-identity/size/hash/process checks and post-cleanup protected-path/hash checks bound cleanup to this session.

Cleanup completed: **8,407 files / 6,753,307,705 logical bytes** removed; **10,830 protected paths and 10,829 regular-file hashes** verified afterward. Remaining probe roots total 49,366,048 logical bytes. Preserved metadata contains 6,628 complete tensor headers and 1,632 optimizer records with zero read errors. Initial automatic review rejected unverified deletion scope; full script/candidate inspection and a fixed two-root/manifest guard resolved the concern, and the retry was approved.

Physical GPU/DMA/optimized-kernel behavior, official-weight quality/convergence, browser operation and unlisted precision/residency/codec combinations remain pending. CPU transfer substitutes do not establish CUDA memory or speed. The entire MOSS integration remains active.

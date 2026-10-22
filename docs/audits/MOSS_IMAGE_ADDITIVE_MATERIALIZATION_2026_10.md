# MOSS additive FP32 materialization v2

Baseline `0e1a764a7`, branch `codex/moss-image`. CPU only.

## Contract

LoHa and LoKr now support explicit owned ConvRot materialization through the existing full_finetune_dequantize_int8_base option. Selected DiT/caption/Qwen language bases decode to frozen FP32 Linears before installing the shared additive adapters; unowned components keep packed storage. Weight, training and factor dtype remain FP32 and mixed precision remains disabled. The shared adapter math and capability tables are unchanged. Weight-decomposed variants and nonordinary ReLoRA remain refused for this opt-in.

New LoHa/LoKr artifacts use owned-convrot-fp32-additive-v2, additive_fp32_v2 export and explicit zero merge history. Ordinary materialized LoRA/ReLoRA retain owned-convrot-fp32-v1 and cumulative_fp32_v1. The existing metadata field names remain for compatibility; format/export pairing and the v2 zero-history rule are validated. Downgrading a LoHa/LoKr artifact to legacy v1 does not bypass its ordinary-only parser. Unknown formats, wrong exports, fake merge histories, decomposed payloads and missing declared targets refuse before installing generation branches.

Both generations of record bind the frozen source, owned conversion targets and decoded execution scope. Fresh runs, matching weights-only initializers, normal continuation and original-source generation use this record. Initializers require matching algebra/options/rank/alpha and ownership; normal resume uses its own saved lineage without rereading a deleted seed. No new REST fields, API defaults or training methods are introduced. OpenAPI has LoHa and explicit-factor LoKr examples, and UI help names the supported additive families.

## Evidence

The new primary matrix covers LoHa/LoKr, five owned scopes, Native/Parent and AdamW/Adafactor (40 cases). Actual MNT2/GAS3 training saves at batch two, resumes into a fresh trainer and compares model/optimizer/EMA state exactly. Frozen state and original source-file hashes stay unchanged. Cold FP32 generation on the original INT8 package compares at atol/rtol 1e-5 and unload restores base state.

Six public create/edit/params/YAML/runner cases, four initializer/seed-independent continuations, twelve atomic format/payload refusals, eight FP16/BF16 catalog/factor/window/unload cases and four LoKr factor4/decompose_both cases cover the expanded option. Low-dtype checks verify saved factor dtype/values exactly and finite active outputs; they do not assert equality to FP32 training. Eight BF16 production operation/metadata cases and four cancellation/encoder-failure cases additionally cover real txt2img/img2img/inpaint/outpaint and frozen execution-only cleanup. These 86 new cases run with ordinary-v1/ReLoRA, fresh ordinary materialization, low-precision generation and floating decomposed-ownership regressions; final counts are in the receipt（非公開証跡）.

The initial initializer fixture compared the seed trainer's later in-memory factors to its saved artifact. Its correct comparator is the published tensor payload; the initializer now checks those tensors exactly. Initial failed logs are retained. Frontend source review confirms existing MOSS LoRA transport already preserves the option for all three additive algorithms; visibility, restoration, strict precision errors and the unchanged default false remain consistent. Contracts, isolated type-check/build and browser results are separate in the receipt.

Final CPU run: **297 passed, zero skipped** (86 new / 211 existing cases), 490.55 seconds. Changed Python files compiled and actual API/trainer/pipeline imports passed; CUDA remained uninitialized. Frontend: 65 contracts passed, isolated type-check exit 0 with zero diagnostics, production build exit 0; browser not run. OpenAPI/default checks passed. Twenty deployed Base/SFT header-only preflights and two API examples passed with zero weight loads. The option census remains 410 top-level / 450 rows. Main source review found no newer backend/core, backend/api or frontend/src commits after the already ported `2e811ec57` and no dirty source paths; the observed main commit is in the receipt.

## Retention and remaining work

Probe roots are registered before creation. Configuration, source/baseline snapshots, logs/XML, inputs/previews and full logical tensor/optimizer metadata are retained before owner-authorized deletion. Fixed root/manifest, known fixture ownership, path/link/identity/size/hash and process checks bound cleanup; protected paths/hashes are verified afterward.

GPU kernels/transfer/performance, official-weight quality/convergence, browser operation and unlisted codec/structure/residency products remain pending. The complete MOSS integration remains active.

Authorized cleanup removed **7,330 files / 6,764,350,946 logical bytes**; all **7,756 protected paths / 7,755 regular-file hashes** matched afterward. Remaining probe roots total 47,498,036 logical bytes. Preserved 4,318 complete tensor headers and 2,865 optimizer metadata records have zero read errors.

# MOSS decomposed adapters with mixed owned storage

Baseline `da6307fba`, branch `codex/moss-image`. CPU-only acceptance.

## Behavior

DoRA, DoHa and DoKr now use the existing `artifact_owned_packed(..., adapter=True)` preflight for selected caption/DiT targets. A floating caption bridge can train while all DiT layers remain ConvRot, and a selected floating middle block span can train while excluded blocks and the caption bridge remain packed. This replaces the coarse whole-DiT quantization test; the shared builder, decomposition math, codec and ownership helper are unchanged.

Selected packed caption/DiT targets still refuse before weights load through both public requests and direct trainers. Owned packed Qwen, FP8 targets, scalar training and method-specific restrictions retain their existing gates. No new request fields, defaults or capability pairs are introduced. This change does not automatically dequantize the deployed INT8 model: callers must supply compatible floating owned targets. Control keeps its separate conditioning-target policy.

## Evidence

The new numerical matrix covers three decomposed families, caption-only/middle-block scopes, Native/Parent-hybrid topology and FP32/BF16 compute (24 cases). Each trains an actual LoRATrainer for six batches with MNT2/GAS3, saves at batch two with pending gradients, resumes into a fresh trainer, and compares model tensors, optimizer state and EMA exactly. Tests assert updates to factors and magnitudes, all frozen transformer state and packed Qwen tensors unchanged, and compatible floating native targets installed. Cold generation loads the saved adapter against the original mixed package, compares velocity at atol/rtol 2e-6, and verifies exact unload/base restoration. This is a tiny-model numerical gate, not an official-weight quality claim.

Six public create/edit/params/YAML/runner cases preserve the selected scope and reject expanded packed ownership before loading; six additional sharded-index preflight cases check the same acceptance/refusal boundaries. Existing decomposition, Control, Qwen and generation tests run alongside the new cases. Final counts and logs are recorded in the receipt（非公開証跡）.

Initial fixture corrections separated structural FullModulePayload entries from actual DoRALinearLayer branches. The BF16 LoHa span fixture's initial 1e-4 learning rate produced factor/magnitude changes but an unchanged rounded velocity; explicit 0.003 branch learning rates make the output-change assertion meaningful without relaxing comparison tolerances. Initial logs remain retained.

Frontend source is unchanged. Source review confirms scope restoration/serialization uses the existing train_unet, train_adapter and blockskip fields, and server validation errors propagate through existing create/edit paths. Contracts, standalone type-check, isolated production build and browser operation are reported separately in the receipt. No server lifecycle or package changes were performed.

Final CPU run: **221 passed, 4 skipped** (all skips require actual CUDA), including all 36 new cases and 185 existing passing cases. Changed Python files compiled; actual API/trainer/pipeline imports and the test run left CUDA uninitialized. Frontend contracts: 65 passed; standalone and isolated type-checks exit 0 with zero diagnostics; isolated production build exit 0. Browser not run. OpenAPI/example/default checks passed; the option census remains 410 top-level / 450 rows.

Six deployed Base/SFT header checks (three decomposed families) refused packed owned DiT targets with zero weight loads. Main source review found no newer backend/core, backend/api or frontend/src commits after the already ported `2e811ec57` and no dirty source paths; the observed main commit is recorded in the receipt.

## Retention and limits

Probe roots are registered before creation. Settings, source/baseline snapshots, logs/XML, inputs/previews, logical tensor headers and optimizer metadata are retained under ignored `local/moss-owned-decomposition-20261021` and probe roots before authorized synthetic/build deletion. Cleanup uses exact roots and candidate manifest, validates path/link/file identity/size/hash and active processes, and checks protected paths/hashes afterward. Final measured counts are in the receipt.

Physical CUDA transfer/kernels/performance, official-weight convergence/quality, browser operation and other precision/residency/codec combinations remain pending. The complete MOSS integration remains active.

Authorized cleanup removed **3,305 files / 3,159,488,101 logical bytes**; all **4,341 protected paths / 4,340 regular-file hashes** matched afterward. Remaining probe roots total 27,284,901 logical bytes. Preserved 1,978 tensor headers and 1,180 optimizer metadata records had zero read errors.

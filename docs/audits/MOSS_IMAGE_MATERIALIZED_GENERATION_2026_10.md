# MOSS materialized adapter generation precision

Baseline `789605780`, branch `codex/moss-image`. CPU-only acceptance.

## Change

Materialized ordinary LoRA and cumulative ReLoRA now keep the checkpoint's factor dtype when loaded into FP16/BF16 generation components. Previously the ordinary-LoRA branch constructor selected the base compute dtype and rounded saved FP32 factors on load; the reproduction observes BF16 lora_down.weight against its saved FP32 tensor. The existing shared MiniMaxH3 branch still casts factors per activation, so FP32 internal activations can use their saved precision while FP16/BF16 activations retain their own arithmetic.

Materialized branches also use the existing CPU factor-storage alignment helper. A direct FP32 probe exposed 1.6e-11 to 2.2e-11 differences when safetensors-backed and cloned factors selected different CPU reduction order. Aligning the actual branch and cloning the independent reference removes that source of variation without changing tensor values or loosening tolerances. Other MOSS precision policies and other architectures are unchanged. No fields, defaults or checkpoint format are added; the existing materialization declaration appears in generation receipts.

## Numerical evidence

The independent reference uses plain floating nn.Linear modules reconstructed with eager ConvRot decoding and an explicit pair of F.linear calls for LoRA. It does not install the common adapter session, branch builder or materialization transaction. Each artifact is trained through the real FP32 trainer before generation. New ordinary LoRA and post-merge cumulative ReLoRA cover DiT+caption, Qwen-only and joint ownership, Native/Parent sources and BF16/FP16 components (24 cases).

Positive, negative and zero strengths compare saved factor dtype/values exactly, direct FP32 deltas exactly, cold text embeddings and model velocities exactly, and unload predictions/base tensor state exactly. Production-window tests cover txt2img, img2img, inpaint and outpaint with both methods and both low dtypes (16 cases). Cancellation and encoder-failure cases additionally cover execution-only frozen DiT wrappers and retry predictions (8 cases). CPU cold references do not establish official-weight image quality or physical CUDA behavior.

The initial independent wrapper needed weight/bias delegates because MOSS reads target weight dtype. Initial log and source snapshots retain this fixture correction and the alignment investigation. The initial production suite passed all 48 cases using the common 1536x1536 Outpaint canvas (658.05 seconds); its source snapshot is retained separately. Its old helper supplied an unused expand_left field. The helper now uses the actual canvas/placement fields for the intended 48x32 expansion, and final tests assert that output size and the existing materialization receipt. SSOT defaults are unchanged. Final counts, logs and static/UI checks are recorded in the receipt（非公開証跡）.

Final CPU run: **189 passed, zero skipped** (48 new / 141 existing cases), in 226.07 seconds. Changed Python files compiled and actual API/trainer/pipeline imports passed; CUDA remained uninitialized. Frontend: 65 contracts passed, isolated type-check exit 0 with zero diagnostics, production build exit 0; browser not run. OpenAPI/default checks passed; the option census remains 410 top-level / 450 rows. Main source review found no newer backend/core, backend/api or frontend/src commits after the already ported `2e811ec57` and no dirty source paths; the observed main commit is recorded in the receipt.

## Retention and remaining work

Probe roots are registered before creation. Settings, source/baseline snapshots, logs/XML, inputs/previews, complete logical tensor headers and optimizer metadata are retained under ignored local/moss-materialized-generation-20261021 and registered roots before authorized synthetic/build cleanup. Cleanup is limited to fixed roots and a pinned manifest, with owner/path/link/identity/size/hash/process checks and protected-path/hash verification afterward.

Physical GPU kernels/transfer/performance, official-weight quality/convergence, browser operation and unlisted precision/residency/codec/structure products remain pending. The complete integration remains active.

Authorized cleanup removed **3,504 files / 5,450,819,480 logical bytes**; all **4,691 protected paths / 4,690 regular-file hashes** matched afterward. Remaining probe roots total 24,260,843 logical bytes. Retained 2,281 complete tensor headers and 1,076 optimizer metadata records have zero read errors.

# MOSS source-bound LoRA global summaries (2026-10-18)

Historical LoRA acceptance at `c92089a0`; subsequent FP32 ReLoRA summary support is recorded in [its audit](MOSS_IMAGE_PARTITION_GLOBAL_RELORA_2026_10.md). The boundaries below describe that earlier commit.

Native partition LoRA can own the full FP32 global-summary module alongside its ordinary DiT/caption/Qwen factors. This includes accepted LoHa/LoKr and floating DoRA variants. The rank is the summary bottleneck, while the summary module itself is a full-parameter payload owned at the DiT learning rate. ReLoRA and Control summary payloads remain unimplemented/refused; the overall integration goal remains incomplete.

The artifact stores exact FP32 summary tensors, its existing `sushi.moss.partition_global` geometry/application declaration, and `moss_partition_global_payload` (`moss-global-payload-v1`) with the original summary identity. `none` denotes a source without a summary branch. Otherwise a SHA-256 binds the original declaration and FP32 summary weights. This binds the summary source, not every ordinary DiT weight; normal LoRA base-transfer semantics remain separate.

Generation preserves the source module and computes `original_summary + Σ strength_i*(trained_summary_i-original_summary)`. If the source has no summary, its output is zero. Each payload references the same original baseline, so loading a trained summary over a Full source does not double its output. Floating-point cancellation may round differently from direct replacement. DiT/caption factor application remains in the shared architecture-neutral adapter subsystem.

| Surface | Accepted behavior / evidence | Boundary |
|---|---|---|
| Training | FP32 full summary ownership, checkpoint tensors/metadata and strict constructor/manual continuation | Native partitions and train_unet required; ReLoRA/Control still refuse |
| Algorithms | LoRA/LoHa/LoKr and floating DoRA, source with/without an existing summary | Existing packed-target DoRA refusal unchanged |
| Precision / data | BF16 floating/packed source training, mixed precision off/on; live Qwen and pending-gradient optimizer continuation | Official GPU fused/dequant kernel/quality cross-products remain unaccepted |
| Generation | Multiple positive/negative deltas, independent global layer weight, UNet component selection and the common inclusive step window | Source identity/geometry/FP32/finite/exact tensor-key validation precedes any installation |
| Window / cache | Global activity contributes to file activity and inference-cache signatures, even when ordinary factor strengths are zero | Original Full summary remains active independently of an inactive LoRA window |
| Transactions | Invalid payload preserves the current tree/window; successful unload/cancel/model replacement removes owned entries; postinstall rollback preserves a different owner | Shared session duplicate branch-name rules still apply |
| Metadata | Runtime sampling receipts report source, dimensions, strength/window and actual application per summary payload | No tensor/config change for models without summaries |
| Public surface | Existing API/defaults, LoRA create/read/edit/YAML, Full/LoRA controls and repair actions for other methods | Owner semantic build/type-check and live UI acceptance pending |

The generation summary modules are transient frozen owners and move to the latent device on use. They do not overwrite the source module or its state_dict. Prepared payloads are validated on CPU/meta tensors; the scalar output delta controls interpolation rather than interpolating nonlinear module weights. Generation cache signatures include global activity separately from the ordinary factor pairs. Full training artifacts and their legacy runtime recipes remain unchanged.

CPU results are recorded in the receipt（非公開証跡）. GPU peak memory/speed, official-weight numerical/quality acceptance and remaining feature cross-products are deferred. No GPU was queried/used, no server was started/restarted, and frontend syntax/Node checks do not substitute for owner build/type-check.

Final CPU evidence: **609 distinct cases passed** (41 dedicated; broad run 567 successes, followed by the complete 146-case partition rerun after updating one stale LoRA-refusal expectation). The initial broad failure and overlap accounting remain explicit in the receipt. Node checks passed 37 tests and syntax transpiles passed 13 files. All changed Python compiled and production modules imported with CUDA initialization stubbed; 32 existing defaults agree between SSOT/API/OpenAPI. Final rollback hardening has dedicated failure-injection coverage. Owner build/type-check/live UI and official-weight GPU quality remain pending.

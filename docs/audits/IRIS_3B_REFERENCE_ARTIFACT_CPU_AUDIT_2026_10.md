# Iris Vision/reference artifact CPU foundation (2026-10-11)

Later shared-loop reference wiring is recorded in [the training audit](IRIS_3B_TRAINING_REFERENCE_CPU_AUDIT_2026_10.md).
Public admission and complete continuation remain pending.

## Current boundary

The internal Iris writer and reference-capable loader now preserve dense Vision,
dense Qwen decoder and the versioned image-prefix conditioning recipe together.
The recipe binds native text selection, image preprocessing, Vision geometry,
special token IDs, reference budget, ordering and text-only null conditioning.
This extends [the encoder foundation](IRIS_3B_REFERENCE_ENCODER_CPU_AUDIT_2026_10.md).
Public reference/Vision training and generation are still pending: the ordinary
loader explicitly refuses reference bundles before loading weights, preventing
silent loss of Vision. This interim gate must be replaced by public wiring.

## Implemented and tested

| Surface | Implementation and bounded evidence |
|---|---|
| Single/sharded bundle | Full dense Vision and decoder weights; exact component/shard declarations and bounded paths; FP32, FP16 and BF16 exports |
| Semantic declaration | Strict version/policy/keys, duplicate/size checks, geometry, normalization, dimensions, layer selectors, vocabulary and context checks |
| Joint restoration | Stage both components before mutation; preserve parameter identities; roll back both on application failure or interruption |
| Re-export | Reject dropping Vision or changing inherited conditioning; reject conflicting decoder inputs; invalid exports preserve an existing output file |
| Training foundation | Real tiny local Qwen Vision+decoder optimizer updates with frozen Iris, restored conditions and exact next update using externally restored optimizer state |
| Generation foundation | Actual RGB sampling after private bundle restoration matches the trained source |
| U-net topology | Residual and hybrid main/pixel structures survive single/sharded export and actual RGB sampling |
| Legacy compatibility | Native decoder-only, encoder override and packed quantization regression remains passing |

The production implementations are
[reference_artifacts.py](../../backend/core/models/iris_3b/reference_artifacts.py)
and [loader.py](../../backend/core/models/iris_3b/loader.py); bounded evidence is
[iris_3b_reference_artifacts_test.py](../../backend/tests/iris_3b_reference_artifacts_test.py).
The component reader loads only its selected tensor prefix rather than repeatedly
materializing the complete RGB backbone. Recipe equality and source-weight hashes
identify the restored Vision and decoder components.

## Verification receipt

Changed backend/test files passed py_compile and actual production imports,
including api.routes, with the documented CUDA trigger stubs. The final combined
run of reference_artifacts, text_artifacts, reference_encoder, quantization and
encoder_override tests passed **135 cases in 31.11 seconds**; CUDA remained
uninitialized. The artifact suite contributes 49 cases. The only warning was
pytest's already-imported anyio assertion-rewrite warning.

The initial run exposed tuple-valued normalization in the actual image processor;
canonical JSON normalization fixed the declaration without changing forward math.
Earlier intermediate runs passed 92, 132 and 134 cases. The final receipt includes
the additional vocabulary and re-export guards. A lost terminal receipt was
rerun with a local log; this was verification recovery, not a source change.

## Resource and acceptance limits

Joint restoration keeps CPU backups of both dense components as well as staged
weights. This adds RAM and device-transfer cost; official-weight GPU memory and
throughput are not measured here. Construction still requires compatible local
Qwen tokenizer/processor assets and base weights; the bundle is not standalone.
Vision export is dense floating point. Packed reference compositions have no
acceptance receipt from this slice.

The next optimizer-step test restores an external in-memory optimizer state. It
is not public shared-trainer latest continuation, optimizer bundle membership,
EMA, pending-gradient, RNG or receipt acceptance. Dataset reference selection,
Full/LoRA/ReLoRA/Control ownership, dedicated Vision LR/routing, preview/public
generation and frontend controls remain required. Official-weight image quality,
GPU compositions and owner browser/build/type-check also remain open. No REST
parameter, default or frontend contract changes are made by this slice. The full
requested integration remains active.

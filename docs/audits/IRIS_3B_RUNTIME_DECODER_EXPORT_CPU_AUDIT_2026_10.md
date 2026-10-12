# Iris owned runtime FP8 decoder export CPU audit (2026-10-12)

Loaded quantized exports now preserve owned learned decoders after Iris runtime
FP8 conversion. Ordinary learned text bundles and reference bundles both use a
floating snapshot of the live effective decoder weights. This supersedes the
packed-decoder refusal in the earlier quantized export job receipt.

The live module tree, packed buffers, dtype/device placement and runtime flags
are not modified. E4M3 materialization casts weight and scale to compute dtype
before multiplication. E5M2 uses FP32 multiplication followed by compute-dtype
cast, matching Iris runtime execution. Vision remains unchanged. The strict
native writer still validates complete dense keys, shapes and finite values.
The sidecar records every materialized path, storage dtype and compute dtype.
Existing transformer packed bytes and artifact format remain unchanged.

This creates a larger owned decoder checkpoint and temporary CPU snapshot.
External Qwen assets continue to be resolved separately. Runtime FP8 decoder
execution is pinned to dequantized matmul; a scaled-mm enabled decoder is refused
instead of claiming equivalence. Invalid/nonpositive/nonfinite scales fail before
publication. Other unsupported packed decoder layouts remain explicit failures.

Evidence: repository virtualenv py_compile and real API imports with CPU CUDA
initialization stubs; eight real tiny-Qwen CPU job round-trips cover ordinary /
reference bundles, E4M3/E5M2 and FP32/BF16. Reloaded decoder outputs match exactly,
live module identities and raw packed bytes stay unchanged, and sidecar counts
match runtime conversion. Three negative cases cover scaled-mm, negative scale
and NaN scale with no destination publication or live weight mutation.
The final combined export/quantization/text/reference suite passes146 tests and
12 subtests. Five existing frontend callback/count/error tests pass, and TSX/API
syntax and request/default/state/error/poll paths receive static review.

Owner build/type-check/browser and official-weight CUDA export, memory/disk
measurements remain pending. Owner run176 was active and was left untouched.

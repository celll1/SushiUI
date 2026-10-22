# Iris packed export topology and CPU alignment audit (2026-10-12)

The loaded quantized export job now has actual RGB sampler evidence across
native/residual/hybrid topology, four packed formats and optional learned global
summary: 24 ASGI GET/POST export cases and 72 source/reloaded sampler comparisons.
Hybrid rewiring parameters and summary output weights are initialized nonzero,
so this checks retained learned behavior rather than only identity initialization.
Exact stored bytes, topology declarations, summary declarations/base identity and
external text path are compared. Euler, Heun and DPM++ 2M use identical prompt
features, masks, seed and CFG3. Final measured maximum output difference is zero
on these FP32 CPU fixtures; the assertions retain the existing Iris artifact
comparison tolerance rtol1e-6/atol1e-7.

## Alignment defect and repair

Before the repair, native INT8 had a maximum sampler discrepancy1.1920929e-7.
Native ConvRot DPM++ 2M exceeded the existing tolerance at5.0067902e-6. A Math
SDPA diagnostic increased that case's discrepancy to0.0012215972, so changing the
attention backend was not a remedy. Repeated sampling of the same model matched.
The first differing leaf was unquantized pixel_blocks.0.mlp.fc2: identical inputs
and tensor values produced an output difference1.1920929e-7. Source weight/bias
were64-byte aligned; loaded views had offsets36/4 modulo64, with identical strides.
Cloning the restored plain Linear tensors into aligned allocations eliminated
that reproducer's difference. Packed activation rounding amplified CPU Linear
roundoff from checkpoint view layout.

The loader now clones only unaligned CPU floating Linear weight/bias tensors in
packed artifacts. Already aligned tensors, packed weights/scales/markers, declared
dtypes and stored values are retained. This adds copies for affected floating
Linear tensors; it does not materialize packed weights. Exact restoration and
explicit64-byte alignment assertions cover the repaired invariant. Native
floating-only loader behavior and production attention/defaults are unchanged.

## Evidence and limits

The repository virtualenv performed py_compile and real API imports with CUDA
initialization stubs. The combined job/generic-export/quantization/text/reference
suite passed162 tests plus12 subtests, with72 recorded zero-error comparisons.
The final loader/job/quantization/U-Net suite passes109 tests plus12 subtests,
including the new alignment assertions and existing topology save/load/update
behavior; its72 recorded sampler comparisons again have maximum error zero.
The earlier native ConvRot sharded job test remains bounded separate evidence;
this receipt's24 topology/summary combinations use single-file publication.

Owner run176 was active. Main stayed at7d24f293 with its existing untracked cache.
Official-weight CUDA export/topology/summary compositions, memory measurements
and owner frontend build/type-check/browser remain pending. This receipt does
not establish CPU/GPU kernel equivalence or all option combinations.

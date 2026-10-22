# MOSS compact Full transitions and precision

Compact fine-state modules now participate in the existing explicit Full
structure-transition contract. The shared structural name classifier covers
`rewiring_multiscale`, and explicit topology replacement rebuilds that owner
alongside hybrid, detail and preservation modules. Shared native DiT Parameters
retain object identity. Shape-compatible branch tensors retain their values;
new or resized structural parameters start without moments. Removed branch
moments and EMA tensors are removed through the existing named-state machinery.

CPU cases exercise flatten, pooled removal, compact width changes and interval
changes. Actual Full runs verify shared and compatible named moments immediately
after restore, live Qwen and EMA cadence, saved artifact reload and an ordinary
continuation without the transition flag. Removing learned structures changes
the complete denoising function; this mechanism does not claim quality
preservation for an arbitrary topology change.

## Depth provenance

A model published by compact conversion carries a depth plan whose target
records the conversion's original topology. A subsequent explicit Full topology
transition must not rewrite that original evidence or compare it directly with
the new runtime topology. MOSS now appends a bounded source/target topology chain
inside the hashed depth record. Every link must match the preceding target and
validate against the same native config. Strict reload validates the effective
final topology while retaining the original conversion recipe, parameter map,
metrics and any older depth-plan ancestry.

## Export precision

Full BF16/FP16 output exports retain FP32 compact master tensors. Native
projections still use the requested output dtype. Coarse features are converted
to the compact convolution's actual dtype before the coarse-to-fine projection,
so mixed native/structural precision works without relying on ambient autocast.
Source parameters are unchanged by export, and strict reload retains the
structural tensors exactly.

## Verification and remaining work

The CPU receipt（非公開証跡） records exact runs,
failures and corrections, hashes, py_compile and real imports. CUDA triggers are
stubbed and CUDA remains uninitialized. No GPU, browser, server lifecycle,
package installation or official-weight changes were performed. This backend
change uses existing API parameters; frontend contract/type/build results are
not rerun or newly claimed. Official-model GPU quality, memory/speed, browser
operation and remaining optimizer/offload/codec combinations remain pending.

Final regression: 86 passed. Across all current runs, 150 distinct latest cases
pass, including 24 new compact transition cases. Four earlier failures exposed
published-history topology mismatch and mixed coarse/fine dtype execution;
all four pass after the recorded corrections. Invalid chain sources/targets,
extra keys and overflow are rejected. A second depth conversion after flatten
retains the original compact conversion evidence and reloads exact weights.

Main advanced to `8f9faf9fa`; added changes after `1d98abfa4` concern Anima's
original-codec/frozen-conditioner overfit tools, protocol and GPU parity records.
No shared backend/frontend/OpenAPI implementation delta appeared in that range.
These experiments remain separate from MOSS GPU acceptance.

New probe proposal: 1,832 synthetic checkpoint payload files /
5,408,990,061 logical bytes; 2,758 source/configuration/log files protected.
The shared ignored ledger and fresh-dry-run proposal are under
`local/moss-compact-transition-20261021/`. No deletion occurred.

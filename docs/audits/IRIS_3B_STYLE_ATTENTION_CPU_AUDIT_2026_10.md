# Iris reference style attention CPU audit (2026-10-11)

This accepts an internal attention foundation only. The public Iris pipeline
still refuses style_transfer/style_transfers and the capability table still
hides reference style. No image-reference preparation, step gating/late-release
executor, public API/UI flow or physical CUDA acceptance is implied.

## Numerical evidence

`iris_3b_style_attention_test.py` covers the analytic Iris x/y interwoven
frequency vector at progress 0/.4/1, invalid/unimplemented configuration,
Q-head/KV-head equality and GQA, conditional batch positions, boolean/additive
masks, single and multiple reference stores, ordered stack/common-concept,
zero-strength one-call identity, inference-only guard, real native main-only
capture, exception cleanup and actual native/residual/hybrid injection.

The actual model cases capture one reference batch and inject only batch 1 of
a two-sample target. The selected output changes, batch 0 remains byte-exact,
outputs remain finite, and scope attributes restore. Native capture stores only
image tokens in each main block, excluding text and the pixel head. Ordinary
attention/NAG/generation-swap regression runs ensure the dormant foundation
does not break those paths; active style compositions remain unaccepted.

Final regression: **111 passed**, 7.42 seconds, one existing pytest anyio import
rewriting warning. Modules: style attention, attention, NAG, generation memory.
Changed backend files compiled and imported through actual routes/pipeline
imports under the documented CUDA initialization stubs. CUDA remained
uninitialized. Owner training API continued to report run 176 running.

The initial run had 107 passes and one fixture failure: the real encoder fixture
has batch 2 while the new capture test supplied batch 1 pixels. Matching the
actual fixture batch yielded 108 passes; three actual topology injection cases
then yielded the final 111. No production numerical contract was relaxed.

## Open gates

Pixel reference preparation/noise ownership, per-evaluation scheduler sigma and
CFG branch selection, Heun correction captures, active NAG/LoRA/Control/swap,
cache identity/guards, cancellation and request store lifetime, step gating,
late release and public API/UI wiring remain to implement or accept. Positive
separate style guidance, nonzero RoPE offset and reserved frame RoPE pairs are
refused internally; no ignored option is advertised as supported. GPU
memory/performance/quality and owner frontend build/browser acceptance remain
open. No frontend or API parameter changed in this foundation commit.

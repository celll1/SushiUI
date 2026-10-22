# Iris additive global summaries on packed saved bases

Date: 2026-10-12. Follow-up to the saved Full summary additive-base contract.

## Accepted CPU matrix

INT8, INT8 ConvRot, FP8 E4M3 and FP8 E5M2 sources use summary rank256 so that
the original summary output layer is actually quantized. These are saved full
base artifacts with a packed frozen original summary and a distinct floating
additional summary payload, not a rank that bypasses summary-layer packing.

Twelve direct cases cover the four formats times LoRA/LoHa/LoKr. Actual updates
leave all original summary tensors/buffers byte-identical, optimizer ownership
is unique and excludes the frozen summary, and the added output weight has finite
gradients and changes. Saved additional summary tensors remain FP32 and retain
both summary-base identity and the packed-base function contract. Actual generation
matches the trained function, leaves base state unchanged after release, and
restored adapters reproduce the trained output.

Twelve shared trainer cases cover all four packed formats on native/residual/
hybrid graphs with two-region training, MNT2/GAS2, checkpoint save and generation,
optimizer restoration and uninterrupted-versus-resumed weight comparison. Two
more native shared cases use training-time FP8 E4M3/E5M2 conversion of a floating
saved summary base, exercising its generated companion and subsequent resume.
The shared helper now compares frozen summary states as bytes, including FP8
buffers for which torch.equal is unavailable; dtype equality is checked too.

Conversion may change the original summary's effective weights and stored
identity. The adapter is trained against and bound to the converted saved base.
No floating-source-adapter compatibility with a different quantized artifact is
claimed. Retain the corresponding base for generation and resume. Packed weight
forms still exclude decomposed adapters under the shared Iris policy.

## Results

Preliminary direct subset:12 passed (8.71s). Final full matrix:
**26 passed,1 warning (47.81s)**. Changed backend tests compile and genuinely
import after API routes with CUDA triggers stubbed; CUDA remains uninitialized.
No production code modification was required by this matrix.

Existing frontend source selection, packed-algebra capability policy and saved
summary dimension/base guidance remain applicable. No new parameter/default is
introduced; owner frontend build/type-check/browser acceptance remains pending.

## Bounds

Tiny CPU FP32 compute/training with source packing and native attention. Shared
trainer cases exercise LoRA; LoHa/LoKr use the direct actual-adapter cases. No
official-weight CUDA/memory/quality, BF16 packed compute, public worker/live TCP,
reference-conditioner or broader swap/partition/precision composition receipt.
This supersedes the earlier pending packed saved-summary CPU composition note
only for the stated matrix. Main and its ongoing U-Net work remain untouched.

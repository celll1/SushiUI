# Iris reference gradient routing feasibility (2026-10-11)

At this historical prototype stage, the public gradient_routing_ve option was refused.
The later public-training receipt below supersedes that boundary. Its intended shared
behavior is batch-wide: if the batch has reference images, block text-encoder
parameter gradients while retaining the vision and denoiser learning paths.
Iris Qwen combines Vision and decoder in one forward; detaching its output would
also discard Vision gradients and cannot implement this behavior.

| Requirement | Executed CPU evidence |
| --- | --- |
| Reference batch | Real tiny local Qwen processor/model and Iris RGB flow: decoder gradients absent; finite nonzero Vision and DiT gradients present. |
| Mixed batch | Same batch-wide policy for one referenced and one plain row; forward conditioning exactly equals ordinary conditioning. |
| Decoder checkpointing | Off/on, restoring the original parameter ownership and checkpoint flags before backward. Decoder recomputation is disabled only during routed forward; Vision checkpointing remains active. |
| Plain next batch | With no references, decoder gradients resume through ordinary encoding. |

backend/tests/iris_3b_gradient_routing_feasibility_test.py passes4 cases in1.34s.
The initial fixture inherited a frozen DiT and failed its four positive-DiT
checks in1.33s; enabling DiT ownership made them pass. Real API-first imports and
CUDA-uninitialized assertions are used. This is a prepared lifecycle prototype,
not a public training-option implementation, worker or official-weight gate.

Temporary decoder requires_grad changes alone are insufficient with checkpoint
recomputation: recompute occurs after original trainability is restored. The
prototype records/restores checkpoint flags and bypasses decoder recomputation
for the routed forward. The resulting decoder activation memory cost is not
measured on official weights. A production implementation must handle stopped
encoding and exceptions, serialized lifecycle ownership, mixed CFG/sigma-null,
MNT/GAS, previously accumulated decoder gradients, TE-only no-gradient batches,
optimizer/EMA ownership and strict resume semantic receipts. Public config,
runner, frontend submission and acceptance must move together. No permanent
incompatibility or reference-conditioning quality benefit is inferred.

Current adjacent features are already shipped: reference conditioning is public
for Full/LoRA/ReLoRA/native Control, and dense Vision training is Full-only;
LoRA/ReLoRA/Control freeze Vision. Independent external vision_encoder_path and
train_image_encoder remain refused. VAE bundling/swapping is non-native to the
RGB objective. The exhaustive option census distinguishes these boundaries.

Public routing follow-up (2026-10-12): [IRIS_3B_GRADIENT_ROUTING_TRAINING_CPU_AUDIT_2026_10.md](IRIS_3B_GRADIENT_ROUTING_TRAINING_CPU_AUDIT_2026_10.md) supersedes the
previous routing-refusal boundary. Prototype evidence above remains historical;
worker/GPU and broader compositions are separate gates.

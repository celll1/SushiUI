# Iris default AdamW8bit GPU continuation, October 2026

Evidence: `data/iris_lora_bnb8_gpu_2026-10.json`. This is standalone production
LoRATrainer functionality with official INT8 ConvRot Iris weights and the real
local Qwen3-VL encoder. It checks the API-default optimizer name, not complete
API-default training or live REST/UI coordination.

## Updates and exact restoration

BF16 weight/compute, FP32 rank/alpha8 adapter, native conduit attention, full
activation checkpointing and 512px RGB are used. One generated fox image plus
matching caption, batch/GAS/MNT one, CFG dropout zero and constant LR1e-4 define
the bounded dataset/schedule. Real TE embeddings are loaded from the earlier
actual-encoder cache; this is not a new text encoder numerical comparison.

All618 adapter tensors change after two updates and remain finite. The saved
adapter reloads with exact branch hashes; all618 named optimizer entries compare
exactly to saved CPU tensors/scalars before the third update, with zero fresh
entries. Progress is [1,2,3], restored counters are2 and final counters3. Losses
are0.03495189 /0.03562712 /0.03448784. This is continuation functionality, not
convergence, uninterrupted-run equivalence or complete CUDA RNG acceptance.

Both sessions use bitsandbytes.optim.adamw.AdamW8bit with1190 uint8 state tensors
and2426 float32 state tensors. The probe rejects silent native AdamW fallback or
absence of actual 8-bit state. Small states/quantization maps remain floating;
8-bit does not mean every tensor is uint8. The final adapter SHA is recorded and
rehashed after process exit. Full BF16 training with this optimizer remains open.

Total probe time52.266s includes load/cache/save and restoration checks. Peak
allocated/reserved bytes are8,150,377,472 /8,183,087,104. Cleanup before exit is
19,136,512 /58,720,256. Per-process allocator measurements and responsive IPv4
owner-status reads do not establish isolated throughput, exclusive scheduling
or global GPU-memory restoration. The successful worker PID38988 is absent.
The worktree's existing UserSettings cache fallback is used; no owner DB run,
server restart or owner setting change is performed. min_snr_gamma is unused.

## Optimizer option and frontend scope

Six tiny native CPU checks exercise five RingBuffer-only options on normal AdamW:
cautious, Schedule-Free, r, weight_lr_power and RAdam. The actual shared trainer
completes an update/save while naming the requested ignored flag in its warning.
A sixth check selects Lion Schedule-Free and proves refusal before the factory
or its fallback can run. These are refusal/notification checks, not numerical
acceptance of enabled Iris RingBuffer features. Full/resume fixture regression
brings this round to19 passing CPU cases; real imports leave CUDA uninitialized.

Frontend capability display now distinguishes supportsScheduleFree from
supportsCautious. Only AdamW8bit RingBuffer exposes new Schedule-Free selection;
Lion retains its separate cautious control. Changing to an unsupported optimizer
resets four Schedule-Free fields and numeric input text from central API defaults.
Restored recipes remain intact and show an explicit warning plus a reset action.
Static review covers optional API types, payload fields, stable update callback,
YAML restoration guards and disabled reset while defaults are unavailable. Owner
build/typecheck/browser verification remains pending. Block Swap/Schedule-Free
combinations and public pre-load validation remain separate gates.


## Saved-adapter generation

The saved step3 adapter reloads on the official ConvRot base through the
production generation mixin:309 targets /927 stored tensors, strength1,
native conduit attention, real TE, DPM++1024px/100 steps, CFG default3, seed14.
All100 raw predictions are finite before preview clamp, range[-5.59375,5.59375].
The adapter SHA matches training and is rehashed after generation. Visual
inspection shows coherent fox/fur/snow, without a no-adapter controlled arm or
quality-improvement claim. The local image is
`local/verification/iris_gpu_lora_bnb8_generation_1024/image.png`.

Recorded generation time96.610s includes responsive IPv4 progress polling;
previous localhost-overhead timings are not a fair comparison. Peak allocated/
reserved bytes are8,231,075,840 /8,250,195,968; pre-exit cleanup47,769,600 /
150,994,944. Both worker processes38988/47692 are absent after successful exit.
The linked JSON contains the generation receipt and PNG hash. Live REST/cancel/
disconnect reservations and owner UI acceptance remain separate open gates.

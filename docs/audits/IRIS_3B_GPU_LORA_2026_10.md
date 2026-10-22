# Iris official ConvRot LoRA GPU lifecycle, October 2026

Evidence: `data/iris_lora_gpu_2026-10.json`; standalone shared LoRATrainer,
RTX 6000 Ada, Torch 2.10.0+cu130. This is a bounded functionality probe, not
fine-tuning quality or live REST/UI acceptance.

The official T2I-derived INT8 ConvRot checkpoint and local publisher Qwen3-VL
encoder run with BF16 weight/training precision, mixed precision, native shared
attention, full activation checkpointing, rank/alpha 8, FP32 LoRA masters and
AdamW at 1e-4. RGB is on-the-fly, TE uses real pre-encoded disk caching,
batch/GAS/MNT all one, 512px, bucketing disabled. One generated fox image with
its matching caption is used for two initial updates and one resumed update.
The exact source SHA and settings are retained. No placeholder encoder or fake
model is used.

All 309 LoRA layers / 618 trainable tensors change in the first two updates;
adapter tensors stay finite. Losses are 0.03495189, 0.03579488, 0.03454186.
The restored adapter's branch tensor hashes exactly match step two. All 618
named optimizer entries, including moments and scalar fields, compare exactly
to the serialized CPU state before the resumed update. There are no fresh
entries; counters progress from two to three, and the resumed adapter changes.
Checkpoint alpha tensors account for the larger 927 stored tensor count.
Optimizer moments and saved adapter tensors are FP32. The saved packed function
contract is `iris_dequant_autograd_v1`, with BF16 compute and 198 ConvRot linears.
This pins autograd-capable dequantized base execution; optimized ConvRot training
kernels, other formats/algebras/precision combinations are not accepted here.

The total probe takes 80.844s including two model/encoder loads, identity hashing,
caching, saving and restore checks; it is not a training-speed benchmark.
Peak allocated memory is 8,212,198,400 bytes. After explicit offload/GC/empty-cache,
151,034,880 allocated and 268,435,456 reserved bytes remain before exit. Zero-memory
cleanup is not claimed. The training process PID 27816 is absent after successful
exit. Main backend status is checked before/after and at progress callbacks;
these reads do not reserve the backend slot or prove exclusive GPU ownership.

The isolated worktree has no UserSettings table, so the cache helper logs its
existing fallback warning and uses this worktree's cache directory. No live
owner settings or training DB record is created. `min_snr_gamma=5` is logged as
unused for Iris. No improvement is attributed to it. The schedule continuation
records total_steps 2 -> 3 under constant LR. This checks restoration and a real
additional update, not equality to an uninterrupted three-step run or complete
CUDA RNG restoration. Owner backend/frontend servers were not restarted here.

Remaining gates include public REST/training coordination, previews, full FT,
other adapters and precision settings, hybrid/residual topology, MNT/GAS,
block/activation offload, EMA/fused/REPA, varied real datasets and owner UI/build.


The saved step-three adapter is reloaded onto a newly loaded official ConvRot
base through the production generation mixin, with the saved packed forward
contract. All 309 targets / 927 stored tensors load. DPM++ at 1024px/100 steps,
CFG default 3, seed 14 and strength one completes with all 100 raw forwards finite
before preview clamp; collective prediction range is [-5.59375, 5.625]. The
result PNG hash and matching adapter SHA are recorded in the generation receipt.
Visual inspection shows coherent fox/fur/snow. The image is local at
`local/verification/iris_gpu_lora_generation_1024_retry/image.png`.

Generation takes 533.860s with 8,231,075,840 peak allocated bytes. The base is
pinned to its saved autograd-capable dequantized execution; these timings are
not comparable to the earlier optimized standalone ConvRot generation. There
is no controlled no-adapter/same-function arm, so no image difference or quality
improvement is attributed to training. One initial generation attempt stops when
the owner API refuses a progress-check connection; no result is accepted from
that attempt. Its process is terminal before retry, and both status endpoints
respond idle before the retry. No backend restart is performed here.

After the successful mixin's normal offload/allocator cleanup, 47,769,600
allocated and 150,994,944 reserved bytes remain before process exit. The failed
and successful generation PIDs 30008/32300 are absent afterwards. These bounded
standalone results do not prove live API reservations, GPU cancellation,
exclusive scheduling or restoration of the global GPU memory baseline.


Later saved-full verification measures approximately 2.046s per localhost status
request and immediate response from the same 127.0.0.1 endpoint. This historical
LoRA probe polls two endpoints at each progress event, so its recorded 533.860s
includes diagnostic network overhead. The reusable probe now uses IPv4; these
historical measurements are retained and cannot establish a model execution
speed difference. See `IRIS_3B_GPU_FULL_2026_10.md` for the later bounded full
training and saved-model generation evidence; other full paths remain open.

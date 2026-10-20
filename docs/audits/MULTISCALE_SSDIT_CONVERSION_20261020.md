# Compact fine-state ssDiT conversion

Implementation and CPU/static verification completed2026-10-20. Actual CUDA
smoke and real-checkpoint comparison completed. Production startup acceptance
is pending; no candidate has been adopted.

## Scope

The user's correction concerns losing fine features when reducing N, not D.
The earlier phase packing/CNN work retained high-N full-width FFNs and did not
solve that training cost. This implementation keeps pretrained low-N,D native
DiT blocks and adds independently evolving high-N,C dense ResNets, with
timestep conditioning and bidirectional coarse/fine coupling. Encoding and
decoding occur at interval boundaries. The full-D entry bypass remains once
per interval and is included in activation ownership.

Shared code lives in `core/rewiring/multiscale.py`; Anima currently supplies the
native condition adapter. Unsupported architectures, prefixes, video/group
axes, nested regions, teacher replay and compressed-skip encoder replay are
refused. This is an SDXL-inspired conversion, not an unmodified SDXL transplant.
See `docs/decisions/MULTISCALE_SSDIT_CONVERSION_DESIGN.md` for primary sources,
initialization, API recipe, limitations and acceptance conditions.

Adding a compact branch to an existing pooled interval has exact initial output
preservation. Converting previously fine native blocks to coarse processing is
an approximate change requiring measured calibration and held-out generation.
VAE, latent channel/stride contract, velocity head and bridge/R are unchanged.
No teacher prediction or clean target is added to inference inputs.

## Verification completed before GPU interruption

- Scoped CPU/API suite:38 passed, including FP32/BF16 exact initial output,
  live fine-conv/feedback gradients, explicit coarse/fine tensor dimensions,
  all-gradient checkpoint parity, halo-local convolution agreement, trained
  stage depth insertion, native artifact publication/reload, named optimizer
  moment preservation, invalid layouts, cancellation and OpenAPI/default parity.
- Broader CPU regression:255 passed,13 deselected, CUDA context uninitialized.
  CUDA-specific cases were separated from the CPU run, not reported as passes.
- Changed backend files compiled and really imported with only CUDA triggers
  stubbed. GPU execution remains a separate unstubbed opt-in test process.
- Frontend isolated type check: exit0, zero diagnostics. Production build:
  exit0. Source review covers API/default/preview/start/cancel/error/selection
  paths. Browser interaction has not been tested.
- Reload initially exposed sub-micro FP32 convolution layout differences;
  equal weights, equal eval modes and cloned contiguous parameter layouts give
  exact equality. No tolerance was relaxed to hide missing structural weights.
- Broad testing exposed an existing MiniT2I callback whose positional context
  is called `grid`. Common runtime now sends the optional operator grid only
  when the callback declares it keyword-only; native MiniT2I parity passes.
- One initial mixed CPU/CUDA collection failed six CUDA cases due to CPU test
  stubs and that MiniT2I bug. A separate old CPU process was retired after
  replacement checks completed; no learning or server process was stopped.

The JSON conversion UI exposes `multiscale_regions`, optional new interval
bounds and widths through authoritative defaults. `keep_best` selects using
reserved fitting-only rows, including initialization as a candidate; public
holdout prompts remain outside selection. A snapshot's measured bytes and
selected update are recorded. Surviving native weight/optimizer names remain
stable; new compact modules start with fresh optimizer state. Compact per-block
parameters remap on later depth insertion/removal.

## Pending consolidated GPU experiment

Use a newly normally stopped run184 checkpoint for every cell. Protect its
checkpoint, optimizer and state with hashes. Compare the original6F16C6F,
exact middle augmentationC256, and2F24C2F with compact fineC256/C512 in source
blocks2-5 and22-25. Source middle6-21 stays unchanged. Match Euler40, CFG3.5,
seed, precision and prompt-disjoint portrait/full-body/landscape conditions.
Calibrate128 updates using three other prompts and fitting-only selection.
Report initial/selected/rollout errors, generation matrices, measured BS4
forward/backward/update time, allocated/reserved VRAM, parameters and counted
MACs. The experimental publication tolerance1 is not the default0.05 gate.
No failed cell may be called accepted or promoted.

After GPU children exit, restart the idle backend through its API only if
necessary to load the new schema, and resume the pristine original run184
without changing parameters/sample configuration or mixing probe updates.
Confirm new finite training updates and named optimizer restoration; a start
receipt alone is insufficient.

Private evidence root: `outputs/audits/multiscale_ssdit_20261020`, registered
before artifacts. Isolated frontend verification: `outputs/frontend-verification/check-yC1IF7`.
Both remain ignored. Images, latents, weights, optimizer state, teacher images
or reproductions and probe inventory are excluded from Git. The preexisting
`frontend/.package_hash` change is not part of this work.

## Live comparison handoff,2026-10-20 22:56 JST

Implementation commit952861fda. Final scoped CPU40 passed after the last edits.
One cooperative production stop completed at148151, following the request at
148150. Checkpoint/optimizer/state were copied and hash-verified. All four
unstubbed CUDA smoke cells passed in12.82s: FP32/BF16 with/without checkpointing,
exact initial output and three-update growth of fine convolutions, condition
projection, encoder and coarse feedback. This is tiny-native-model acceptance,
not proof of real-checkpoint generation fidelity or speed.

The one owned suite is running in exec session66030, now in real-checkpoint
generation. Durable progress and recovery instructions are in the ignored
probe root. A bounded20-minute follow-up was created and app-view verified;
normal unchanged progress remains quiet. Generation matrices, performance,
default0.05 acceptance and pristine production startup remain pending.

The completed isolated frontend build is cleanup-proposed:312740270 logical
bytes, approximately0.291GiB. Owner approval is required before deletion;
it remains present. Source backup and candidate evidence remain protected.

## Completed GPU comparison,2026-10-20 23:16 JST

All seven suite children exited0: four CUDA smoke conditions, real-checkpoint
generation, four BS4 benchmarks and matrix rendering. Suite finished23:10:28 JST
and requested pristine production resume once at23:10:28 JST. No OOM cell.

All generation comparisons use the protected148151 checkpoint, Anima28/D2048,
Qwen2.1 VAE64ch/stride16, native external latent `[1,64,1,64,64]`, internal80ch
with bridge/R, velocity, SDXL-like modules and adaptive_parent_v1. Euler40,
CFG3.5 constant,1024square; portrait/full-body seed611809507 and landscape
seed918273645. FP32 masters/state/CFG/Euler/VAE, BF16 denoiser; FlashAttention.
Three different fitting prompts use native-SDPA calibration,128 updates at1e-5.

### Preservation and calibration

Existing-middle CNN256 augmentation is an **uncalibrated identity control**.
All three full-generation latent and RGB MSEs are exactly0 relative to source.
It does not establish a quality improvement after training that fine branch.

For compact256 and512, low-N native processing replaces source blocks2-5 and
22-25, giving2F24C2F; the original coarse middle6-21 remains inherited. The
initial/selected generations preserve composition, face, hair and landscape
details with small pixel changes. Both widths have identical predictions and
images because zero-output fine paths remain at initialization. Source
full-body block artifacts remain visible; they are not corrected here.

| Held-out generation | Compact latent MSE | RGB PSNR vs source |
|---|---:|---:|
| Portrait |0.000338643|42.284dB|
| Full body |0.000131816|43.566dB|
| Landscape |0.000119862|46.415dB|

Compact256 and512 both have selected held-out relative RMS0.686662%, and
own-trajectory relative RMS0.685214%; worst reported stratum0.766513% passes
the default5% prediction tolerance. This is measured preservation on three
prompts, not long-term training or general quality acceptance.

Both128-update trials worsened fitting-only validation. Initial relative RMS
was0.779010%; raw final trial validation was17.4409% at256 and17.6748% at512.
The reserved fitting rows selected **update0** for both. Public holdout did not
select the state. Final published/reloaded candidates and the post-selection
matrix therefore equal initialization. There was no successful calibrated
improvement. The raw final trial weights/images were not saved; a raw128-update
generation matrix is unavailable and must not be confused with selected-state
images. A later diagnostic should retain raw trial artifacts before selection.

All four original matrices, including both detail views, were inspected, then
`matrix_verified_init/fitted` and detail versions were rendered with explicit
control/selected-update0 labels. These remain private ignored image artifacts.

### Training cost and generation cost

Matched RTX6000Ada BS4/1024, FP32 weights/BF16 compute, Flash native attention,
fresh AdamW8bit, three warmups plus ten measured updates. Each update includes
forward, backward, global clipping and optimizer. Resident-activation benchmark
excludes TE/VAE/data and production per-parameter clipping; it is not an actual
end-to-end production throughput measurement. Token-grid checkpoint policy/count24
is held constant, with native grid-dependent placement. Source/augmentation mask
0-17,22-27; compact mask0-21,26-27. Narrow fine work is checkpointed separately.

| Structure | Update sec median | Speedup | Peak allocated GiB | Peak reserved GiB | Counted forward TMAC/BS4 | Parameters B |
|---|---:|---:|---:|---:|---:|---:|
| Original6F16C6F |2.5199|1.000x|23.3599|25.1855|19.2739|2.09694|
| Original + middle CNN256 |2.5738|0.979x|24.2882|26.1348|19.6691|2.14205|
| Compact2F24C2F + CNN256 |1.5766|1.598x|23.3939|25.3945|11.5984|2.12107|
| Compact2F24C2F + CNN512 |1.6113|1.564x|23.8145|25.3848|12.1310|2.16407|

Compact256 reduces update time37.44% and counted forward MACs39.82%;512 reduces
time36.06% and MACs37.06%. Memory is essentially unchanged at256 and increases
at512. All native weights remain, extra fine weights/gradients/optimizer and
additional full-width entry bypasses offset activation savings. Counted MACs
exclude norms, softmax, RoPE, pooling/layout/codec, backward and recomputation;
1MAC=2FLOPs. Do not treat the count as whole-training FLOPs.

Mean Euler40 denoising times across the three prompts:11.0025/11.4386/7.5299/
7.6143sec for source/augmentation/compact256/512. Denoising peak allocated:
8.1751/8.3522/8.2768/8.4419GiB. These exclude VAE decode; decode-inclusive peaks
are21.0969/21.2702/21.1963/21.3593GiB. Timing differences before versus selected
generation are measurement variation because selected weights equal initial.

The speed benefit comes from coarsening expensive native DiT work, not from a
trained CNN replacing those operations' function. This experiment establishes
faithful initialization plus potential fine-state capacity, not trained fine
detail gains or superiority of width512 over256.

### Production recovery boundary

At23:12:56 JST, API reports running/initializing at148151. Its old finite DB loss
0.3895824254 is not evidence of a new update. At23:14:18 JST, full params and
sample configuration exactly match pre-stop snapshots. Latest log confirms
loading the original148151 path and original token_grid24 mask0-17/22-27.
There is no compact candidate in production. Named optimizer restoration and
step>148151/new finite loss remain pending; startup follow-up must check these
without restarting or changing the run.

The ignored probe root now contains52260985484 logical bytes (48.67GiB),
including its protected14003409241-byte source family (13.04GiB); do not sum
parent and child registrations. Retain source for recovery/rollback and three
converted candidates plus matrices for owner review. The separate312740270-byte
isolated build remains cleanup-proposed and undeleted. No new model/image/
latent/teacher reproduction or inventory file is tracked in this audit commit.

Later confirmation: the owner's next authorized overfit interruption stopped
the original production run at148408 with finite loss0.5607244372. Params/sample
match this comparison's snapshots, and757 named optimizer tensors had restored.
Thus the148151 production restart did advance before the new experiment.
Its old startup follow-up was paused and superseded by the native multiscale
overfit supervisor, which owns the next pristine production resume.

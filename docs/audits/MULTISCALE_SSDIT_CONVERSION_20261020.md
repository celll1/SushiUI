# Compact fine-state ssDiT conversion

Implementation and CPU/static verification completed2026-10-20. Actual CUDA
smoke passed; real-checkpoint comparison is running. Production recovery is
pending; no candidate has been adopted.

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

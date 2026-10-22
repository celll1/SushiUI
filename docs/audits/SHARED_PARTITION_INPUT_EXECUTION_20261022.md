# Shared expanded-input partition execution

The owner authorized removing repeated DiT/CNN work for identical expanded
partition inputs, preserving global adapters and the objective, and comparing
the same run185 checkpoint at BS4/1024,1280,1536 before a pristine resume.
GPU comparison is complete and passes the predeclared acceptance criteria.
Pristine production recovery is confirmed, including new finite updates and
complete named optimizer restoration.

## Contract

`core.training.partition.execution` groups exact input rectangles in stable
first-occurrence order and retains every original core index. Each audited
architecture supplies identical noisy state, conditioning, positions and
full-canvas context within one conditional or unconditional pass. Different
passes are never cached together. Active dropout, stochastic block routing,
random activations and stateful normalizations fall back to independent inputs.
Initialized distributed training also falls back so rank-dependent group counts
cannot alter collective ordering.
New architecture adapters must audit this context contract before using grouping.

Anima, Qwen2.1 and Ming training retain their native partition/global-adapter
forward even when an input box covers the full canvas. Each core keeps its
original area weight, guidance/cap, reconstruction loss and per-image exposure
statistics. Core losses sharing one forward are summed before one backward.
Non-leaf conditioning/reference graphs are retained until the last input group.
Anima's selected crop-decode core still decodes once with its original bounds;
that input group runs last to preserve the VAE residency ordering.

Plan geometry and logical region/token metrics remain unchanged. Additional
`*_partition_unique_inputs` and `*_partition_executed_input_tokens` metrics show
conditional input grouping; they exclude null-teacher passes and checkpoint
recomputation. Existing generic metric rendering accepts these scalar entries.
No API parameter, default, run setting, saved weight or optimizer format changes.
Generation partition execution is outside this training-only optimization.

## Verification boundary

CPU tests cover distinct/equal/nonconsecutive boxes; independent-vs-shared
linear core gradients in FP64; native Anima/global/LLM/condition gradients,
checkpointing, guidance, asymmetric halos, stitched debug and crop-decode.
Native Qwen/global and encoder-gradient controls also cover capped/uncapped
guidance. Ming coverage includes multi-frame weights, references and shared
conditioner graphs. Numerical identity is mathematical, not a guarantee of
bitwise BF16 gradient accumulation: combining upstream core gradients rounds at
different points from separate backwards.

Private real-checkpoint parity compares prediction, loss and every gradient
before clipping. Predeclared BF16 acceptance is exact deterministic predictions,
loss difference below1e-6, identical gradient presence and global/whole-model
relative gradient L2 <=1%. Timing uses three warmups and ten full updates per
condition, FP32 masters/BF16 compute, Flash self-attention, the same token-grid24
mask and AdamW8bit/per-parameter clip8. Fresh identical optimizer initialization
is used per timing condition; probe updates never enter production. Resident
timing excludes TE/VAE/data/debug/sample/cache phases and is not end-to-end
production throughput. Peak allocated and reserved memory are reported separately.

One supervisor owns normal stop, hash-verified checkpoint/optimizer/state backup,
all serial GPU children and one unchanged-config resume. No server restart is
needed: the fresh training subprocess imports the new execution code. A resume
receipt alone is not acceptance; require new finite progress beyond the saved
step and named optimizer restoration. Run184 remains stopped and untouched.
Only code/tests/text enter Git; private checkpoint and benchmark evidence stay
ignored and inventory-accounted. No deletion is authorized by this task.

CPU regression:178 passed,65 deselected (focused partition/guidance selection,
CUDA cases excluded), in a process with CUDA initialization stubbed. The new
Ming learned-padding fixture initially used uninitialized native padding tokens;
initializing them as existing native tests do removes that fixture failure
without relaxing gradient tolerances. An earlier broad unprivileged run hit an
unrelated Qwen checkpoint-export access denial; both export conditions and the
two final crop/RNG cases pass with required execution permission (4 tests).
Final syntax and real imports pass without initializing CUDA. The native GPU
comparison below ran in separate, unstubbed processes.

The final distributed-admission/crop/RNG subset passes29 tests. The normal-stop
POST exceeded the client's60-second response deadline, but the single request
did stop production at7681 and saved checkpoint, optimizer and training state.
Read-only stopped/idle status and the final save log confirm completion; no
second stop is sent. The recovery supervisor continues source protection and
the previously authorized comparison from that stopped state.

## Real-checkpoint GPU results

All nine children exited0 and the recovery supervisor completed at
2026-10-22T09:49:51Z. They loaded the same normally stopped run185 checkpoint,
step7681, SHA256
`63d9fec6ab1faf687a528a5ddba0ca613039d0e3e34a14baa62c2d8e044b792d`.
The model is native Original Anima16ch/stride8, velocity, D2048,
6F16C6F+SDXL-like+high-N CNN256+adaptive_parent_v1. Its trained global adapter
remains enabled, with the LLM adapter trainable exactly once at2e-7.
The baseline executes the preserved pre-change partition implementation,
including global context, rather than replacing it with an unpartitioned call.

### Prediction, objective and gradients

| Square resolution / BS4 | Native forwards before / after | Prediction max abs | Maximum loss difference | All-gradient relative L2 | Global-adapter relative L2 |
|---|---:|---:|---:|---:|---:|
| 1024 | 1 / 1 | 0 | 0 | 0.3447% | Not used: naturally unsplit |
| 1280 | 2 / 1 | 0 | 0 | 0.6174% | 0.3558% |
| 1536 | 2 / 1 | 0 | 0 | 0.6338% | 0.2773% |

Gradient presence matches for every parameter:937 tensors at1024 and942 at
1280/1536, including all five global-adapter tensors. The latter have positive
reference squared norms0.00674620 and0.00332208 respectively; matching zero
gradients cannot explain the global-adapter result. Every comparison passes
the original exact-prediction, loss<1e-6 and relative-L2<=1% gates.

Gradients are not bitwise identical. Even the1024 control, which executes the
same unsplit computation twice, varies0.3447% in this BF16/Flash execution.
The split comparisons additionally change where upstream core gradients are
summed before BF16 backward. These measurements establish bounded numerical
agreement for the tested checkpoint and inputs, not exact optimizer trajectory
identity or cross-architecture GPU acceptance. Qwen/Ming have CPU execution and
gradient coverage; this real-weight GPU comparison is Anima only.

### Full-update timing and peak memory

Three warmups precede ten measured updates, using BS4, FP32 masters/BF16
compute, Flash attention, token_grid24 mask0-17/22-27 and fresh AdamW8bit in
each condition. Each update includes forward, backward, active per-parameter
clip8, global clip and optimizer step. The private clip warmup is0 to include
clipping cost; production retains its original200-step warmup.

| Resolution | Median seconds before / after | Update-time reduction | Peak allocated GiB before / after | Peak reserved GiB before / after |
|---|---:|---:|---:|---:|
| 1024 | 2.7425 / 2.7806 | -1.39% | 24.63 / 24.63 | 26.53 / 26.53 |
| 1280 | 8.5624 / 4.4530 | 47.99% | 37.29 / 29.39 | 39.98 / 31.98 |
| 1536 | 12.9217 / 6.6328 | 48.67% | 43.71 / 35.72 | 46.41 / 38.55 |

The unsplit1024 control has unchanged execution and peak memory, with a small
timing variation. At1280/1536 both logical loss cores expand to the same full
canvas:6400/9216 input tokens each. Their native forward/backward is now shared
once while both core objectives remain. Update speed improves1.923x/1.948x,
and allocated peak falls7.90/7.99GiB.

The1280 baseline has one23.27-second outlier; its mean is9.9903 seconds versus
4.4601 after. At1024 the means are2.7365/2.7767, and at1536
13.0305/6.6336. The table uses medians without discarding observations.
These are short, sequential resident-activation benchmarks, not repeated
randomized trials. They exclude production activation dispatch, data handling,
TE/VAE, sample/debug/cache and checkpoint saving. Production retains dispatch
and its async2GiB budget; end-to-end training improvement must be measured from
subsequent real updates. No comparison update or fresh probe optimizer state
was published to production. No new Original28F speed baseline was measured.

## Production recovery boundary

The supervisor checked protected checkpoint/optimizer/state hashes and unchanged
params/sample before requesting one pristine185/latest resume at
2026-10-22T09:49:51Z. The read-only snapshot at09:55:42Z reports run185 active,
initializing at the old7681/loss0.1220816001, captions116606/116606. Params and
sample responses exactly match the pre-stop snapshots. The new log identifies
the original7681 source, native Anima, token_grid24 mask0-17/22-27 and
LLM-adapter trainable=True. At that snapshot named optimizer restoration and a
new finite update beyond7681 were still pending; the old loss was not evidence
of recovery.

The startup-only read at2026-10-22T10:45:00Z confirms run185 running/training at
step8347, loss0.4174843431 and LR7.5e-7:666 production updates beyond the saved
7681 source. The new training log explicitly reports942 named optimizer tensors
restored,0 fresh, and the LLM-adapter LR unchanged/reapplied at2.000e-7.
Params and sample responses still exactly match their pre-stop snapshots.
The native16ch/stride8 velocity head,6F16C6F+SDXL-like+CNN256,
adaptive_parent_v1,D2048, global adapter, adapter training and token_grid24
mask0-17/22-27 are preserved. The protected checkpoint header independently
records16 input/output channels, native VAE16ch, D2048, the same rewiring spec
and all five global-adapter tensors. Production initialization/recovery passes.

The scheduler reports total-step remapping warnings during restored batch-plan
construction, finally3801425 versus the old3801426. Its messages preserve the
schedule through7681 and remap only the remaining interval; observed LR remains
7.5e-7 and no run setting was edited. The stale process-status step0 is ignored.
This check establishes recovery, not an end-to-end speed comparison from mixed
resolution production updates.

Run184 remains outside this operation. No server restart, model/config change,
probe promotion or artifact deletion was performed. Startup-only acceptance is
complete and its follow-up is paused; no further start/stop or GPU work is needed.
The protected source remains retained for reproducibility and owner review.
Only this text is committed with the result; private reports, synthetic test
exports, checkpoint/optimizer and the inventory stay ignored. No frontend code,
type-check, build or browser validation was changed or run in this result pass.

## Production speed observation without interruption

The owner subsequently requested resolution-specific production timing/memory
comparison without stopping run185. Only existing logs, TensorBoard scalars,
read-only SQLite and one status read were used; no GPU job or run/config change
was made. The status read found run185 active at8449, temporarily filling its
normal latent cache. The analysis snapshot contains7676 initial-session rows
(steps1-7676) and761 resumed-session rows (7682-8442). TensorBoard has the actual
per-step `train/loss` event times; SQLite timestamps are bulk-flush times and
are unsuitable as per-iteration timers.

The configured BS4 run actually executes BS1-4 batches. Dimensions and actual
BS are absent from the ordinary metric rows. The primary comparison therefore
uses only steps with saved batch geometry in the gradient-spike log, conditional
training (`cfg_null_frac=0`) and the same actual BS1. These records are selected
by gradient events, not a random or exhaustive sample. The before samples span
steps222-2741, and after samples7749-8424; they are not matched prompts, noise,
weights or immediately adjacent batches around the stop.

Families1024/1280/1536 refer to configured base-resolution buckets, including
aspect ratios, not three square image sizes. Dimensions match the shipped
bucket table with32-pixel alignment. The table reports medians:

| Base-resolution family, actual BS1 | Seconds/iteration before / after | Time reduction | F/B peak allocated GiB before / after | Samples before / after |
|---|---:|---:|---:|---:|
| 1024 | 1.0983 / 1.1167 | -1.68% | 20.69 / 20.70 | 126 / 42 |
| 1280 | 2.3678 / 1.3736 | 41.99% | 26.82 / 21.12 | 46 / 7 |
| 1536 | 3.3885 / 2.0155 | 40.52% | 28.06 / 21.70 | 87 / 22 |

Seconds/iteration is approximated by successive loss-event wall times. The
interval contains the previous optimizer/loop tail and the current preparation,
conditioning and forward/backward, rather than two exact update-boundary
timestamps. Initial200 and first50 resumed updates,100-step debug/save
boundaries at residues0/1, and gaps over30 seconds are excluded. These rules
remove startup, periodic auxiliary work and long waits; they do not measure
whole-session elapsed throughput. Medians retain shorter data/cache/CPU waits.
The primary1280 after sample is small (7), so these are observational estimates.

`activation_dispatch_peak_gib` resets before each forward/backward and records
allocated peak at its end; it is not a process-cumulative peak or reserved VRAM.
Reserved and Task-Manager total memory are not recorded per production step.
The1280/1536 BS1 primary samples do not offload; activation dispatch remains
enabled. Observed allocated savings are5.70/6.36GiB. Their partition wall-time
medians fall1.9109->0.9593 and2.9167->1.5615 seconds, while fixed optimizer,
conditioning and loop costs remain. The unsplit1024 control remains similar.

Exact-shape checks support the same interpretation. At832x1152/BS4, medians
are2.7872->2.7623 seconds and24.0557->24.0602GiB (17/5 samples). At
1248x1728/BS2 they are6.0153->3.3233 seconds and32.2441->24.2332GiB
(13/3). At1248x1728/BS4 they are11.8230->6.1346 seconds and
41.9288->33.9419GiB (13/1); the single after observation is only a reference.
There is no geometry-confirmed1280/BS4 after sample in this snapshot, so no
production BS4 result is invented for that family.

The broader mixed-BS snapshot shows shared execution on336 eligible split
steps (69 classified1280,267 classified1536), with35 other split steps retaining
two distinct inputs. Such steps can preserve little or no speed benefit, as
seen in narrow/tall buckets; grouping never merges different input rectangles.
Base-family inference from largest-input area is supplemental: one unmatched
token-area row is excluded, and extreme aspect ratios require geometry checks.
These mixed-BS aggregate timings are retained privately, not used to claim a
fixed-BS speedup. The controlled same-checkpoint GPU comparison above remains
the causal comparison; production observations confirm the improvement applies
during actual training, without establishing an exact run-wide speedup.

Private numeric evidence is stored under the existing ignored, inventory-accounted
probe root: production metrics snapshot, scalar event times, geometry-only
records and comparison review. No image, caption, latent, weight or raw dataset
content is committed. The completed startup automation remains paused.

The subsequent [batch-utilization audit](RUN185_BATCH_UTILIZATION_20261022.md)
reconstructs the exact saved epoch plan and validates702 independent geometry
records. It supplies complete observed BS distributions and removes the
spike-only geometry restriction for later timing analysis; the smaller tables
above remain historical observations from their stated snapshots.

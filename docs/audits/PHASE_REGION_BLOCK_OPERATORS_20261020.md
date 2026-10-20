# Lossless region state and multi-block operator comparison

## Outcome

Implementation `152392c9d` adds an explicit mean/detail region option and shared
phase-grid CNN operators to native depth conversion. All twelve real CUDA smoke
cases and all eight batch-four benchmark processes passed. This establishes
execution, gradients and artifact restoration; it does not establish fidelity.

On the same run184 step146102 checkpoint, mean/detail expansion alone and raw
packing preserve the source closely on most held-out generations. Raw packing16
changes the full-body character's hair color. The tested 192-update calibration
worsens every packing candidate's held-out prediction and generated-image
agreement. CNN calibration reduces native-prediction error, but none of the CNN
candidates retains the source composition and detail adequately. Every calibrated
candidate fails the ordinary 0.05 preservation gate in at least one stratum.
The experimental publication tolerance of 1 allowed inspection of failures; it
is not acceptance and no candidate was promoted.

The expanded candidates are slower and use more training memory than the
original pooled U-Net. Packing16 reduces counted forward MACs by 9.01% relative
to expansion alone but observed update time by only 1.32%. CNN16 improves update
time by 18.01% relative to expansion alone, while still taking 47.56% longer than
the original U-Net and failing output preservation. These are single-process
observations, not statistical speed guarantees.

## Source and structure

All cells use the protected step146102 checkpoint, SHA256
`436237194319f478131313d90c5b42028244bee039cdb824d0bf7684584ee1d6`.
The checkpoint, optimizer and resume-state family were copied and hash-verified
after one cooperative stop. The source files were checked unchanged before
production restart. Local reports and images are under
`outputs/audits/phase_regions_20261020/`; none are committed.

Common components are Anima's 28-block DiT, D2048, trained SDXL-like boundary,
local and compressed-skip modules, and `adaptive_parent_v1`. The VAE is Qwen2.1,
64 channels with spatial stride16. At 1024 square, the diffusion state is the
VAE's normalized native `[1,64,1,64,64]` lattice. The inherited internal80,
bridge/R velocity path, parent2x2 token lift and patch2 remain intact. The latent
refiner is off. This experiment does not migrate channels or prediction heads.

| Cell | Middle16 blocks | Selected operator blocks, zero based |
|---|---|---|
| Original U-Net | N1024; outer6+6 are N4096 | None |
| Mean/detail only | N4096, native Attention | None |
| Packing4 / CNN4 | N4096; other blocks native | 12-15 |
| Packing8 / CNN8 | N4096; other blocks native | 10-17 |
| Packing16 / CNN16 | N4096 | 6-21 |

The new recipe field is `phase_regions`, defaulting to an empty list. Its
explicit execution port currently supports Anima images; unsupported ports,
joint prefixes, nested phase regions and incompatible replay paths are refused.
The reusable coordinate/runtime machinery does not imply verified execution on
every architecture. Existing individual operator ports remain Anima and Krea2.

The region carries a mean plus three independent Haar detail coordinates for
each 2x2 group. Zero-initialized, tanh-bounded per-channel input gains let native
blocks initially consume repeated parent means while preserving the detail
state. Output residuals update both mean and detail. Trained boundary/local/skip
modules remain in their inherited mean coordinates. No stored teacher branch
is required in the converted model. Input-gain gradients and saved reload were
verified, including remapping gains when depth changes.

Packed self-attention operates on four phase sequences, each N1024 with D2048;
it is not one dense D8192 block. QKV, output projection, FFN and cross-attention
still process all4096 positions. Packing itself is reversible; attention is
approximate, with a depthwise local and rank128 correction. CNN uses shared
depthwise3x3/rank128 nonlinear1x1/global-mean processing on four phase grids.
Anima's CNN port removes self-attention Q/K projections and Q/K norms, retaining
V/output projection, FFN and conditioning. All other middle blocks run fine
native Attention, rather than remaining at the source's coarse grid.

## Generation and calibration protocol

All displayed prompts are held out from fitting and ridge calibration:
portrait of a brown-haired, blue-eyed woman under cherry blossoms; fully clothed
character-B in a garden; and a river/bridge/village landscape. Portrait and
full-body seed is611809507; landscape seed is918273645. Every column uses the
same prompt, negative prompt, seed and source checkpoint. Full prompt strings
are retained in local `cases.json`.

Generation is1024 square, Euler40, constant CFG3.5 and shift3.1581929097.
Masters, diffusion state, CFG/Euler arithmetic and VAE are FP32; model/autocast
is BF16. Final comparisons use FlashAttention and the training SplitLinear IO
layout. Text is encoded once and its encoder is offloaded before generation.
Converted final checkpoints are loaded through the normal loader. Initial
images precede ridge and all gradient updates.

Fitting uses three other prompts: a clothed adult reading in a library, a red
bicycle and an empty Japanese room. Teacher noisy trajectories use20 steps and
eight captured states per prompt. Bounded rank128 mean-coordinate ridge uses
at most four fitting rows per replaced layer. It is followed by128 global
fallback and64 global updates at1e-5, using native SDPA. Only selected attention
operators and phase input gains are fitted; FFNs and nonselected native block
weights are asserted unchanged. Teacher prediction targets are used only for
offline calibration, not as an inference input or a retained teacher model.

### Held-out native velocity error

Values are relative RMS percent. `Before` precedes calibration; `Ridge` follows
only the linear solve; `After` follows all192 updates. `Rollout` evaluates the
teacher and candidate on the candidate's held-out generation trajectory; it is
not RGB error. The last column is the maximum over all recorded final and
rollout strata, including early/middle/late noise and individual prompts.

| Operator | Before | Ridge | After | Rollout | Worst final stratum | All strata <=5% |
|---|---:|---:|---:|---:|---:|---|
| Packing4 | 0.643 | 0.650 | 3.256 | 3.302 | 5.553 | No |
| Packing8 | 0.643 | 0.656 | 5.269 | 5.632 | 9.336 | No |
| Packing16 | 0.640 | 0.656 | 7.797 | 7.827 | 11.055 | No |
| CNN4 | 8.621 | 7.779 | 6.257 | 5.068 | 7.489 | No |
| CNN8 | 16.093 | 16.066 | 11.151 | 9.520 | 13.976 | No |
| CNN16 | 33.307 | 34.534 | 19.624 | 15.169 | 21.256 | No |

For packing, even aggregate held-out error increases after fitting, so the
final state must not be described as better than initialization. This experimental
run did not revert a degrading fit to the best preservation checkpoint; an
improved calibration policy is future work, not a result of this comparison.
CNN16 lowers prediction error while RGB agreement
worsens, demonstrating that this native-prediction metric alone is insufficient
for acceptance of a large replacement.

### Generated image agreement

PSNR is measured against the source RGB generation, not against a teacher
image or an external ground truth. It measures preservation, not image quality
or artifact removal. Columns are portrait / full-body / landscape.

| Cell | Initial PSNR dB | Calibrated PSNR dB |
|---|---|---|
| Mean/detail only | 45.69 /39.48 /39.87 | Not fitted |
| Packing4 | 45.48 /42.25 /44.90 | 21.32 /15.03 /21.06 |
| Packing8 | 44.12 /40.63 /41.64 | 18.98 /12.64 /15.96 |
| Packing16 | 46.09 /25.76 /43.03 | 20.63 /14.82 /21.16 |
| CNN4 | 13.15 /12.28 /16.36 | 15.38 /13.87 /16.54 |
| CNN8 | 11.56 /12.74 /13.45 | 12.31 /12.57 /15.42 |
| CNN16 | 12.32 /12.27 /11.42 | 11.27 /9.85 /10.01 |

All eight full/detail matrices were inspected. Expansion alone retains the
source face, clothing, composition and landscape closely. Packing4/8 initial
images likewise retain appearance; packing16 changes full-body hair color,
although portrait and landscape remain close. Calibrated packing changes face,
hair, full-body scale/pose/costume and parts of the landscape. CNN4 retains some
semantic structure but changes composition and identity. CNN8 is severely
distorted; CNN16 loses the intended subjects. The calibrated CNN16 images become
blue/pink landscape-like textures. Source full-body artifacts are still visible
in the faithful expansion/packing initial images; preservation is not a cure.

Full matrices are `matrix_packed_init.png`, `matrix_packed_fitted.png`,
`matrix_cnn_init.png` and `matrix_cnn_fitted.png`, with corresponding
`_detail.png` crops. Every matrix includes source architecture, VAE/native latent
format, N/D, selected block indices, seeds, solver, precision and fit conditions.

## Speed, memory and parameters

### Batch-four training microbenchmark

All eight cells completed without OOM. Fresh processes use1024 square, batch4,
128 synthetic conditioning tokens, FP32 masters/BF16 compute and FlashAttention.
The same token-grid policy selects24 checkpoints according to actual topology.
Activations are resident: production activation dispatch/offload is excluded.
Fresh AdamW8bit uses source trainable names plus new operators/gains. Three
warmups precede ten timed forward/backward/global-clip1/optimizer updates.
No benchmark updates are saved or promoted. TE, VAE, dataset loading and the
production per-parameter clipping mechanism are excluded. Thus these times
must not be presented as full production iteration measurements.

| Cell | Update median s | Forward median s | Allocated GiB | Reserved GiB | Forward TMAC, batch4 | Parameters, million |
|---|---:|---:|---:|---:|---:|---:|
| Original U-Net | 2.486 | 0.566 | 23.360 | 25.188 | 19.274 | 2096.936 |
| Mean/detail only | 4.475 | 1.119 | 35.679 | 36.025 | 35.045 | 2096.969 |
| Packing4 | 4.473 | 1.123 | 35.695 | 36.041 | 34.256 | 2099.140 |
| Packing8 | 4.465 | 1.127 | 35.704 | 36.059 | 33.467 | 2101.310 |
| Packing16 | 4.416 | 1.122 | 35.739 | 36.092 | 31.889 | 2105.652 |
| CNN4 | 4.300 | 1.083 | 35.443 | 35.791 | 33.431 | 2065.584 |
| CNN8 | 4.079 | 1.030 | 35.203 | 35.545 | 31.818 | 2034.200 |
| CNN16 | 3.669 | 0.934 | 34.737 | 35.088 | 28.590 | 1971.430 |

MAC accounting includes module linear/convolution and main Attention products;
one MAC is two FLOPs. It excludes norm, softmax, RoPE, pooling/interpolation,
layout copies, mean/detail transforms, input gating, functional codec operations
and backward/checkpoint replay. The measured time includes those executed
operations. Kernel-level time attribution was not performed. Layout copies,
the local correction and per-block mean/detail arithmetic are plausible
reasons why packing's arithmetic reduction does not become a comparable speed
gain; their individual contributions remain unmeasured.

### Batch-one generation

Times are the mean of the three held-out Euler40 denoising runs, excluding VAE
decode and text encoding. Memory is maximum denoising allocation. Decode-inclusive
allocation is approximately21.1 GiB across all cells, dominated by the common VAE.

| Cell | Initial s | Calibrated s | Denoising allocation GiB |
|---|---:|---:|---:|
| Original U-Net | 10.997 | Not fitted | 8.175 |
| Mean/detail only | 20.080 | Not fitted | 8.261 |
| Packing4 | 20.660 | 20.656 | 8.323 |
| Packing8 | 20.892 | 20.927 | 8.332 |
| Packing16 | 20.913 | 20.530 | 8.347 |
| CNN4 | 20.304 | 20.323 | 8.153 |
| CNN8 | 19.858 | 19.420 | 8.036 |
| CNN16 | 18.200 | 17.926 | 7.802 |

## Verification and production recovery boundary

CPU verification passed114 regression tests plus29 final scoped cases, syntax
checks and actual imports with CUDA initialization triggers stubbed. Frontend
types report zero diagnostics and the isolated production build exits0; browser
interaction was not tested. The real CUDA process used an explicit smoke gate
and no stubs: twelve cases passed. All generation, conversion, benchmark and
matrix subprocesses exited0. Numerical preservation failures above remain
failures despite successful process execution.

The suite refreshed the idle backend once through the restart API to load the
new conversion schema. It then verified source hashes and exact parameter and
sample-config equality, and requested pristine run184/latest restart at
2026-10-20 20:13:37 JST from146102. No candidate/calibration/benchmark update is
included. At20:14:52 JST the API reported normal caption initialization, with
48000/116606 captions processed and parameter/sample equality still true.
At20:44:07 JST, the read-only API confirms `running`, step146279 and new finite
loss0.4720581472, above the protected146102 source. The production log records
757 named optimizer tensors restored from that source and zero fresh entries.
The token-grid24 checkpoint mask remains0-17/22-27. Full parameters and sample
configuration exactly equal their pre-stop snapshots. These observations
complete pristine production recovery; the bounded startup follow-up is stopped.

Production retains the original N-preserved6F16C6F+SDXL-like configuration,
`adaptive_parent_v1`, velocity80 with bridge/R, no latent refiner, token-grid24,
LR7.5e-7, data, clipping, activation dispatch and async2GiB settings. The live
topology has no phase regions or operator replacements. CPU-only source-header
inspection confirms the inherited paired-spatial alignment, full passthrough,
estimated noise residual and80-channel internal output head. No additional
start/stop, backend restart, GPU experiment or configuration mutation was used
for this confirmation. Recovery does not establish a new long-term speed or
quality result.

## Artifact retention

The ignored shared inventory registers and refreshes the probe root, protected
source family and candidate artifacts. Preserve source through confirmed
production recovery and rollback review; preserve candidates, images and
reports for comparison review. The two completed isolated frontend `.next`
outputs measure0.286136 and0.286321 GiB, totaling0.572457 GiB, and are marked
`cleanup_proposed`; their logs and reports remain retained. No file is deleted by
this audit, and no image, latent, weight, optimizer, gradient or inventory is
added to Git. The preexisting `frontend/.package_hash` is untouched.

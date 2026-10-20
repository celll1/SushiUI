# DiT training execution memory

`dit_gradient_checkpointing_policy` controls where the configured native block
count is recomputed. Its default comes from `TRAINING_DEFAULTS` and preserves
the historical prefix. `token_grid` selects larger declared hidden grids first,
with native index order breaking ties. Flat grids therefore keep prefix order.
Anima, Qwen2.1, Ming and MOSS use the same selector, including nested U-Net regions.
Counts refer to recomputation, not removed layers. Inference still executes all
blocks without training checkpoints. Anima Block Swap additionally checkpoints
the mandatory swapped tail; partition overrides restore the original mask on exit.

The full-frame and partition checkpoint counts remain separate. Placement is
shared. A finer-grid block costs more to recompute as well as more to retain:
`token_grid` is a candidate for measurement, not a universal speed guarantee.
The API, saved training params and UI expose the same policy. Unsupported
architectures reject a non-prefix request before loading weights.

Architecture handlers can supply `ActivationWorkload` scalar geometry through
`activation_dispatch_workload`. This describes memory demand; it never crops
or substitutes the training tensor. Anima supplies the largest halo-expanded,
aligned region for serial backward. Its execution scope separates full-frame
from regions and fingerprints topology, checkpoint placement and precision.
Region scopes also include the full canvas because global inputs and retained
gradients can outlive a region. Unadapted architectures retain their existing
memory contracts.

Sequential scopes disable cross-bucket fitting and do not reconstruct a base
peak by adding cumulative D2H traffic. Offloaded peaks can calibrate savings
only against a known, exact-bucket non-offloaded base at the default transfer
threshold. An OOM sentinel is not such a measurement. Unknown buckets retain
the configured seed and reactive OOM protection; no extra training forward is
introduced for calibration. This does not guarantee a cold seed will fit.
An exact-bucket default-threshold offloaded measurement can establish its
residual footprint directly even while the non-offloaded base is unknown.
The dispatcher can reuse that measured offload without permanently escalating
to a lower transfer threshold; it does not invent an unmeasured base peak.

Automatic activation dispatch differs from block-checkpoint CPU offload.
Setting `cpu_offload_checkpointing=false` does not disable automatic dispatch.
Automatic dispatch first chooses a no-transfer step if predicted memory fits,
then considers activation offload and the existing OOM ladder. Its WDDM
allocator cap and margin remain in effect. Changing checkpoint placement does
not change parameter names, optimizer moments, head, loss or VAE coordinates.

Step metrics distinguish peak/predicted GiB, D2H/H2D traffic, CPU pack/restore
wait and whether offload ran. Traffic is cumulative; it is not live VRAM.
The added metrics introduce no new CUDA synchronization. Detailed synchronized
profiling belongs in a bounded, explicit benchmark with production paused.

Partition count is still controlled by the existing fixed/token-threshold
policy. Anima counts lifted fine hidden tokens. Required halos can make a
region exceed that trigger and can increase total work. Changing a partition
plan changes attention context and partition-only global-adapter application;
it must not be described as an exactly equivalent checkpoint optimization.

MOSS uses the same scalar workload interface with its packed latent grid units.
Its tile checkpoints retain full-canvas inputs and stitch outputs before the
loss; largest-region dimensions are calibration coordinates rather than a
memory upper bound. MOSS scopes include full-canvas dimensions for partitions,
resolved checkpoint counts, topology, codec and update owners (including external
VE). See [MOSS acceptance](../audits/MOSS_IMAGE_EXECUTION_MEMORY_2026_10.md).

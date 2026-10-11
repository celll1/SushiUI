# Iris folded BlockSkip in sequential regions (2026-10-12)

## Implementation

Native RGB region Full/LoRA and Standard/LLLite Control now pass the resolved
folded-trunk configuration to each primary region forward and full-canvas
auxiliary preparation/replay. Region admission no longer refuses BlockSkip.
Existing span, method, stochastic-depth/TREAD, Block Swap and residual/hybrid
restrictions remain. There is no new default or parameter.

The folded trunk preserves full-forward values, replays the middle with gradients
and uses detached front/tail deltas with input straight-through gradients.
Region cores still contribute their area-weighted objective over one full-canvas
noise/timestep draw. Condition and text bridges, Standard's copied branch and
saved global summaries retain their existing gradient routes. Full-image crop,
SNR/Energy and Control seam derivatives use the common canvas replay; folding
is also used when that canvas is prepared under no_grad. Sampling and the fixed
null teacher retain their existing unmodified execution.

## CPU evidence

The new cases compare core-weighted model/input/text gradients against independent
region objective aggregation, Control condition/branch gradients and stitched
seam objectives. Existing full-frame folded tests independently check the folded
identity-Jacobian gradient construction; the region comparisons check its
composition with sequential core reduction, not dense full-frame equivalence.

Coverage includes front-only, back-only, no-fold and both-edge folding; two/four
regions; reconstruction weights0/.35/1; Standard/LLLite checkpointing on/off;
seam on/off, replay RNG/scaler/failure restoration; MNT/GAS, actual Full/LoRA and
Control update/sample/save/latest continuation; canonical/legacy API→YAML→edit
restoration; actual trainable summaries plus full-image regularization/crop.
Crop/regularization/seam gradient comparisons cover the common auxiliary replay.

The first new run passed30 cases; two composed lifecycle cases supplied an invalid
list-valued crop SNR band in their fixture. Correcting it to the public string
contract admitted those cases. An old Control region refusal was removed because
actual region folding now has positive gradient and lifecycle coverage. Final
scoped run passed **192 cases in 117.29s** (50 new and142 existing), with only
the obsolete refusal failing. The final corrected run passed **89 cases in40.36s**:
four additional both-edge cases, seven retained Control pre-load refusals and
78 full-frame folded cases. Across the runs, **54 new and220 distinct existing
cases** passed.

API/OpenAPI and training-panel help agree. Backend compilation, real API-first
imports, exact field description equality and untouched CUDA are checked. The
changed TSX passes syntax parsing; defaults/types and option interaction were
reviewed statically. Owner build/type-check/browser and official-weight GPU
performance/quality remain pending. CPU fixtures do not accept every packing,
reference, compiled, topology or worker composition. Region REPA/TREAD/Block Swap
and folded residual/hybrid combinations remain refused. Main is untouched and
no server was started or restarted.


The subsequent [native folded-region swap audit](IRIS_3B_PARTITION_FOLDED_BLOCK_SWAP_CPU_AUDIT_2026_10.md)
supersedes the earlier folded BlockSkip + Block Swap refusal for Iris native
region training with conventional host-gradient accumulation. Existing GPU,
foreign/non-region, residual/hybrid and extended-composition boundaries remain.

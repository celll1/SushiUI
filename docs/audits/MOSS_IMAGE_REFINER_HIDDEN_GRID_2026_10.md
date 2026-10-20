# MOSS retained refiner across external hidden-grid transitions

Explicit Full structure conversion can now retain a refiner while adding or
removing an external-codec hidden grid. The physical target codec stays fixed:
channels, scale, normalization, source/target identity, clock, prediction kind,
feature width and refiner tensor shapes must agree. The source codec token
stride remains fixed. Only hidden-grid metadata and its explicit original
stride declaration may differ in the alignment record.

The target refiner declaration is recomputed through the normal MOSS prediction
port. Apart from restored-feature tap and alignment digest, every RefinerSpec
field must equal the source spec. This validates the actual external grid and
prediction convention before any module replacement. Rebinding appends the
existing same-width preserve event, keeping the source manifest and prior resize
lineage. Compatible refiner Parameters, tensors, optimizer moments, parked state
and EMA remain owned by the same names.

The source runtime view retains the old bridge declaration and refiner spec;
its recipe is checked against the saved checkpoint. The target manifest/spec,
codec and topology remain bound by the existing restore and export checks.
Later ordinary continuation requires no conversion flag. Source files are not
rewritten by production conversion. This is an explicit functional change of
the backbone and feature distribution, not an image-quality preservation claim.

CPU tests use actual tiny VAE calibration and Full training. Independent
forward/gradient checks capture restored image features with the refiner removed,
then evaluate the retained nonzero branch directly. They compare all owned
parameter gradients with the integrated forward under FP32/BF16 and checkpointing.
Bridge coefficients and refiner tensor/Parameter identity must remain exact.
Negative cases change codec channels/scale/norm, source/target identity,
prediction kind and original source stride, and prove refusal before mutation.

Only the MOSS exception to the common hidden-grid/refiner refusal changes.
Other architectures retain their current policy. No new API field/default or
frontend code is introduced. Physical codec replacement and simultaneous refiner
width migration remain separate work. Official-weight GPU quality/performance,
physical offload and browser acceptance remain unverified; CUDA is not used.

The direct numerical matrix covers actual calibrated 1-channel/2x and
3-channel/16x codecs. The original hidden-grid canvas alignment stays strict;
a low-compression parent case with width 6 was outside that contract. Numerical
checks now choose aligned rectangular grids through the public spatial alignment
contract, including each nested region. Explicit 4x6 parent-grid and 4x8 region
rejection/context-rollback cases remain. The first base-only fixture also omitted its component locator when moved;
it now preserves all original bundle tensors and writes absolute text/tokenizer
locators. These diagnostic failures remain in the machine receipt.

The 4x8 low-compression trial also exposed the nested region alignment
requirement: the original parent grid was aligned, but its resulting height
was not divisible by the region factor. This is kept as a separate refusal
case rather than relaxing the existing region constraint.

## Precision contract

Outputs and FP32 refiner-master gradients must match exactly. Both readout and
feature-projection gradients must be nonzero, and the retained branch must
change the base output. FP32 backbone gradients retain rtol 2e-4 /atol 2e-6.
BF16 backbone adjoints may sum base/feature contributions in a different order;
per-element relative error is misleading near cancellation. Their relative L2
error and peak-normalized maximum error must each remain within four BF16 eps
(0.03125), with finite gradients and identical ownership/None patterns. FP32
global adapters reached through BF16 adjoints use that same mixed-compute bound;
refiner masters retain exact comparison. Per-parameter measurements are kept.

An initial absolute 0.004 BF16 bound failed despite exact outputs/refiner
gradients; the diagnostic matrix measured the full error norms rather than
changing model execution. The numerical fixture uses fixed seeds 607/610.
This precision contract does not establish bit-exact BF16 optimizer updates or
CUDA numerical behavior. All three Full update modes/replay use the 3ch/16x
codec; 1ch/2x additionally has calibrated-source, forward/gradient, header/API
and strict invalid-canvas coverage. Other cross-products remain unaccepted.

## Final results and artifacts

The final exact-source run passed **114 CPU cases** in 159.98 seconds,
including **53 new cases**. Outputs and refiner-master gradients are exact,
with nonzero feature/readout gradients. Across 2,296 parameter comparisons,
maximum relative L2 error is 0.015699 and peak-normalized maximum error is
0.019481, below the mixed-BF16 bound above. The complete run/diagnostic hashes
and scope are in the machine receipt（非公開証跡）.

All changed/new Python compiles and actual API/trainer/Control imports complete
with CUDA initialization triggers stubbed. CUDA stays uninitialized. The training
census is regenerated at 410 defaults /450 rows. Frontend source was reviewed
for stale capability/transport restrictions; no new type-check/build/browser run
is claimed. Main was read at d195795f5 and was not modified.

After every probe job exited, the shared ignored ledger was refreshed. A dry run
proposes 3,456 synthetic payload files /2,106,321,167 logical bytes, protecting
5,020 configuration/source/input/log files. No deletion occurred; the measured
proposal remains under local/moss-refiner-grid-20261021.

## Combined width follow-up

Explicit simultaneous Full topology/refiner-width migration is now implemented;
see [the follow-up audit](MOSS_IMAGE_REFINER_COMBINED_RESIZE_2026_10.md). The
physical codec contract and optimizer-boundary continuation checks remain strict.

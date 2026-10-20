# MOSS packed Schedule-Free transport

CPU acceptance now exercises actual uint8 optimizer state across named Full
structural migration. This complements the nonquantized update oracles in
[MOSS Full transitions](MOSS_IMAGE_COMPACT_SF_TRANSITIONS_2026_10.md).

## State and memory contract

The ring-buffer CUDA entry point reads codes/scales through raw data pointers.
MOSS validates their contiguity before continuation, including source structural
slots that a requested transition will later remove. The existing dtype,
block-count, finite/nonnegative scale and source-geometry checks still apply.
A malformed strided view now refuses instead of reaching a contiguous kernel
with misleading storage. Floating state behavior is unchanged.

## CPU matrix

Twelve positive cases cover FP32/BF16/FP16, compact slot removal/resizing and
reordered averaging groups. Source z uses the production signed-map blockwise
quantizer on CPU; variance codes and scales are deterministic fixtures. Tensor
lengths cross 256-element block boundaries and include partial tails. The test
uses production named migration, validation, serialization and the uint8 loader.
Compatible codes/scales and group clocks remain exact; resized/new structural
owners stay empty. Group correspondence follows names rather than positions.

Actual Schedule-Free evaluation is compared with an independently indexed
signed-map/block-scale projection. The stash must restore every training-y
parameter, optimizer state, clock and RNG exactly after evaluation. Sixteen
negative cases corrupt kept or removed state: strided z/variance/scales,
negative/nonfinite scales, invalid code/scale dtypes and wrong scale counts.

CUDA extension constant upload is stubbed. The loader's CUDA-only absmax
placement is redirected to CPU; uint8 preservation and evaluation run through
the actual production implementation. No CUDA update kernel, physical transfer,
allocator pinning or stochastic packed update is established by these tests.
The fixture uses named structural owners rather than an official transformer;
existing actual tiny-model continuation cases run separately in the regression.

The first diagnostic omitted the extension's constant-upload stub; the second
omitted architecture from the synthetic transition receipt. These fixture errors
are retained in logs/XML and corrected, without changing production behavior to
accommodate them. The machine receipt records hashes and final outcomes.

No public API/default or frontend code changes. Frontend type-check/build/browser
were not repeated for this backend state validation change. Main's current
`b716cf702` adds Anima experiment documentation after the previously inspected
snapshot, without a new shared runtime implementation to port. Main was read only.

## Results and artifacts

The combined regression passed **152 cases** in 107.93 seconds, including all
28 new packed-state cases and existing actual-model Full/depth continuation,
Schedule-Free update/preview and export tests. Backend py_compile and actual
API/trainer/Control imports pass with CUDA initialization triggers stubbed; CUDA
remains uninitialized. See the machine receipt（非公開証跡）.

The shared ignored ledger was refreshed after all jobs exited. A fresh dry run
proposes 880 synthetic payload files / 736,058,609 logical bytes; 1,188
configuration/source/log/input files are protected. No deletion was performed.
The measured proposal remains under local/moss-sf-packed-20261021.

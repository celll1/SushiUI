# MOSS host-state CPU placement acceptance

## What changed

The ten CPU failures recorded in the Cautious audit were test-fixture mismatches:
normal resume cases allocated ordinary unpinned CPU buffers but expected the
strict pinned-host census to accept them. The production guard was correct.
The placement fixture now uses a tensor subclass that reports symbolic pinning
on CPU, while retaining its real storage and allocator counters. Under a real
CUDA run the same placement helper selects the real pinned allocator.

This change is confined to tests. No optimizer update, allocator, census,
trainer, API, default or CUDA kernel is relaxed. Existing assertions continue
to compare live buffer objects/pointers, restored values, state ages, caller
payload preservation, no extra host allocation and fatal load/OOM behavior.
The unittest entrypoint remains after every test class.

Four new negative controls cover the boundary:

- The symbolic CPU buffer's base Tensor is physically unpinned, the allocator
  keeps `pin=False`, and its actual pinned-byte counter stays zero.
- Ordinary unpinned buffers fail the real census for AdamW, Schedule-Free and
  unknown bulk-state names (five subcases).
- One unpinned owner cannot hide among otherwise accepted pinned owners.
- Loading into unpinned state is fatal rather than a successful fresh-state run.

The first affected run reports **89 passed / 8 skipped / 13 subtests passed**.
It includes actual MOSS Cautious four-method pending continuation, the shared
state loader, VE nested residency and allocator wiring. CPU symbolic placement
is not evidence of physical pinning, asynchronous DMA, quantized CUDA updates
or GPU memory/throughput. The skipped tests retain those physical boundaries.

## Combined regression and table correction

A final combined run includes the earlier optimizer/Schedule-Free/external-VE
suites, current required-values and initializer/API/YAML suites, actual clean
CPU workers and Control disk-cache acceptance. The receipt checks that every
previously failing host-state test is selected and passes, rather than merely
being absent or skipped. Production source hashes are compared with unchanged
HEAD sources. Counts, selected suites and artifact hashes are recorded in the
CPU receipt（非公開証跡）.

The main Control implementation-table row still said all disk latents were
refused, despite the later detailed section and implementation accepting static
resize/center-crop fitting. It now states the actual boundary. The existing
Control disk-cache suite verifies paired/generated/outpaint data with/without
priority, exact cache hits, missing-cache regeneration, pending continuation,
public workers and pre-load refusal of random/epoch/online dynamic geometry.
This table edit does not add a new cache implementation or broaden acceptance
past those tested static fits.

Changed tests compile and real API/trainer imports run under CUDA guards.
No GPU, server lifecycle or dependency installation is used. Frontend source is
unchanged; type-check/build/browser checks were not rerun for this test/doc
patch. The prior initializer-scope frontend checks remain separate evidence.
The overall model-integration goal remains open for official-weight GPU quality,
physical transfer and unaccepted option combinations.

The final combined command reports **511 passed / 9 skipped / 13 subtests
passed**, exit code 0. All ten earlier failing cases are present and pass, and
all selected production optimizer/allocator/trainer sources match HEAD after
newline normalization. The shared census remains 410 defaults / 450 rows and
its current CLI reproduction test passes. All physical CUDA skips remain
unaccepted. The selected Control disk-cache suite also passes; its static-fit
acceptance is now reflected consistently in the table.
After all selected parent/CPU worker processes ended, the two explicit fixture roots were inventoried as workspace tmp children, checked for reparse points and removed (about 3.1 GB). Logs, XML and the hashed receipt remain; deployed models and user data were untouched.

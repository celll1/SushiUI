# MOSS outpaint B3 known-image attention

MOSS now executes the existing `outpaint_reference_strength` control (default 0).
The schema-backed outpaint UI, architecture capability warnings, Form transport,
OpenAPI and actual gallery/PNG/database receipts expose the same control.

## Native joint-stream contract

At full logical-grid progress 0.20 through 0.85, positive evaluations capture
reference image K/V in the latter half of native joint blocks. Partial edits use
the full prepared grid; fixed-step edits use their prepared suffix. The reference
sample is `(1-mask)*((1-sigma)*source + sigma*initial_noise) + mask*current`.
It uses immutable initial noise and draws no extra random numbers. Captures
exclude Style, regional and reuse-cache scopes. Control remains on target paths.

Only exact-zero mask cells become reference keys. Caption, generated and
fractional-mask tokens are excluded. Selected post-normalization/post-RoPE K/V
and positions are copied to host memory, then transferred for the target
attention. Strength scales reference keys; raw values remain unchanged.
Only positive generated image queries receive extras, weighted by their mask.
Caption queries and NAG-negative rows receive no B3 extras. Later block mixing
or guidance can still propagate changes across the image.

Packed and phase operators restrict references to the same globally anchored
phase. CNN operators add references to image-caption attention, leaving their
local convolution intact. Regional keys and B3 keys compose through bounded
query-chunk masks. Existing Style plus spatial-operator refusals remain.
Capture dictionaries are request-local and cleared on failure or cancellation.

B3 active target/capture evaluations bypass reuse caches. Window transitions
invalidate reuse identity; B2 jumps retain existing cache/solver restarts.
Forward counters include reference captures. Positive/SLG and independent Style
base branches receive B3; CFG-negative branches do not. Skipping every selected
block skips captures. No eligible known tokens or matching packed-phase queries
means no injection. Strength zero constructs no reference helper and preserves
pixels, evaluation counts and global RNG state across all twelve solvers.

## Verification

The CPU receipt（非公開証跡） records individual runs,
latest distinct outcomes (1,006 passed, including 126 B3 cases), hashes and frontend results. Independent NumPy tests
cover multi-group attention, masks, chunking, phase assignment and noise-matched
reference construction. Actual small-model CPU checks cover all twelve solvers,
three schedules, native/Parent-hybrid/INT8 ConvRot, packed/CNN/phase operators,
regional/Style/NAG, LoRA/Control, streaming, B2 and commitment, synthetic SSC/BDR,
cache modes, swapped normalized codecs, trained Qwen adapter windows, cancellation
and recovery. CPU AOT executes real compiled graphs and matches eager pixels
within one output level, with identical reference counters.

HTTP single-image and native mixed-batch persistence checks verify actual status
in PNG/database records. Mixed-batch tests also check that an image with no B3
boundary preserves its baseline output. The image-edit HTTP API intentionally
forces batch one. Captured-host-byte receipts count retained selected K/V and
positions, excluding temporary attention/cast workspaces.

Changed backend files pass py_compile and actual API/trainer imports with CUDA
initialization triggers stubbed. CUDA remains uninitialized. Frontend source
review covers defaults, explicit-zero transport, reset, capability switching,
cancellation and actual status; contracts, type-check and isolated build pass.
Browser operation, official-model GPU quality, memory and speed remain pending.
No full-model quality improvement is claimed from these CPU checks.

## Main and artifact follow-up

Main advanced to `1d98abfa4`; implementation `952861fda` adds compact fine states
beside coarse stages, with Anima fidelity/performance follow-up. Its current
conditioning contract refuses joint/prefix streams. The MOSS joint-caption,
condition adapter, artifact and training/continuation port remains pending.

Previously authorized cleanup removed 26,632,768,574 bytes while preserving
configuration, source and logs, with no skipped removals. Its manifest and result
remain under the main checkout's ignored `local/moss-approved-cleanup-20261020*`.
New B3 probe payloads are measured separately and proposed for later cleanup;
the earlier authorization was not reused for newly created probes.

New B3 cleanup proposal: 1,697 payload files / 2,881,327,173 logical bytes;
3,053 configuration/source/log files protected. No new probe deletion occurred.

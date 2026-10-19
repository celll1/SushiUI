# MOSS plain native codec training follow-up

Date: 2026-10-19. Branch: `codex/moss-image`. Base: `a36049bd`.

## Implemented contract

Plain native IO Full artifacts now support the common latent-space training
routes on CPU: LoRA/LoHa/LoKr, floating DoRA, FP32 ReLoRA and paired Control.
Fresh hybrid U-Net execution and global summaries compose with the migrated
codec. Packed ConvRot fixtures exercise frozen additive adapters/Control and
explicit ReLoRA/Full materialization. No default migration, new training method,
API parameter or capability-table exception is introduced.

The first real partition run exposed a preflight gap: nonstandard codecs were
required to carry a spatial-bridge declaration even after explicit bridge-free
migration. Preflight now accepts the mutually exclusive plain native IO
contract. The ordinary loader still validates the declared codec identity and
geometry. Partition continuation recipes include the native IO declaration,
so a changed codec is not silently substituted during continuation.

DiT/caption adapter artifacts retain `moss_lora_native_io`, the versioned plain
codec declaration. Generation and continuation compare it before installing
adapters/topology. Missing, malformed and different identities refuse without
changing model weights or Parameter ownership. This covers both ordinary and
cumulative ReLoRA exports, independently of optional global-summary payloads.
TE-only artifacts retain their separate text ownership contract. Old experimental
plain-codec DiT/caption adapters without this declaration refuse; retrain/export
with the new binding. Existing standard/bridge adapter formats retain their
behavior. Control retains its existing codec/topology header contract.

## Full local refiner

The refiner port now accepts a bundled plain target codec. Its prediction
contract binds the actual target codec hash/config/normalization, native IO
identity, physical spatial stride, packed width and topology feature tap. Source
and target latent identities are equal because no computational bridge remains.
Attach, runtime validation, Full export, reload and saved-artifact preflight all
reconstruct the same contract. Damaged codec/native identity declarations refuse.

Joint, refiner-only and base-only ownership retain their existing independent LR
and frozen-VAE/text rules. Base-only starts from an already trained refiner.
Partition training stitches the base prediction and features before one full
canvas refinement; global summaries compose with this path. Full training of a
packed source uses the explicit materialization option. Saved bridge/refiner
conversion itself remains refused; attach a fresh branch after plain conversion.

## CPU storage alignment regression

A later strict continuation run found a base-only hybrid refiner difference of
1.0784715414e-6 in one caption projection weight. Its resumed noisy states,
timesteps and text embeddings were bitwise equal, but the first forward differed
by about one ULP. Disabling oneDNN did not fix the same-source reproduction.
The source and checkpoint had equal parameter values but different safetensors
storage offsets, selecting different CPU reduction orders.

The existing Full text loader already aligns CPU parameter storage. Plain native
IO now uses that same alignment after loading. No tolerance was increased and no
kernel was disabled in acceptance tests. In preserved source/checkpoint artifacts,
133/131 unaligned Parameters became 0/0; the isolated prediction difference
1.7881393433e-7 and maximum gradient difference 1.4901161194e-8 both became exactly
zero. The repaired loader reproduces bitwise equal outputs and all gradients on
those original saved artifacts. A new regression varies only the safetensors
header and requires bitwise forward/gradient equality and aligned CPU storage.

This copies only unaligned/noncontiguous CPU Parameters, preserving their object
identity and numeric values. GPU tensors are not copied by this utility. CPU-load
memory/time on official floating weights is not measured. The preserved model
pair is in ignored `outputs/native-io-storage-repro`; aggregate measurements are
included in the machine evidence. A first diagnostic replay changed the raw path
string (and therefore the existing refiner seed); it is not treated as an exact
reproduction. The corrected path replay reproduced the original strict failure.

## Verification

Final case IDs, counts, imports and source hashes are recorded in
data/moss_native_io_training_cpu_2026-10.json（非公開証跡）.
Latest-per-case evidence covers 436 unique CPU cases, all passing after
focused reruns. The final post-alignment run passed 187 cases, including all 39
new native training cases. Earlier unchanged non-plain-codec branches retain the
wider regression evidence; this is not a claim of one 436-case post-fix invocation.
Explicit compilation covered 9 changed Python files and 13 real imports; CUDA
remained uninitialized.

Actual trainers perform optimizer updates with tiny local VAE/Qwen/DiT weights,
then restore checkpoint/optimizer and pending gradients and compare against
uninterrupted training. Exported adapters/Control/refiners reload for direct
prediction checks and complete image generation. ReLoRA additionally exercises
merges, cumulative artifacts and pending checkpoint continuation after a merge. Refiner previews save PNGs. The tests cover
scale-2/one-channel and scale-16/three-channel codecs, flat and fresh hybrid
execution, plus packed-source and global-summary combinations.

Source review covers existing API fields/defaults, preflight, save/reload,
continuation, generation installation/unload, ownership and codec rejection.
No frontend source changed. Isolated type-check `native-io-methods/check-nmc8jR`
exited 0 with zero diagnostics, and MOSS frontend contracts passed 131 cases.
The production build was not repeated: the identical frontend passed the prior
API milestone's `check-8aPZ9B` build. No browser/server operation was performed.
All current Python execution installs CPU import guards and asserts CUDA remains
uninitialized; no GPU performance or official-weight quality is accepted here.
The prior API bootstrap incident remains documented in its separate audit.

The first test attempt failed three constructors at the partition preflight gap.
After that fix, seven cases passed and three failed due to fixture assumptions:
flat models have no mandatory topology attribute, and scale-16 hybrid partition
splits need a larger physical image. Corrected fixtures passed 21 then 34 cases
before the broader final regression. These are recorded as failed development
runs, not initially green checks. The 415-case wider run additionally found one
stale negative fixture for the already-supported compile/host-gradient swap
combination; baseline HEAD accepted it too. That fixture now rejects an invalid
compile mode and positively checks the supported combination. A subsequent run
exposed the storage-alignment issue above, which was fixed before final acceptance.

## Remaining acceptance

These CPU fixtures do not prove official-weight convergence, GPU transfers,
optimized kernels or quality. Mixed Qwen ownership, REPA/depth/swap cross-products
on plain codecs and broader adapter combinations still need acceptance. Named
optimizer migration across bridge removal, saved-topology conversion and learned
vision/reference training remain open. The overall MOSS integration goal remains
active.


Selected Qwen/REPA/depth/residency combinations have a follow-up CPU matrix in
[MOSS_IMAGE_NATIVE_IO_COMPOSITION_2026_10.md](MOSS_IMAGE_NATIVE_IO_COMPOSITION_2026_10.md).
It records its own tested scope and constructor/config Block Swap count repair;
remaining-acceptance statements above describe the original milestone.

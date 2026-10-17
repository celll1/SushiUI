# MOSS local refiner on restored U-Net and swapped-codec grids

Date: 2026-10-17. Experimental CPU acceptance extends
[Full lifecycle support](MOSS_IMAGE_LOCAL_REFINER_TRAINING_2026_10.md).
GPU and official-weight quality/performance acceptance remain pending.

## Geometry and prediction ownership

MOSS codec bridges preserve the external target codec's spatial grid while
mapping channels. The joint U-Net runtime restores its incoming image grid
before returning to final normalization/head processing. Parent/hybrid geometry
uses the registered parent IO restoration/readout; no refiner-specific
interpolation or guessed phase mapping is added.

The refiner receives unpacked normalized external target state and the external
`epsilon - x0` prediction after `output_boundary`. The current call's restored
joint image prefix is its feature grid, at exactly 2x2 phase spacing relative
to the raw target codec grid. All true-length text participates in the backbone
but stays outside the spatial feature tensor. The same sigma/packing and
FP32-master component apply to training, reconstruction, preview and generation.

The existing native/no-topology manifest fields remain unchanged. Equipped
U-Net profiles declare a restored-grid tap with a canonical topology digest.
Swapped-codec profiles declare actual target channels/scale, explicit source
and target identities and a digest binding both codec and alignment. The
codec's weight/normalization identity must match the alignment's target identity.
The branch does not read exposure noise. Existing MOSS legacy source-grid views
and exposure-noise alignment remain rejected.

Residual, output-preserving gated, native parent, learned hybrid, recomputed
hybrid skip and parent-hybrid paths are accepted. The refiner never taps a
coarse internal block accidentally: it runs after the declared restoration.
Checkpoint validation installs topology/alignment before checking the refiner,
then strictly loads every tensor. Runtime checks the bound contract before base
execution, preventing later codec/topology replacement under an equipped branch.
Codec/topology migration while retaining an existing branch is not published;
explicit removal/re-attachment remains the supported transition.

## Training and API

The six existing controls retain their lifecycle/LR/mode/EMA/optimizer behavior.
Native and swapped Full exports require `bundle_vae=true`; codec and topology
contracts survive original/component restoration. New swap calibration occurs
in the existing calibration owner, before normal training, and is not a refiner
input. The same swapped checkpoint resumes in refiner-only mode with every base,
bridge and topology parameter exactly frozen.

The spec and MOSS capability advisory now describe restored-grid and leak-free
native-target codec support. Public create/get/edit/YAML paths accept inherited
U-Net/parent and newly configured 2x/16x target codecs. No parameter/default or
frontend type is added. Static review confirms independent codec/topology
selectors and capability-driven refiner controls; owner build/type-check remains
pending. Other methods, quantized execution, Block Swap, REPA, training depth
transforms, compile, NAG and reuse caches retain their previous refusals.

## Numerical evidence

`backend/tests/moss_image_local_refiner_grid_test.py` uses actual native MOSS,
real FLUX.2/native and AutoencoderKL replacement codecs, the shared calibration
and U-Net runtimes, production Full checkpoint loader/writer and manager dispatch.

- Twenty-four forward/gradient cases cover all six topology types, FP32/BF16
  and checkpointing off/on, rectangular image grids and ragged B=2 captions.
  Zero attachment exactly preserves prediction; nonzero predictions match an
  independent explicit restored-feature/pack/unpack oracle exactly.
- Actual native-codec Full updates, PNG previews and exact exported tensor/spec
  restoration run on all six topology types.
- Actual swapped residual and parent-hybrid Full updates use target codecs
  `(scale=2, channels=1)` and `(scale=16, channels=3)`, including v1 narrow and
  v2 full-passthrough/estimated-noise contracts. Restored tensors/specs match
  exactly; manager txt2img produces 64x32 RGB output with CFG and skip guidance.
- Those swapped checkpoints continue in refiner-only mode with exact equality
  of every base/bridge/topology parameter, then publish a further checkpoint.
- Ordinary and MNT2/GAS4 uninterrupted/resume comparisons cover parent and
  swapped ports, named moments, LR/update counters and exact noise/time draws.
- Changed topology/codec contracts fail before base execution; parent call state
  is empty after the failure and a restored contract can execute again.
- Four real ASGI create/edit/YAML cases cover residual/parent and 2x/16x swaps.

The final combined prediction/training/grid/API batch passed **131 tests** in
**60.19 seconds**. The related legacy codec/parent/hybrid and shared refiner batch
passed **237 tests** in **100.86 seconds** before the final metadata-type checks
and precision expansion. The final precision/generation/failure probe passed
**29 tests** in **9.40 seconds**; this includes the 24 precision cases,
four real swapped generation/resume cases and parent cleanup. These overlap.

The earlier Full audit records tiny native VAE restoration differences near
1e-7 despite exact stored tensors. The combined parent/refiner MNT case had one
weight element differ by about 1.25e-6 after updates (one of 8192 in that tensor).
Parent/refiner model and moment comparisons use 3e-6; swapped-only cases retain 1e-6,
while noise/time comparisons remain exact. The helper's non-refiner defaults
are unchanged. Forward oracles and zero-attachment checks remain exact. This
is bounded numerical continuation evidence, not bitwise/convergence acceptance.

Backend files compile and really import with the documented CUDA stubs and a
final CUDA-uninitialized assertion. No servers were started or restarted and
no GPU availability polling or GPU calculation was performed.

## Still open

Official-weight GPU, quality/speed and owner UI acceptance; equipped-branch
codec/topology migration; the previously refused method/execution cross-products.
The full MOSS integration goal remains active.

Machine-readable CPU receipt（非公開証跡）.

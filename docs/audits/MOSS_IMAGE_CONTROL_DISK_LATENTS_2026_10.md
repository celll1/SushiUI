# MOSS Control offline disk latents

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `0c7cee38`.

Native MOSS Control now supports offline disk latent caches for resize and center-crop fitting. Its initial producer and mid-training regeneration explicitly pass the configured transform. Paired/generated/outpaint conditions use that same transform. A versioned transform/device suffix on the existing VAE namespace prevents cross-use of resize, center and legacy caches while retaining VAE identity checks and leaving text-cache identities unchanged.

Disk posterior draws are seeded by producer recipe, source content and physical target dimensions, inside a CPU/active-device torch RNG fork. Reproducing a missing latent does not advance the training RNG. Runtime recipes bind the disk producer. Random pixel crops, epoch crop augmentation and online collection still refuse disk mode; those require live encodes or saved latent windows. Other architecture disk producers retain their existing default center policy. REPA pixel strategy follows the resolved Control producer, with further cross-product acceptance pending.

| Surface | Behavior | Boundary |
|---|---|---|
| Initial encoding | Configured resize/center transform, deterministic posterior | Offline images |
| Cache hit | No VAE encode | Source/size key in transform/device/VAE-specific namespace |
| Setup miss / training miss | Same transform and source-bound posterior draw | Deterministic CPU acceptance; GPU kernels remain unaccepted |
| Conditions | Paired RGB, identity-processor generated RGB and Outpaint known pixels align | Learned detector quality remains unaccepted |
| Continuation | Existing optimizer/RNG/pending gradients plus disk producer recipe | Other codec/precision/topology/REPA combinations remain pending |

The full MOSS goal remains active; official-weight GPU quality/VRAM/speed and owner frontend semantic build/browser acceptance remain pending.


## CPU acceptance

The wide regression passed 267 tests without skips. After that run, the concept resolution contract was synchronized with the new producer; five focused tests passed, including two actual Control continuations through resolution warmup and random bucket selection. A final guard refuses disk-cache reuse without a verified VAE identity; its negative test and two repeated actual cached continuations passed. These scopes contain 273 distinct CPU cases (275 executions), not a second full-wide run after each localized change. Per-scope logs/hashes and source hashes are in the CPU receipt（非公開証跡）.

Twelve cache-hit cases cross resize/center fitting, paired/generated/outpaint conditions and normal/priority ordering. Tiny production FP32 components use a packed parent/hybrid source, live Qwen, batch size one, MNT2/GAS3 and a pending checkpoint at forward two. Moved-folder continuation compares exact latents, text/masks, times, conditions and applicable loss maps, then weights, optimizer/named pending gradients. Each initial run encodes three source images once; restored runs hit the same caches without VAE encoding. Four further cases delete caches during resumed setup or the first training read and compare regenerated stored tensors exactly. Pixel oracles independently check VAE inputs and outpaint pixels.

Two public create/edit/YAML-to-real-worker cases assert the requested disk mode survives constructor and train dispatch and reaches two CPU Control optimizer updates. They use temporary SQLite and disable core metric run IDs. Other boundary cases cover isolated global RNG, source/transform/size-bound posterior draws, device-policy mismatch without creating a CUDA context, incompatible dynamic configurations and published allowed values. Generated detectors are CPU identity stubs. Existing cache namespace/VAE identity/force-overwrite, ordinary Control/priority, image preprocessing, REPA region and required-value regressions pass. The concept extension uses 32 forwards, random resolution selection, a drawn/restored seed and a pending checkpoint at forward 26; existing non-Control planning keeps its legacy center policy.

Explicit compilation of all 14 changed/new Python files and final real imports pass with CUDA initialization stubbed and checked false. Ten Node frontend contract tests and TSX syntax checks pass. Static frontend review covers existing request types/defaults, preservation of disk mode through required-value adjustment, restored settings, the new conditional hint and existing submission/error/cancellation paths. Owner semantic build/typecheck and browser acceptance remain pending. The census remains 406 top-level defaults / 446 rows, with 49 shared rows whose full cross-products are unexhausted and eight pending/refused controls.

This supersedes prior Control disk-cache refusals only for the listed offline resize/center policies with verified VAE identity. Other codec/precision/topology/REPA and official-weight GPU quality/VRAM/speed remain unaccepted. Main was inspected at `47ce8e39`; changes since `087bfea3` add Anima audit/report updates, with no new common U-Net implementation. The full MOSS integration goal remains active.

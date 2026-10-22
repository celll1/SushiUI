# MOSS frozen-refiner ownership guard hardening

Source baseline: `a7febb403`, branch `codex/moss-image`. CPU-only acceptance; no server, package or GPU operations.

## Behavior

Live frozen-refiner bindings reuse the artifact declaration validator before their fields are accessed. Missing mode/manifest and non-JSON manifest contents now fail with `ValueError`. The FP8 guard validates target path types, dtype types and nested function/shape structure before indexing and comparing storage. Valid declarations and source-function semantics are unchanged; no API defaults or fields changed.

This prevents malformed runtime state from leaking `AttributeError`, `KeyError` or `TypeError`, or bypassing a declaration-format check. It does not add a tensor hash on every forward. Exact source/refiner/FP8 content checks at setup, checkpoint and reload remain their existing contracts.

## CPU proof

`backend/tests/moss_image_frozen_refiner_guard_test.py` has 80 cases. Every case first performs a finite healthy prediction with valid image/time/text inputs. It then corrupts exactly one declaration and asserts a clear refusal before the first DiT layer. Native and Parent-hybrid bindings cover resident and logical H2D streaming; both FP8 formats cover resident and streamed Parent-hybrid paths. All tests assert CUDA remains uninitialized. Streaming uses the existing host-backed transfer substitute and proves logical ownership only.

All 80 pass. A negative control loads the two guard functions from baseline HEAD into an isolated process and runs the same suite: 56 fail, 24 pass. The 24 already-rejected cases remain useful protection against weaker shape/inventory checks; the negative control is not a passing regression run.

Existing training, EMA, pending continuation and preview regression: **372 passed**, 26 warnings, 500.13 s. Together with the new suite this is **452 distinct passing cases**. Existing scheduler/Pydantic warnings remain recorded in the logs. See machine-readable receipt（非公開証跡）. The verification runner compiles changed Python and performs real API/trainer imports with CUDA initialization stubbed. Frontend/API shapes are unchanged, so this patch does not claim a new browser or frontend build acceptance.

## Remaining scope

Physical CUDA DMA, overlap, memory/speed and official-weight quality, browser interaction, optimized ConvRot with refiner, and unlisted option combinations remain pending. This hardening does not remove the broader implementation gates in MOSS_IMAGE_DESIGN.md.

## Probe lifecycle

Owner-authorized cleanup removed 5,343 synthetic payloads, 5,277,413,446 bytes. All 4,722 protected configuration/source/log/input files retain their exact hashes. Safetensors headers (3,337) and optimizer non-tensor/scalar metadata (2,006) were preserved with zero unreadable records. The shared local inventory was refreshed and marked cleaned; 26,216,500 logical bytes remain in the probe root. Logs, baseline/current source, runner and lifecycle scripts are retained under the ignored main-checkout `local/moss-refiner-guards-20261021/`. Official models, worktree/source, shared dependencies and other sessions were excluded.

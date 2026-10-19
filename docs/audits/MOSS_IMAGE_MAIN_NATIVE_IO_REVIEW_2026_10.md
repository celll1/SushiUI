# Main native-codec IO work: MOSS port review

Initial snapshot, 2026-10-19: main HEAD was `73eee65b`; this is a read-only review of uncommitted work, not a merge or acceptance claim. File states and hashes are captured in the snapshot（非公開証跡）.

Main now carries Anima legacy-spatial-bridge migration to plain native-channel patch IO. The prototype composes central bridge coefficients into input/output projections, fits plain IO through calibration, migrates partition-global projections, preserves unchanged optimizer states and resets changed IO moments. Loader and geometry paths read the strict `component.vae.native_io` declaration and reject latent-bridge payloads under it; Full export adds codec-bound guards, with end-to-end export acceptance still unverified. The current converter requires calibrated flat Anima without a refiner, image patch2, a padding mask, and no parent/hidden-grid or exposure-noise contract.

MOSS already supports target-channel spatial swaps and parent/hybrid IO, but this pure bridge-removal migration is a separate feature. The prototype cannot be copied directly: its declaration installation expects Anima `in_channels/out_channels`, while MOSS uses `config.latent_channels` and packs raw C channels into 4C on the half-resolution grid. Its patch/mask projection paths must map to MOSS `video_embedder` and `final_linear_video`; calibration must preserve MOSS normalization, packing and native noise-boundary semantics. Export/reload must restore the target codec without the legacy bridge.

A later port should retain unchanged body/Qwen optimizer moments and adaptive-clip scales/counts while explicitly resetting changed IO leaves; current active-clip owner checks intentionally do not claim this migration. Parent/hybrid, refiner, global-summary and GPU quality acceptance need explicit tests. Recheck the owner's committed interface and tests before integrating it. No main source file was changed, no main tests/server were run, and this work remains a tracked port candidate.


## Committed follow-up

Main now includes `5e8a055a` (Add opt-in native Anima IO migration controls).
The committed converter still requires a calibrated flat Anima patch2 model
without a refiner or hidden-grid/exposure-noise contract. Its owner audit,
`ANIMA_DIRECT_NATIVE_MIGRATION_20261019.md`, reports that tested plain bridge-free
initializers failed pure-T2I generation acceptance, despite runtime and optimizer
migration being implemented. This does not establish MOSS generation acceptance.
The snapshot JSON preserves the initial WIP evidence and adds hashes of pinned
committed converter, declaration, tests and audit blobs.

No main code was changed or copied into MOSS. A port must also handle the newer
MOSS named adaptive-clip history and per-group Schedule-Free state, explicitly
resetting changed IO leaves rather than bypassing continuation ownership checks.
Generation acceptance must precede any default activation.

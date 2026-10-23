# Training monitor layout and architecture view

The monitor opens on Metrics so the loss chart is above the schedule/config
detail. Status, progress, current metrics and start/stop controls remain above
the tabs. Trainer notices start collapsed, retain a visible count and have a
bounded scroll area. A failed run's error remains visible. Dataset/concept
diagnostics are collapsed below the metric charts. Samples/debug latents stay
in the independent right pane; mobile keeps the stacked layout.

| View | Contents |
|---|---|
| Metrics (initial) | Existing resizable metric panes, loss first by the existing default preset; chart choices/sizes remain persisted; dataset/concept diagnostics fold below |
| Structure | Read-only saved run/checkpoint architecture; graph first, parameter/source/legend details collapsed; refreshed on demand |
| Schedules | Existing runtime timestep distribution and LR commands/triggers |
| Checkpoints | Run-detail-backed checkpoint list/downloads with refresh |
| Settings | Saved configuration and existing eligible export/materialization/rebind tools |

Panels stay mounted when hidden: changing tabs does not discard chart choices,
pending commands or tool state. Structure inspection is deferred until its first
visit, then retained. Tab keyboard navigation supports arrows/Home/End with
roving focus; each tab names its panel. Switching a view resets only that view's
scroll position. Each newly selected run opens on Metrics. No training command
is sent by changing a tab, viewing a structure or changing preview resolution.

## Structure source and ownership

| Component | Shared / individual | Reason |
|---|---|---|
| Saved run parameters | Existing getTrainingRunParams / getTrainingRun | Run-specific configuration, independent of generation model selection/defaults |
| Checkpoint inspection and topology validation | Existing inspectDiTRewiring / previewDiTRewiring APIs | Metadata/config/header and CPU plan inspection; no GPU model load or new endpoint |
| DiT/U-Net drawing and parameter summary | Shared DiTRewiringGraph / DiTParameterSummary | Same region, learned skip, convolution, full-rank fusion and storage semantics as the topology editor |
| Temporal alignment | Shared temporalRewiringGrid | Retains the architecture's frame/token/padding contract |
| Run/checkpoint selection and preview grid | Individual trainingMonitorArchitecture helper | Training snapshot, resume source and saved base resolutions differ from generation geometry |
| Native transformer layout | Individual compact SVG from inspected streams | Shows verified block counts without inventing U-Net regions or cross-stream connectivity |
| Native SD/SDXL/Chimera U-Net and VAE | Individual conceptual stage SVG | These are not DiT token-region plans; do not invent detailed block counts |
| YuE2 | Individual Phase-A planner schematic | Training is planner LoRA; acoustic topology would describe the wrong trained component |

Full training resuming `latest` inspects the highest numeric-step primary full
checkpoint from a fresh run-detail read (the lightweight list can omit paths),
including native directory
bundles; explicit full resume sources are honored. LoRA/ReLoRA/Control inspect
the frozen/base artifact, never pretend an adapter file is a native model.
Configure mode uses the saved run spec; inheritance uses inspected checkpoint
topology, with the saved topology snapshot as fallback when no artifact topology
is present. An architecture mismatch is reported rather than drawn.

The display is a **snapshot**, not live tensor telemetry or a per-parameter
trainability map. Refresh reads newer checkpoint/config information; it does not
edit it. Image previews use the run's saved base resolutions, not generation
defaults; actual buckets/crops can differ. Temporal previews use inspected
native geometry. Missing dimensions leave explicit region descriptions instead
of fabricating a grid. Missing/unreadable source or invalid topology shows an
error and retry. Model inspection/plan requests are aborted on run changes,
refresh/unmount; late responses cannot replace the selected run's structure.

Checkpoint reads refresh on tab entry or explicit refresh, because the lightweight
run list omits checkpoint paths. Late/aborted requests cannot overwrite another run.

Only optional AbortSignal arguments were added to existing frontend API helpers;
REST payloads, OpenAPI, backend code and all generation/training defaults remain
unchanged. Server/training lifecycle controls are unchanged.

## Verification (2026-10-24)

Frontend contract tests include numeric full-checkpoint selection, adapter/base
separation, configuration/inheritance precedence, saved resolution/parent and
temporal geometry, API signal propagation, native VAE/U-Net/planner coverage,
identity/config errors, keyboard tab navigation, late-response cancellation and
retry. Existing contracts are retained. Type-check and isolated production build
are run with installed dependencies without touching serving `.next` outputs.

Read-only real run185 inspection resolves Anima Hybrid U-Net,28 main blocks and
one region. The existing CPU plan endpoint validates its1024px saved-resolution
preview and residual skip. No GPU model load, stop/start or server restart is
used. Browser visual acceptance requires an authenticated local UI session;
an unauthenticated sign-in page is not reported as monitor acceptance.

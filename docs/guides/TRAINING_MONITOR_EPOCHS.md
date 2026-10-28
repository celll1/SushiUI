# Training monitor epoch semantics

The trainer's zero-based `epoch` counts passes of the current dataset plan.
A supported dataset change can restart that counter at zero while retaining
global step, optimizer moments and exposure history. That is a new dataset
segment, not evidence that all items in the previous plan were visited.

The monitor separates a one-based display epoch from the local configured
budget. For example `Epoch: 2 · Dataset 2: 1 / 20` means a confirmed restart
began a second segment and its first pass. The configured 20-epoch budget,
sampler state, scheduler and checkpoint bookkeeping remain unchanged.
Ordinary resumes never increment the display epoch.

`GET /training/runs/{run_id}/metrics_db` supplies optional `epoch_context`
and completed `epoch_boundaries`. All retained metric epoch/session ranges
are considered before chart downsampling. The current unfinished epoch has
no end boundary. Normal transitions use the last recorded old-epoch step;
sparse metrics do not establish an exact unseen transition. Dataset resets
use their explicitly recorded global step. Catalogue resume markers are
reconciled with the first post-resume metric, avoiding an invented extra
resume when those steps differ by one.

`core/training/epoch_timeline.py` is a shared, CPU-only presentation reader.
Legacy BaseTrainer reset evidence comes from explicit initialization messages
and a corroborating metric resume session. Reads are capped at 1 MiB per log
and cached by path, size and modification time. Missing, inaccessible,
truncated or unrecognized evidence is not guessed. Preserve logs when moving
a run if this historical display is needed; no model is loaded and no state
is written by this reader. Specialized trainers without this reset evidence
retain their metric-local semantics. This is not a new admission policy.

`TrainingMetricsContext` shares one metrics request across header and charts.
`trainingEpochs.ts` owns labels and merging by segment/epoch/kind; authoritative
fetches replace provisional live boundaries. `TrainingChartMarkers` is shared
SVG rendering: epoch lines are cyan dashed; resume lines are orange solid.
Within three screen pixels the epoch stroke widens behind the resume stroke,
so both remain visible at their actual coordinates. Labels stay at opposite
vertical ends and point inward near the right edge; both tooltips list the
coincident events. No boundary is moved to a false step.

Older backends still work, but cannot provide dataset segment history. The
client drops their unfinished moving epoch endpoint. Full reset context needs
the new backend response, so publication requires the next authorized backend
restart. Never interrupt a live run solely to publish these display changes.

See the [2026-10-28 audit](../audits/TRAINING_EPOCH_BOUNDARIES_2026_10_28.md).

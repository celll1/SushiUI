# Training resume startup optimization plan

- Baseline: `a392d4d151c7be37c7057bafeda519c361b76d7e`.
- Branch: `codex/training-resume-startup`; production run185 remains running.
- Scope: host-side startup profiling and exact CPU optimizations; GPU acceptance is deferred.

## Investigation

Correlate the most recent restart log and API evidence with startup owners: worker imports/config, dataset metadata/captions, model/topology loading, crop geometry, concept-count preview, optimizer setup/restore, conditioning/latent prefill and first real update. Historical logs lack timestamps for several stages; distinguish evidence from hypotheses. The initial candidate is full concept-plan construction across all epochs only to obtain batch counts.

## Implementation and safeguards

1. Add shared low-overhead wall/CPU startup measurements without CUDA synchronization, model allocation, new API defaults or changes to training state.
2. Profile representative CPU metadata fixtures against the baseline. Remove measured redundant work in count previews through a shared exact planning path; preserve actual training plans, classification/digests, occurrence identity, replay, packing, crop geometry, RNG and checkpoint admission.
3. Keep changes architecture-neutral where ownership is shared. Document specialized paths and exclusions. Never weaken named optimizer restoration, dataset fingerprints or resume contracts.
4. Do not modify production parameters, YAML, samples or server processes. Real images are not required; use synthetic metadata and retain private source/config/log evidence under the inventoried local directory.

## Verification and deliverables

- Commit this plan before source edits.
- Compare old/new full plans and count previews across seeds/epochs, multipliers, replay, tails, packing, geometry and architecture-specific identities. Assert RNG isolation and failure behavior.
- Run focused and adjacent CPU tests, compile changed backend modules and import the real stack with CUDA initialization stubbed. Record frontend static verification separately.
- Publish reproducible CPU timings and their limits, implementation ownership and a finite GPU queue: representative derived restart, optimizer/checkpoint/RNG equivalence, memory, prefill and time to real update. No GPU job or production interruption in this task.
- Recheck run185 read-only, including unchanged params/sample/YAML and CNN epsilon `1e-10`; refresh probe inventory and commit results. Main integration is a separate gate.

## CPU stage completed

The shared count/geometry path and host startup spans are implemented. See the [implementation guide](../guides/TRAINING_STARTUP.md) and [CPU acceptance audit](../audits/TRAINING_RESUME_STARTUP_2026_10_25.md). The CPU stage did not interrupt production. The subsequently authorized GPU stage and restoration evidence are recorded in the [GPU audit](../audits/TRAINING_STARTUP_GPU_2026_10_25.md).

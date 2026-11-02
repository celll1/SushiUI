# Public validation contracts

These files describe source-derived option inventories, analytical schedules and
a synthetic topology contract. They contain no per-item images, tags or prompts.
Private measurement receipts and benchmark manifests stay outside Git.

| Contract | Consumer |
|---|---|
| [Training census](TRAINING_SYSTEM_CENSUS.json) | `tools/audit_training_system.py` and the training census guide. |
| [Flow schedule goldens](TIMESTEP_SHIFT_CROSS_ARCHITECTURE_2026_10_27.json) | Schedule oracle tests. |
| [Tagger option inventory](FOVEATAG_OPTION_PARITY_2026-10-03.json) | Defaults/request coverage tests. |
| [Synthetic topology graph](hybrid_anima_public_feature_fusion_matrix_2026-10.json) | Hybrid graph restoration tests. |
| [MOSS option inventory](moss_training_options_2026-10.json) | Source census reproducibility test and its [generated table](moss_training_options_2026-10.md). |

The documentation publication rules and `tools/doc_publication.py` apply here.
Source/metadata checks do not establish GPU behavior or model quality.

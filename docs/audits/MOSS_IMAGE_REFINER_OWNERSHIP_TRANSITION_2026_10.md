# MOSS refiner ownership with topology and width migration

Full AdamW continuation now permits all six directed transitions between
`joint`, `refiner_only` and `base_only` while converting topology and growing
the local refiner in the same optimizer boundary. Both the native codec and
an existing calibrated external codec are exercised; the external case also
rebinds the implicit hidden parent grid. Physical codec replacement is separate.

The structure-state preflight carries known frozen source owners to the shared
refiner validator and admits shared owners returning from parked state. It
continues to reject missing, duplicate or incompatible state. Inactive structural
records validate against captured source shapes before retirement; compatible
body moments survive whether active or parked. Resized-refiner moments restart.
The current optimizer groups keep their requested independent learning rates.

The 12 positive CPU workflows start from trained joint moments. Refiner-only
and base-only sources are first resumed without topology/width changes, so their
parked histories are nonempty. The combined conversion compares all compatible
active and parked moments exactly, keeps frozen weights unchanged through
updates, and compares the later ordinary replay's complete model and EMA.
The configured refiner LR factor is 0.37, checked at every optimizer step.

Ten negative cases cover missing parked body ownership, incorrect recorded
shape, malformed moment shape, different optimizer class and different beta
policy on both codecs. Four public ASGI create/read/edit/YAML cases reuse the
existing API fields. Two nonquantized CPU Schedule-Free workflows verify that
ownership changes fail explicitly before any training update. Same-mode SF
width/topology conversion retains its previous acceptance; this does not
establish a mapping for group averaging histories after an ownership change.

**259 distinct CPU cases pass**: 28 new ownership cases, 143 shared refiner /
Anima / compact-SF / SF-depth cases and 88 existing SF / census cases. Repeated
initial and strengthened final runs are excluded from the distinct count.
Reproducible XML/log and source hashes are recorded in the
machine receipt（非公開証跡）.
CUDA triggers are stubbed and CUDA stays uninitialized. No servers are started
or restarted and no packages are installed.

No API fields, defaults or frontend code changed. Source review confirms the
shared training form, API types and parameter transport already carry the three
modes and independent LR from schema defaults. No new frontend type-check,
build or browser result is claimed. Existing public-route warnings concern the
Pydantic dict deprecation.

Official-weight GPU quality, speed and memory acceptance, physical offload,
packed optimizer updates, other optimizer/precision combinations, simultaneous
shrink plus mode conversion and owner browser acceptance remain pending.
Schedule-Free ownership conversion and physical codec replacement remain
unsupported. Main is read-only at `4d9cb6b64`; there is no new runtime delta.

The previously authorized cleanup was already completed with settings, source
and logs preserved. This turn's new synthetic probe outputs are inventoried
separately and proposed for cleanup after validation; no new deletion is
performed. The shared ignored ledger and local cleanup dry run preserve their
measured capacity and protected file list.
The fresh dry run lists 2,954 synthetic weight/optimizer payload files totaling
2,134,703,793 logical bytes, with 4,191 configuration/source/input/log files
protected. No deletion is performed for these newly generated probes. The
ignored proposal is `local/moss-refiner-modes-20261021/cleanup-proposal.json`
in the main checkout; it requires owner authorization and a fresh dry run before
deletion. All probe processes exited before this final inventory refresh.

Follow-up: [Adafactor and truncated refiner transitions](MOSS_IMAGE_REFINER_ADAFACTOR_2026_10.md) extends the AdamW growth-only matrix to explicit shrink and Transformers Adafactor, with stronger malformed-state and dynamics-policy refusal.

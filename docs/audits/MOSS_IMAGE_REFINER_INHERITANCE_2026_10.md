# MOSS refiner inheritance and unchanged Parent declarations

Saved MOSS refiner mode is resolved from header metadata before ownership,
optimizer and offload admission. The preflight result reaches the actual trainer
configuration instead of remaining in a temporary validation dictionary. Mode
omission provenance remains separate from the effective value: explicit joint,
refiner_only or base_only choices retain precedence, absent saved metadata uses
the configured/default fallback, and invalid saved metadata is refused.

Pydantic request validation and YAML generation now retain field-presence
information when materializing defaults. Generated MOSS YAML stores the resolved
mode and its explicitness marker; create/edit params expose that resolved mode,
so opening the editor does not display a conflicting default. API fields and
SSOT defaults stay unchanged. The UI explains omission versus explicit choice;
submit/cancel/error handling and existing controls are unchanged.

Early preload and folded-depth admission can read the source header when the
mode has not yet been normalized. The shared frozen-scope predicate is read-only
and explicit mode still wins. Native folded BlockSkip compares explicit and
inherited refiner_only training, with frozen/live Qwen, packed-code retention,
optimizer and EMA parity. Physical transfer/events/device placement use CPU
substitutes; actual trainer, conductor, optimizer and checkpoint code executes.

An explicitly repeated Parent/Parent-hybrid declaration is resolved using the
existing shared topology resolver with install=False. If it preserves the
loaded structure, refiner-only Qwen materialization leaves the unowned INT8 DiT
packed. New Parent configuration, codec migration and structural transitions
keep their separate floating-source path. No ownership or source-contract check
is bypassed. The new-parent conversion control still materializes when needed.

The training matrix combines Parent/Parent-hybrid, AdamW/Transformers Adafactor,
frozen/live Qwen and resident/H2D execution. Explicit structure plus omitted
saved mode compares resident results and MNT2/GAS3 pending-gradient continuation:
all model/Qwen/VAE tensors, optimizer state, EMA, parked history and LR match.
Frozen base tensors/codes stay unchanged and the source artifact hash matches.
Header-only tests forbid component loads, verify explicit override and legacy
fallback, and reject malformed saved mode. Public HTTP create/edit, returned
edit params and YAML cover omitted modes with and without H2D.

The initial seven regressions reproduce unnecessary Parent materialization and
late saved-mode resolution. Follow-up probes identified lost propagation from
a checked copy, then loss of explicit-field provenance in Pydantic and YAML
preflight; all are corrected. The existing 225-case packed/partial Full,
Qwen, floating-refiner and FP8 regression is recorded separately from final
API/config acceptance. No numerical tolerance, compiler setting or gate is
relaxed. GPU quality, VRAM/speed/physical transfer, browser operation and
unlisted depth/codec/precision/structural products remain pending.

Final counts, reports and cleanup evidence are in the
machine receipt（非公開証跡）.

Acceptance totals 269 distinct CPU cases after targeted reruns, including the
225-case broad regression and final 34-case API/config gate. The UI has 49
contract and 11 form-state cases, zero type diagnostics and an exit-0 isolated
production build. The final source-derived census has 410 defaults and 450 rows;
its reproducibility test passes. Diagnostic failures remain recorded rather than
being discarded or counted as successful runs.

Owner-authorized cleanup removed 3,572 synthetic-weight/build files,
including 61 ReLoRA companions (18,217,565,863 logical bytes). All
5,359 protected paths remain; 5,358 regular-file SHA-256 values match
before/after. The ten roots retain 35,254,792 bytes of configuration,
source, input and log/report files. Metadata from 2,279 weight/companion headers
was copied without tensor data to the ignored main local audit directory
`<PRIVATE_PATH>`
(12,935,729 bytes). Fresh dry-run/removal manifests and ledger/CSV are
retained. Main source remains read-only at f88332a61; deployed model weights,
worktrees and shared dependencies are preserved.

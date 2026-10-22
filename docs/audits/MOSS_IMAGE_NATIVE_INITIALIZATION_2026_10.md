# MOSS native U-Net initialization (2026-10-21)

Follow-up: the [independent-source calibration audit](MOSS_IMAGE_EXPLICIT_CALIBRATION_2026_10.md)
adds edited architecture references while retaining the safeguards below.

## Implemented behavior

New MOSS native-grid inspection templates and the 42-block preset use the fast
coarse path by default. Pooling independent tokens changes the pretrained
function: this is approximate initialization, not exact output preservation.
Existing saved topology declarations are retained. The shared schema exposes
`region_defaults.native_preserve_output = null` from `param_defaults.py`;
OpenAPI and the frontend response type match it.

The editor exposes optional `gated_teacher_v1` replay, with its extra compute
cost. Changing the toggle invalidates the validated plan. Configure/pending/
hybrid-edit restrictions and parent/phase/multiscale exclusions are retained.
Zero gates reproduce the original independent-token path until retirement;
saved gates and scalar boolean retirement flags determine subsequent execution.
No live-browser acceptance is claimed.

## Calibration and publication boundaries

`core.rewiring.native_initialization.calibrate_native_unet` is an offline Python
primitive, consistent with main. It is not a new public REST calibration job.
The existing public MOSS hybrid-initialization worker remains available and is
covered by CPU integration tests. Its student now executes coarse-only even
when exact replay was requested, avoiding a zero-loss replayed teacher.

The native primitive accepts a caller-owned isolated resident candidate,
explicit parameter ownership, native fit records, separate held-out records,
and a mandatory generation acceptance callback. Callers own the actual data/
prompt split, cached original rollouts, quality criteria and publication.
Distinct record objects are enforced; statistical independence is not inferred.
Active block-offload conductors are refused. This does not establish safety for
arbitrary installed generation/offload hooks: callers must isolate the candidate.

Original unpooled predictions are cloned to CPU before fitting any selected
weights. Fitting uses the coarse path with a fresh optimizer. An optional
prediction transform affects fitting loss only; held-out metrics remain in raw
physical prediction space. Relative-RMS reductions use FP64 with a 1e-12 energy
floor. A null numeric bound delegates acceptance to the mandatory generation
callback; finite held-out evaluation still runs. Optimizer gradients and fit
work tensors are released before rollout review.

Only accepted prediction and generation checks allow teacher retirement.
Cancellation, invalid/nonfinite data, optimizer faults, rejection and partial
retirement failures restore selected weights, gates/flags, module modes,
requires-grad and Torch RNG. Rejection restores weights but retains the
installed coarse topology: an unprotected candidate does not acquire a teacher.
The report explicitly distinguishes this from topology rollback. Publication
and source optimizer/run-position migration are not automatic; callers must
save an accepted candidate and begin a compatible fresh optimization boundary.

MOSS hybrid publication now includes `rewiring_preservation.*`. Retirement
flags must be exact scalar booleans; other appended weights must be finite
supported floating types. Full structural validation, source-hash recheck,
readback and atomic publication remain enforced. Tests cover floating and
ConvRot, single-file and sharded packages, protected/unprotected operation,
phase compatibility, malformed flags and rejected nonfinite gates.

## Main review

The port was scoped to committed source, without merging the owner's active
checkout. Reviewed/used commits:

| Main revision | MOSS disposition |
|---|---|
| `d2fada360` | Shared coarse-only fitting/native-calibration primitive and initialization UI reviewed and ported with MOSS ownership and rollback checks |
| `1d49f1187` | Fast coarse default retained; exact replay stays opt-in; optional fitting transform and numeric bound supported |
| `27e98ac5c` | Shared offline noise-prior statistics now collect on CPU and copy results to each buffer device |
| `1a8d3da4e` | Fit gradients/work tensors released before generation review |
| `37317ec45` | Anima composed-coefficient identity-device fix reviewed; Anima-specific code not copied |
| `9c8b368a9` | Anima quality/cost audit reviewed; its measurements and owner acceptance are not MOSS acceptance |

Anima-specific fresh-clean VAE/readout initialization and broader codec policies
were not wholesale imported. Earlier reviews of main `97108ad9e` and its then
uncommitted work are historical; the committed primitive/default follow-up above
supersedes their previous 'not yet ported' status.

## Verification and limits

Final verification: **172 CPU tests passed**, including actual API/trainer
imports and py_compile of every changed Python file with CUDA asserted absent.
**63 frontend contracts passed**; standalone type-check (zero diagnostics) and
isolated production build both exited 0. UI source review covered API/default
types, immutable toggle state, invalidated plans, busy/configure restrictions
and retained asynchronous operation paths. Source review is separate from
these automated checks and from pending browser acceptance.

Two inspection tests originally failed with both baseline HEAD and this change:
their fake SimpleNamespace models could not install already-existing adaptive
gates. Main's real torch.nn.Module fixture repair was ported; assertions and
numeric tolerances were not relaxed. Historical failure logs remain retained.

CPU fixtures exercise actual MOSS attention,
Euler latent sampling, native/ConvRot loading, cancellation and strict exports.
Positive retirement fixtures with a zero prediction head establish mechanics
and save/reload behavior only. Nondegenerate fixtures establish coarse drift
and rejection/rollback; they do not prove realistic compression quality.

Official-weight GPU images, memory, speed and quality, physical CUDA transfer,
and browser operation remain pending. No server was started/restarted; CUDA
initialization was stubbed for the real trainer/API imports and asserted absent.
No official model, active training checkpoint, shared cache or worktree is a
cleanup target. Private source/configuration/logs/receipts are retained under
`<PRIVATE_PATH>`; owned synthetic tensor and
isolated build payload cleanup uses fresh path/link/hash/process checks.

## Owned probe cleanup receipt

After terminal CPU/frontend jobs, the shared ledger was refreshed and 16 owned
probe roots were marked cleanup_proposed. Fresh absolute-path, reparse/link,
file-identity, hash and active-process checks preceded deletion. Embedded
safetensors headers/metadata were retained for 2,751 synthetic packages.
Only synthetic tensor/checkpoint payloads and isolated .next build payloads
were removed: **3,365 files, 6,430,546,479 logical bytes**. All **7,232 protected
paths** remained; **7,229 regular-file hashes** matched. Remaining retained
source/configuration/log/report content measured 25,675,166 logical bytes.
These are logical file sizes, not a claim about free-space movement during
other agents' disk activity. The ledger and companion CSV were refreshed.
Detailed deletion and protection receipts remain in the ignored local archive;
no probe tensors, build outputs, local inventory or private logs are committed.

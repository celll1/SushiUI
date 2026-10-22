# MOSS fresh host refiner and parked optimizer policy

Newly seeded inactive MOSS owners now derive their semantic settings from the
target optimizer defaults and retain its weight_decay. The first active group
may be a refiner or conditioner override and is not the policy the absent body
group will use. The seed still supplies only supported moment semantics and
initial parameter identity; choosing a different decay for the fresh target run
is valid. That target policy must then survive freezing and later mode changes.
No API default is changed. MOSS Full now also permits an explicit first attach
in base_only mode: the zero-output branch stays frozen and is saved for later
joint/refiner_only activation. Both runtime and public preflight accept staging;
existing optimizer-boundary and pending-gradient restrictions remain in force.

Shared local-refiner state preparation builds the candidate parked map locally
and publishes it only after every live group passes policy checks. Previously
a late group mismatch could clear the old inactive map before raising. Failed
preparation now retains its prior parked history and leaves live optimizer state
untouched. This publication rule applies to the shared subsystem; it does not
claim a transaction across subsequent physical GPU relocation or optimizer load.

The pre-fix CPU oracle reports six failures and two matching-policy controls:
AdamW/Adafactor records lack target decay, changed decay is not refused, and late
policy errors replace the old parked map. Final unit cases include matching
restoration, target default versus active-group decay override, mutation-free
refusal and older records missing weight_decay. Legacy records remain readable;
unknown historical policy is not reconstructed or claimed as validated.

Real MOSS coverage combines ordinary AdamW/Adafactor seeds with plain-velocity
and native clean-head sources, a fresh width6 refiner and conventional
host-gradient Block Swap. FP32/BF16 checks compare initial active/parked moments,
fresh branch state, target decay, weights, RNG and scheduler. Actual FP32
full-frame and partition runs use live Qwen, fresh EMA and MNT2/GAS3, compare
against resident training and resume pending gradients after removing the seed.
All model/Qwen/VAE tensors, optimizer moments, parked history, EMA and LR scheduler
are compared. Frozen body or refiner parameters remain unchanged in their
respective update modes. Optimizer-boundary joint reactivation restores parked
ages/policy or starts a previously frozen fresh branch without old moments.
The first expanded run had four age-oracle failures: MNT2/GAS1 performs two
optimizer updates per image step, whereas the test expected one. The corrected
oracle checks the update-counter delta and fresh parameter age independently
of inherited base history; production optimizer code was not changed for this.
Unseeded base_only training checks frozen zero output, changed base weights,
checkpoint mode/weights and trainable reactivation. In-process public HTTP
create/edit and YAML preflight cover all three fresh modes.

Physical transfers/events/device placement use the existing CPU substitutes.
The actual optimizer, host-weight autograd, conductor, trainer, checkpoint and
shared refiner preparation code execute. Official-weight GPU quality, transfer
costs, VRAM and performance remain unaccepted. BF16 training math is not inferred
from BF16 initialization. Additional topology, width and precision products
still need their own acceptance.

OpenAPI and the existing warmstart form explain target policy retention; request
fields/defaults and submit/cancel/error wiring stay unchanged. The first isolated
build failed the ordinary unescaped-entity lint gate on an apostrophe added to the
explanatory JSX text. The phrase was corrected and checks rerun; no lint/type gate
or compiler setting is disabled. Browser operation is not claimed. Backend
syntax checks and real imports use CUDA trigger stubs and assert CUDA stays
uninitialized. Main remains read-only at f88332a61, with no new U-Net runtime
port required and no server/package/owner GPU change.

Final distinct CPU results, frontend reports, diagnostic logs and cleanup hashes
are recorded in the machine receipt（非公開証跡）.

Acceptance totals 313 distinct CPU test cases after targeted corrections and
reruns, plus 49 frontend contract cases. Type-check has zero diagnostics and the
isolated production build exits 0. The option census is regenerated from the
final source and its reproducibility test passes (410 defaults, 450 rows).

The owner-authorized fresh cleanup dry run selected 5,397 synthetic-weight and
isolated-build payload files. Deletion reclaimed 16,296,288,172 logical bytes;
8,182 protected paths remain, including 8,179 regular files whose before/after
SHA-256 hashes match. Retained configuration/source/input/log/report payloads
measure 62,398,204 bytes. The main ignored ledger/CSV is refreshed and all nine
roots are marked cleaned. Detailed manifests and predelete/results remain under
`<PRIVATE_PATH>`; diagnostic test and build
logs remain available. Shared dependencies, main source, worktrees and deployed
MOSS weights are preserved.

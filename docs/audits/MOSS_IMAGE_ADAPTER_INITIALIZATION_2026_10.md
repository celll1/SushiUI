# MOSS LoRA/ReLoRA weights-only initialization

2026-10-20, `codex/moss-image`, after `c09ae4bb1`.

## Delivered contract

`moss_adapter_initialization_path` is an optional local adapter file for a new
MOSS `lora` or `relora` run. Its empty default lives in `TRAINING_DEFAULTS`.
OpenAPI, strict request validation, create/edit/YAML, worker train config,
frontend types, edit/preset restoration and the method-gated input are wired.
Non-MOSS configs and other methods refuse this option before model loading.
An existing resolved normal resume takes precedence, including when the seed
has been deleted. `latest` with no checkpoint can initialize a new run; an
explicit missing resume remains an error.

Initialization restores adapter factors and owned structural/global/Qwen
payloads, with matching algebra/options, exported rank and alpha, latent/native
codec identity, target scope, Qwen base/tokenizer and Parent frozen-source
contracts. Existing ConvRot and FP8 execution validation remains in force.
All payload tensors, including auxiliary alpha, must be finite. Shapes, target
casts and overflow are checked before tensor commit; source stat snapshots
protect preparation/read boundaries. The original source file is unchanged.

The optimizer, scheduler, run counters, dataset/RNG position, pending gradients,
EMA and REPA projector start fresh. Cumulative ReLoRA factors initialize at the
exported rank/alpha against their original base. The old merge companion is not
required or imported, and the new ReLoRA history starts empty. Explicitly
materialized ConvRot ReLoRA requires the same materialization contract. Ordinary
LoRA does not silently discard that contract and currently refuses this case.

Raw decoder-rebound adapters are weights-only even when renamed to a checkpoint
filename. A successful new run writes a bounded `moss_lora_initialization`
receipt with source SHA256, source step/epoch, compact decoder-pair lineage and
one previous seed digest. It omits the raw converter marker. Subsequent normal
resume restores the receipt from its own checkpoint without opening the seed.
Legacy checkpoints without this receipt remain accepted by the existing path.

Schedule-Free evaluation-x weights may seed a fresh run. The normal evaluation-x
resume refusal stays in force. The new run does not inherit the source
Schedule-Free artifact policy. The initializer skips old REPA projector restore;
a newly configured REPA run creates and saves its own projector.

## CPU and source evidence

`backend/tests/moss_image_adapter_initialization_test.py` contains 35 cases:

- LoRA, LoHa, LoKr and floating DoRA with real AdamW/Transformers Adafactor
  updates, fresh parameter ages, seed SHA preservation, and resume after seed
  deletion.
- A merged cumulative ReLoRA export initializes either ordinary LoRA or ReLoRA
  without its old companion. New ReLoRA performs its own first merge.
- Legacy, target-channel, plain and clean Parent/hybrid structures retain their
  payloads and perform new updates. Decoder-rebound Qwen works TE-only/joint.
- ConvRot sources retain frozen codes through FP32/BF16 learning. Explicitly
  materialized cumulative ConvRot ReLoRA retains its execution declaration and
  starts a fresh merge history. Native global-summary payloads update.
- MNT2/GAS3/EMA resumes from step2 with the seed removed match uninterrupted
  new-run factors, every optimizer moment and EMA shadow/cadence, for AdamW
  and Adafactor.
- Actual public create/edit/YAML enters fresh LoRA/ReLoRA learning. Fresh REPA
  trains with a CPU fixture teacher and no source projector. A synthetic valid
  Schedule-Free evaluation-x declaration tests initialization/resume separation;
  it is not a numerical Schedule-Free export-quality measurement.
- Wrong rank, algebra, latent identity, artifact kind, malformed converter
  receipt, NaN auxiliary alpha and changed input files are refused. Renamed raw
  converted adapters remain nonresumable.

The CPU runner compiles changed Python, performs guarded real route/trainer
imports, forces CPU execution and asserts CUDA remains uninitialized.
A reproducible CPU invocation, using the repository venv and the import guards
from `AGENTS.md`, is:

```python
import sys
sys.path[:0] = ["", "backend", "backend/tests"]
import torch
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
torch.cuda.is_available = lambda: False
torch.set_num_threads(1)
import pytest
code = pytest.main(["-q",
    "backend/tests/moss_image_adapter_initialization_test.py",
    "backend/tests/moss_image_training_public_test.py",
    "backend/tests/moss_image_decoder_adapter_rebind_test.py",
    "backend/tests/moss_image_control_initialization_test.py",
    "backend/tests/moss_image_relora_text_test.py"])
assert not torch.cuda.is_initialized()
raise SystemExit(code)
```

Frontend source review covers server defaults, explicit request method/model
gates, create/edit restoration and input state. The new executable input test
checks both methods, defaults, edits and exclusion of other methods/models.

Final regression: **186 passed** (35 new initialization cases and 151 existing
cases), zero failed/skipped. Frontend: **191 passed**, zero failed/skipped.
Isolated type-check and production build both exit0, with zero type diagnostics.
OpenAPI/Pydantic/default agreement is verified separately. The first expanded UI
invocation lacked two required defaults-fixture environment variables; after
regenerating fixtures from the current defaults and setting both, the full suite
passed. Production sources match the successful isolated build snapshot.

See machine evidence（非公開証跡） for
final test counts and isolated production type-check/build results. GPU and live
browser acceptance were not run. Existing Adafactor scheduler-wrapper warnings
and pytest/Pydantic deprecations are recorded, not suppressed. No shared optimizer
or scheduler algorithm is changed.

## Remaining scope

Follow-up: [inherited materialization](MOSS_IMAGE_MATERIALIZED_LORA_2026_10.md)
adds explicit ordinary FP32 LoRA support for the materialized ReLoRA case
refused at this audit revision.

This continues the new initialized run; it does not migrate the original source
optimizer/runtime, caches or ReLoRA companion. Other precision, FP8,
Schedule-Free numerical, offload and topology cross-products remain unaccepted.
Materialized ReLoRA-to-ordinary-LoRA needs an explicit persistent execution
contract before support can be claimed. Official-weight GPU quality/memory/speed
and live-browser acceptance remain pending. The option census is 409 top-level
defaults /449 rows; its AST candidates are not execution evidence.

Main remains `31d89e2e4` (Anima Parent continuation documentation). No new shared
production change appeared during this milestone. No deployed weights or server
lifecycle were changed.

# MOSS initializer scope and reproducible training census

The two explicit MOSS initialization fields now share an architecture check:
`moss_optimizer_warmstart_path` and `moss_adapter_initialization_path` require a
locally identifiable MOSS base when nonempty. API create/edit validates this
before persistence; request-to-YAML conversion uses its detected architecture;
direct YAML preflight validates before model or dataset work. Existing method,
optimizer, codec, source-hash and resume checks remain in their owners. Empty
paths cause no source inspection, and SSOT defaults are unchanged. The existing
trainer guard remains a final defense.

Previously, a non-MOSS Full run with a MOSS optimizer seed could pass request
validation and configuration conversion, then fail in the trainer constructor.
The shared scope check makes its API error immediate and aligns API/YAML
behavior. Adapter initialization already had a configuration-builder guard;
the API and direct YAML now share the early architecture boundary too.

The new CPU suite checks actual ASGI POST/PUT 422 responses and unchanged DB
rows, direct YAML/config-builder refusal before architecture/model/dataset
work, strict string paths, inactive no-IO behavior and header-only MOSS
recognition without opening the seed. Existing initializer suites cover valid
MOSS LoRA/ReLoRA and Full seeds, exported artifacts, optimizer freshness,
continuation and HTTP/YAML transport. No server or GPU is used.

Four previously recorded required-values failures are repaired at their actual
enforcement surface. The negative fixture now supplies a nonempty seed path;
its test drives the real LoRA/Full constructor with a forbidden model-load
sentinel instead of expecting the SenseNova-only contract to enforce a shared
MOSS-only field. SDXL keeps the shared empty-path requirement, while unknown
architectures remain unconstrained. UI source review checks the hidden-field
architecture/method gate and submission reset rather than requiring a disabled
control for an option the form does not display. No production constraint is
removed and no test is skipped.

The census generator had stale descriptions for six native/external vision
rows relative to the already accepted table. It now reproduces those existing
assessments, keeping external source selection, mutable ownership, learning rate
and per-item gradient routing distinct. All 410 defaults and 450 row identities,
defaults, statuses and assessments remain unchanged. Regeneration refreshes AST
consumer line references, which are search candidates rather than proof of
execution. A new test executes the CLI with the repository interpreter and
compares its complete JSON and Markdown with the tracked artifacts.

Python compile/import, CPU test results, source hashes and the frontend no-emit
result are recorded in the receipt（非公開証跡）.
Frontend source review covers types, the MOSS/method gate, submit reset and
backend error display. The create/edit catch previously forwarded FastAPI
validation arrays directly into React error state. A string formatter now
extracts field locations/messages, deduplicates repeated messages and retains
server/network/fallback text, without rendering extra input/context payloads.
Real React rendering and malformed-payload cases are tested. The frontend
contract suite has 15 passing cases; isolated no-emit type-check and production
build both exit 0. Browser acceptance remains separate. Physical GPU transfer,
quantized kernels and official-weight quality remain outside this CPU audit.
The ten host-state/pinning harness failures recorded in the Cautious audit are
not repaired by this change.

Read-only review of main `a42ac5429` found only a recovery-audit addition after
`4a5e95de7`; no additional U-Net implementation was available to port in that
interval. Main was not modified.


## Final verification

The final CPU command passes **152 cases**, including all 60 required-values
cases and the 17 new scope/census cases. It also runs existing optimizer/adapter
initialization suites and actual clean-codec shared-worker/public training.
Changed backend Python compiles; real API/trainer imports and the tests finish
with CUDA initialization false. The initial broad run had 149 passes and one
legacy fixture failure: a successful adapter request named nonexistent `base`.
The fixture now uses an actual local MOSS package; the final full rerun passes.
No tolerance, validation rule or skip marker was relaxed.

The added frontend malformed-payload test initially had a bracket syntax error;
it was corrected and the complete contract command subsequently exits 0.
Contract tests run separately from `verify -- --build`; the isolated runner
confirms type-check/build independently and preserves its report/logs. No
serving `.next`, dependency installation, server lifecycle or GPU operation was
used.
The four ended fixture roots were checked as literal workspace tmp children, verified free of reparse points, and removed (about 2.8 GB). Logs, XML, isolated frontend report/build evidence and the receipt remain. No model deployment or user data was removed.

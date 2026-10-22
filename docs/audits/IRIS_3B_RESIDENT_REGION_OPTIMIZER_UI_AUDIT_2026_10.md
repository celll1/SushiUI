# Iris resident-region optimizer UI contract (2026-10-12)

The training memory footer previously described every Iris region recipe as
requiring a CPU-capable optimizer. That qualifier belongs to region Block Swap,
where mutable master weights and accumulated gradients reside on the host.
Resident regions instead require conventional accumulated backward and zero
optimizer groups; device compatibility belongs to the selected optimizer.

The footer now switches guidance on both region enablement and positive swap
count. The fused-group help likewise scopes CPU capability to region swap.
Canonical/legacy region flags, full-frame/foreign guidance and explicit recovery
buttons retain their behavior. The form does not change optimizer choices,
recipe values, API/defaults or capability tables.

## Evidence

Eight new CPU admission cases cover Full/LoRA × canonical/legacy region flags ×
AdamW8bit/AdamW8bit ringbuffer. Public requests, generated YAML, actual runner
checkpoint preflight and edit restoration preserve the selected optimizer,
blocks0/groups0, checkpointing=false and inactive H2D-only=true. The actual
memory validator permits these inactive swap flags when blocks0. This is
request/preflight admission, not GPU 8-bit optimizer updates or CPU support for
those optimizers. Existing runtime/device and optimizer-specific restrictions
still apply.

The served-default frontend contract executes the actual TSX conditional help
with swap0 and swap3. Resident region guidance has conventional accumulated
updates without a CPU-only qualifier; active swap guidance retains CPU-capable
ownership. Sixteen Node capability/recovery cases pass with zero skips.
Related repo-venv regression passes25 Python tests in21.89s: eight new admission
cases plus prior served contract, mutable-memory/fused rejection guards and
four real public conventional Control swap continuation cases. The only
warning is existing anyio assertion rewriting. Changed test compiles and real
API/training imports complete with CUDA-trigger stubs; CUDA stays uninitialized.

Static review covers method/arch/region/swap predicates, field types/defaults,
restored values, transport, recovery loading guards and existing error paths.
TS/TSX syntax parses. Owner build/type-check/browser and physical GPU optimizer
acceptance remain open. GPU occupancy was checked: owner main training process
is present and utilization is62%, so no additional physical GPU probe is run.
No server or owner run is stopped/restarted; main's checkout is unchanged.

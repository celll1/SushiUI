# Shared expanded-input partition execution

The owner authorized removing repeated DiT/CNN work for identical expanded
partition inputs, preserving global adapters and the objective, and comparing
the same run185 checkpoint at BS4/1024,1280,1536 before a pristine resume.
GPU comparison and production recovery remain pending.

## Contract

`core.training.partition.execution` groups exact input rectangles in stable
first-occurrence order and retains every original core index. Each audited
architecture supplies identical noisy state, conditioning, positions and
full-canvas context within one conditional or unconditional pass. Different
passes are never cached together. Active dropout, stochastic block routing,
random activations and stateful normalizations fall back to independent inputs.
Initialized distributed training also falls back so rank-dependent group counts
cannot alter collective ordering.
New architecture adapters must audit this context contract before using grouping.

Anima, Qwen2.1 and Ming training retain their native partition/global-adapter
forward even when an input box covers the full canvas. Each core keeps its
original area weight, guidance/cap, reconstruction loss and per-image exposure
statistics. Core losses sharing one forward are summed before one backward.
Non-leaf conditioning/reference graphs are retained until the last input group.
Anima's selected crop-decode core still decodes once with its original bounds;
that input group runs last to preserve the VAE residency ordering.

Plan geometry and logical region/token metrics remain unchanged. Additional
`*_partition_unique_inputs` and `*_partition_executed_input_tokens` metrics show
conditional input grouping; they exclude null-teacher passes and checkpoint
recomputation. Existing generic metric rendering accepts these scalar entries.
No API parameter, default, run setting, saved weight or optimizer format changes.
Generation partition execution is outside this training-only optimization.

## Verification boundary

CPU tests cover distinct/equal/nonconsecutive boxes; independent-vs-shared
linear core gradients in FP64; native Anima/global/LLM/condition gradients,
checkpointing, guidance, asymmetric halos, stitched debug and crop-decode.
Native Qwen/global and encoder-gradient controls also cover capped/uncapped
guidance. Ming coverage includes multi-frame weights, references and shared
conditioner graphs. Numerical identity is mathematical, not a guarantee of
bitwise BF16 gradient accumulation: combining upstream core gradients rounds at
different points from separate backwards.

Private real-checkpoint parity will compare prediction, loss and every gradient
before clipping. Predeclared BF16 acceptance is exact deterministic predictions,
loss difference below1e-6, identical gradient presence and global/whole-model
relative gradient L2 <=1%. Timing uses three warmups and ten full updates per
condition, FP32 masters/BF16 compute, Flash self-attention, the same token-grid24
mask and AdamW8bit/per-parameter clip8. Fresh identical optimizer initialization
is used per timing condition; probe updates never enter production. Resident
timing excludes TE/VAE/data/debug/sample/cache phases and is not end-to-end
production throughput. Peak allocated and reserved memory are reported separately.

One supervisor owns normal stop, hash-verified checkpoint/optimizer/state backup,
all serial GPU children and one unchanged-config resume. No server restart is
needed: the fresh training subprocess imports the new execution code. A resume
receipt alone is not acceptance; require new finite progress beyond the saved
step and named optimizer restoration. Run184 remains stopped and untouched.
Only code/tests/text enter Git; private checkpoint and benchmark evidence stay
ignored and inventory-accounted. No deletion is authorized by this task.

CPU regression:178 passed,65 deselected (focused partition/guidance selection,
CUDA cases excluded), in a process with CUDA initialization stubbed. The new
Ming learned-padding fixture initially used uninitialized native padding tokens;
initializing them as existing native tests do removes that fixture failure
without relaxing gradient tolerances. An earlier broad unprivileged run hit an
unrelated Qwen checkpoint-export access denial; both export conditions and the
two final crop/RNG cases pass with required execution permission (4 tests).
Final syntax and real imports pass without initializing CUDA. Native GPU comparison remains a separate,
unstubbed process and has not yet run.

The final distributed-admission/crop/RNG subset passes29 tests. The normal-stop
POST exceeded the client's60-second response deadline, but the single request
did stop production at7681 and saved checkpoint, optimizer and training state.
Read-only stopped/idle status and the final save log confirm completion; no
second stop is sent. The recovery supervisor continues source protection and
the previously authorized comparison from that stopped state.

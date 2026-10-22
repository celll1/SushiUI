# MOSS floating-base DoRA acceptance — 2026-10-17

MOSS supports (`adapter_algorithm=lora`, `weight_decompose=true`) for training
and generation through the shared DoRA layer. The generation/training pair tables
remain authoritative. DoHa/DoKr are closed. DoRA factors and magnitudes retain their
saved precision, including FP32 masters over FP16/BF16 floating bases.

## Boundary and implementation

| Surface | Verified behavior | Boundary |
| --- | --- | --- |
| Ownership | DiT and caption-bridge targets, component LR, trained magnitude and low-rank factors | Frozen base direction/norm; no Qwen encoder training |
| Training base | Floating native or equipped Full checkpoint; public request/YAML/direct trainer share preflight | Packed artifacts rejected by headers before component loading; no implicit source materialization |
| Generation | Four operations, native/gated/parent/parent-hybrid grids, Control/CFG/SLG, strengths/step ranges and mixed family stacks | Shared layer check rejects decomposed branches on quantized target layers before prompt encoding/mutation |
| Structures | Preservation gates and learned hybrid payload save/reload/resume; inherited parent IO | Structural ownership and strength constraints unchanged |
| Alternate codec | Trains an adapter on an equipped floating VAE-swap checkpoint and reloads it for generation | Tiny CPU acceptance; not official-weight codec quality or a separate mixed-codec optimizer-resume gate |
| Continuation | Native/parent ordinary and MNT2/GAS4, optimizer/LR, RNG and pending gradients | Saved target scope and magnitude shapes must match |
| Mutable transfer | Native/parent-hybrid DoRA factors and magnitudes, previews and optimizer continuation | Existing checkpointing/fused-backward/GAS1 and structural replay restrictions |
| API/UI | POST/GET/PUT/YAML preserve decomposition; served axis controls checkbox; floating-base hint | Extended variants require method=lora; Full/ReLoRA/Control reject them |

A floating Full training output can supply the base. A generation file that only
targets floating layers is judged per target by the shared layer check; the
training preflight conservatively refuses a packed base artifact. This does not
claim DoRA on ConvRot target directions/norms. No original floating model files
were downloaded or retained during this work.

## Resume integrity repair

Negative tests found that ordinary adapter tensors, including `dora_scale`, could
contain NaN while structural payloads already had a finite-value check. The shared
LoRA checkpoint reader now checks every tensor before preparing any copies and
checks the converted tensor for overflow. It still validates target scope/shapes
and applies prepared slices atomically. Tests reject ordinary-LoRA downgrade,
missing/wrong-shaped/NaN/Inf magnitudes, NaN factors and FP32-to-FP16 overflow with
all live factors/magnitudes unchanged. Valid integer alpha constants retain their
existing conversion behavior.

The common MOSS comparison fixture now rebuilds an identical frozen base inside
an isolated RNG context: DoRA depends on that base, unlike an additive delta.
The shared algebra gate accepts the existing MiniMaxH3 LoRA subclass as its inner
ordinary branch. No architecture-local DoRA formula was introduced.

## Evidence

| Scope | Result | Evidence |
| --- | --- | --- |
| MOSS/shared U-Net/adapter/API CPU regression | 1,383 passed, 63 skipped, 6 subtests passed; 246.92 seconds | CPU receipt（非公開証跡） |
| Final checkpoint-reader change: DoRA, ordinary MOSS continuation and shared adapter matrix | 284 passed, 4 CUDA skipped; 30.60 seconds | Same receipt |
| Final packed-base/public-contract/atomic-error tests | 12 passed; 3.27 seconds | Same receipt |
| Additional catalog and mixed-family strength/step/unload | 1 passed; 0.47 seconds | Same receipt |
| Inherited floating swapped-codec train/generate | 1 passed; 1.52 seconds | Same receipt |
| Actual tiny CUDA floating-base matrix | 22 passed | matrix（非公開証跡） |
| Mutable CUDA continuation after finite/overflow repair | 2 passed (repeated subset) | final resume（非公開証跡） |
| Official SFT source materialized in memory, 263 DoRA targets, two synthetic updates | Frozen base hash identical; restored predictions bitwise equal; 21.656 seconds; peak allocated 14,314,961,408 bytes | official-size probe（非公開証跡） |
| Frontend helpers/restoration/result paths | 17 passed; eleven syntax transpiles | Owner semantic typecheck/build pending |

The official-size probe materializes 262 ConvRot layers on CPU to BF16 before GPU
staging, matching the existing Full materialization path. It writes only the
adapter and receipt. Synthetic five-token conditioning and a 32px packed grid,
rank4/LR0.01/two updates stress numerical reload; they do not prove dataset
convergence, Qwen conditioning quality, optimizer continuation on official weights
or image quality. The observed memory/time exclude model loading/materialization.

CPU compilation and real imports stub CUDA initialization and assert it remains
uninitialized. CUDA runs are separate and check owner training/generation idle
before/after; no server was started or restarted. The full CPU regression predates
the final finite/overflow reader guard; the final affected-path matrix and actual
CUDA resume tests cover that repair. Counts across rows overlap.

# Iris First Block Cache CPU implementation audit

Date: 2026-10-11. Base `272012dd`; isolated `codex/iris-3b` worktree.
Main remains `7d24f293`; owner run 176 is still active. No GPU was allocated.

| Surface | Implemented and bounded CPU verification | Remaining acceptance |
|---|---|---|
| Public feature | Served FBCache capability reaches all four existing image-panel controls | Live worktree HTTP and owner browser/build |
| Native trunk | First-block visual indicator, per-group guard, cached image/text residual; later block bodies skipped | Official 3B quality/speed |
| Residual/hybrid | Full-resolution rewired trunk residual cached after real first block; pixel stream stays live | Official rewired CUDA workload |
| Quantization | Actual INT8/ConvRot/E4M3/E5M2 native trunks plus INT8 rewired trunks generate and repeat; checkpoint bytes preserved | Official-weight CUDA |
| Solver branches | CFG geometry, NAG activity and Heun phase have independent histories | Larger batch and guidance combinations |
| LoRA windows | Activation transitions reset cache and real warmup | Larger stacks and global adapters |
| Tail | Final predictor and final Heun corrector recompute trunk | Longer numerical trajectories |
| Known pixels | Inpaint/outpaint source pixels preserved; zero-strength img2img unchanged | Owner image workflows |
| Lifecycle | Temporary native hooks/forwards and active frame restored after errors/cancel; next generation repeats | Owner cancellation UI |
| Guarded cases | Spectrum, ControlNet, training, mutable offload and untracked conditioning use actual passes with warnings | Future safe acceleration of those combinations |
| Numerical oracle | Independent two-stream additive blocks reconstruct the full cached residual | Official-weight quality comparison |
| Threshold zero | Exact no-op | No remaining gate for this bounded CPU result |

Fewer tiny-model block evaluations do not prove GPU speed or image quality.
The test threshold of 1e6 intentionally forces cache hits to exercise the
mechanism and is not the API default or a quality recommendation. API defaults
remain in param_defaults.py. Pixel heads and the final trunk evaluations stay
live even with this threshold.

Initial focused run: 17 passed and 10 fixture failures. The fixture tried to
find qkv in a GQA single-stream block, which instead has separate projections.
Counting its real attn_proj fixed the observer without production changes.
The next focused run passed **84 cases**, 12.41 seconds, including Spectrum
and the actual seven-case Node frontend contract. A subsequent tail refinement
accounts for Heun having one fewer corrector evaluation than predictor steps.

Final wide regression: **256 passed**, 142.08 seconds, including residual/
hybrid rewiring, global-summary training, runtime quantization and training
previews. The two warnings are existing pytest import rewriting and CPU pin
memory notices, not failing assertions.

Final packed boundary: **39 passed**, 6.74 seconds, including native INT8,
ConvRot, E4M3 and E5M2 cache-hit effects, exact stored tensor bytes and repeat
outputs. After the final guard-message correction, all 39 cases passed again
in 6.46 seconds. With Spectrum active the message correctly says Spectrum
remains active instead of promising only actual model passes.

Changed backend files compiled and imported; OpenAPI parsed. CUDA remained
uninitialized. The 385-option training census is regenerated and synchronized:
only the static reference candidates for total_steps changed; review categories,
counts, defaults and evaluation text are unchanged. The new candidate is a
generation cache argument and is not additional training acceptance evidence.

Frontend static review and the seven-case Node contract verify served
capability visibility in all four panels, central parameters, existing state
transfer and generation/cancellation/error paths. Owner browser/build/type-check,
live worktree HTTP and official-weight GPU quality/speed remain pending.

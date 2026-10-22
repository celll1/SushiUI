# Iris Qwen3-VL generation runtime FP8 CPU audit

Date: 2026-10-11. Base: `3435e1ab`; isolated `codex/iris-3b` worktree.
Main remains `7d24f293`; no new U-net integration delta was found.

## Implementation table

| Surface | Implemented and verified scope | Remaining acceptance |
|---|---|---|
| Public selection | E4M3/E5M2 declared by served supported-values; invalid text formats refused before conversion | Live worktree HTTP and owner UI |
| CPU packing | Native per-row FP8 Linear packing; embeddings/norms remain floating; decoder avoids DiT timestep override | Official-weight peak RAM/time |
| Lifetime | One conversion per decoder load; same format reused; None retains format and warns; changing format requires reload | Owner reload workflow |
| Qwen encoding | Actual local two-layer Qwen3-VL hidden-layer conditioning, finite output and bounded relative changes | Official 4B encoder quality and CUDA |
| Cache | Warm floating prompt cache refreshed after packing; packed format in identity; adapters bypass cache | Larger prompt workload |
| Image operations | Actual native txt2img, img2img, inpaint; shared outpaint canvas and preserved input pixels | Official-weight image quality |
| Both components | DiT INT8/E4M3 combined with either decoder FP8 format | Official-weight combined memory |
| Text LoRA | Actual saved text adapter applied to packed Qwen v_proj, changes generated pixels; teardown restores original packed slots and repeat output | Other text adapter algebras with packed decoder |
| Failure/cancel | Progress cancellation, nonfinite norm and failure after five publications retain source bytes, parameter identity and RNG | Owner cancel workflow |
| Execution | Decoder FP8 pinned to dequantization independently of transformer GEMM | CUDA numerical/performance acceptance |
| Frontend | Dedicated served-capability selector in all four image panels, None serialization and text-only persistence notice | Owner build/type-check/browser |

Conversion is atomic per component, not across two components. If decoder
conversion succeeds and later DiT conversion or sampling fails, the packed
decoder remains installed. Reload original weights to restore precision.
The staged converter temporarily retains both floating and packed weights.
This audit does not claim text-decoder packed artifact export or training.

## Evidence

Initial 78-case run: 67 passed, 11 failed. Nine failures were caused by
changing the existing DiT phase label; that label was restored. The two
LoRA fixtures applied successfully but their small q_proj effect was lost
when converting pixels to uint8. Using a stronger v_proj fixture proved
both changed generated pixels and exact teardown/repeat output.
The next run passed 116 cases, including original decoder override and
text adapter suites. No failing case was skipped.

Final wide acceptance: **182 passed**, 48.29 seconds, including native packed
DiT generation/training regression, decoder override, actual text adapters and
the six-case frontend Node contract. Final dedicated decoder verification:
**27 passed**, 3.82 seconds, including BF16 and FP16 compute for both formats.
All changed backend files compile and import; OpenAPI parses. CUDA remained
uninitialized. Static frontend review covers capability-dependent visibility,
None serialization, main-panel state transfer, persistence notices and all four
image operation paths. The training option census remains synchronized.
Backend compilation and real imports use the repo venv with the documented
CUDA initialization stubs. These CPU receipts do not prove official-weight
GPU acceptance. Main owner frontend build/type-check are not run by agents.

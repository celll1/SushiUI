# Iris-3B actual-weight GPU generation receipt

Date: 2026-10-10. Implementation: `94af3058` on `codex/iris-3b`.
Machine-readable evidence: receipt（非公開証跡）.

## Scope and result

A separate venv process loaded the actual pinned Iris release and local
Qwen3-VL-4B-Instruct through `load_components`, then called the production
`Iris3BMixin._generate_txt2img_iris_3b`. Both native/BF16 and INT8 ConvRot
completed 1024×1024, 100-step DPM++ with CFG 3, seed 14 and native shared
attention. The prompt was “a red fox sleeping in fresh snow, golden hour”.
Both inspected images show that subject and a coherent composition. All expected
progress callbacks arrived. This is a basic generation receipt for one prompt;
other samplers/operations, advanced controls, training and hybrid quality remain
separate acceptance work.

| Artifact | Size / steps | Load seconds | Generation seconds | Peak allocated GiB | Peak reserved GiB |
|---|---|---:|---:|---:|---:|
| native_256 | 256 / 4 | 21.14 | 6.34 | 7.666 | 7.684 |
| convrot_256 | 256 / 4 | 9.33 | 5.67 | 7.666 | 7.684 |
| native_1024 | 1024 / 100 | 10.77 | 86.47 | 7.666 | 8.348 |
| convrot_1024 | 1024 / 100 | 8.58 | 130.89 | 7.666 | 7.684 |

Generation time includes positive/null text encoding, GPU staging, denoising and
CPU cleanup. Load time excludes initial API-stack import. TE memory dominates
the allocated peaks, so the table does not measure model-only memory savings.
The ConvRot 100-step case took longer on this run; no speedup is claimed.
This is a shared workstation, with other GPU processes not excluded; idle REST
status does not prove exclusive GPU access. Timings are receipts, not a controlled
performance comparison.
GPU: RTX 6000 Ada; Torch 2.10.0+cu130 / CUDA 13.0. Native parameters were
loaded as BF16; this does not compare FP32-weight/autocast inference.

The 1024px PNGs differ by mean absolute 1.239121
and maximum 116 RGB levels (0..255),
with PSNR 41.846 dB. These pixel metrics for one prompt/seed
are not perceptual quality scores, numerical bit equality or broad adapter parity.
The 256px/four-step smoke images show severe grid artifacts and must not be used
as quality acceptance. Finite preview checks occur after the pipeline's clamp.

## Reproduction and isolation

Use the repo venv with `tools/probe_iris_3b_gpu.py --checkpoint <local Iris
package or converted artifact> --output <receipt directory> --steps 100 --size 1024`.
The tool requires an idle owner's backend at port 8000, reads its generation and
training status before/after, and performs no HTTP mutations. It uses offline
local weights and leaves the owner's selected model and servers untouched.
The process releases GPU model/TE weights in the pipeline's finally block; each
run exited normally; all four probe PIDs were absent afterward. Device-wide
memory was 1,945 MiB before and 7,592 MiB after, with other Python processes
visible. A return to the global baseline cannot be established from this run;
per-process allocation/reservation after pipeline cleanup is in the receipt.
Full local receipts and PNGs are under `local/verification/iris_gpu_*`; image
SHA256 identities are preserved in the tracked receipt.

## License

The [official Iris model card](https://huggingface.co/speridlabs/iris-3b),
[code LICENSE](https://github.com/speridlabs/iris-3b/blob/a8d15239dea469aba042cfa56ca3bb4e450d5ebc/LICENSE)
and [Qwen model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
confirm Apache-2.0. Original LICENSE/NOTICE and conversion provenance remain
with the local artifacts. No additional release-specific usage restriction was
found in these inspected sources.

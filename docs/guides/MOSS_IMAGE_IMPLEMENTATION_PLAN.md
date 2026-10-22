# MOSS-Image integration plan

Date: 2026-10-17. Branch: `codex/moss-image`, based on committed main
`d97dd767`. The owner's uncommitted Anima/U-Net changes are excluded.

## Pinned upstream inputs

| Input | Revision | License |
|---|---|---|
| OpenMOSS/MOSS-Image code | `c1355e6b1986dfe8fba3c0455783a05899212342` | Apache-2.0 |
| OpenMOSS-Team/MOSS-Image-Base | `1ceede80badddd6a7812069619edaa5633587192` | Apache-2.0 |
| OpenMOSS-Team/MOSS-Image-SFT | `fc5de0d56fc910cbca6f6625a70f5f582b26deb1` | Apache-2.0 |

Sources: [code](https://github.com/OpenMOSS/MOSS-Image),
[Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base),
[SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT).
Model cards and LICENSE text must be retained with provenance.
Remote code is inspected and vendored; no runtime trust_remote_code download.

## Architecture and feasibility

The released dense transformer has 42 joint blocks, width 3072, 24 heads,
FFN width 8192, two text refinement blocks, shared timestep modulation,
4-axis centered RoPE and SiTU gates. It predicts flow velocity on 128-channel
packed FLUX.2 latents at image stride 16. The external VAE has 32 latent
channels, 8x spatial downsampling and 2x2 packing with batch-normalization
statistics. Qwen3.5 supplies its final 4096-wide hidden state; official prompt
formatting enables thinking and individual unpadded forwards, capped at 4096
tokens. These contracts differ from existing Qwen-Image/FLUX pipelines.

Official Euler uses a shifted nearest-training-grid schedule, FP32 initial
noise/CFG/integration and default negative-branch skip at block 22.
Recommended settings (not yet API defaults): 50 steps, CFG 3, shift 5.
The installed venv has torch 2.10, diffusers 0.38 and transformers 5.17,
including Qwen3_5Model and AutoencoderKLFlux2; no global upgrade is planned.

## Implementation and acceptance sequence

| Phase | Work | Required evidence |
|---|---|---|
| P0 | Commit pinned design/plan in dedicated worktree | Clean separate branch; main unchanged |
| P1 | Vendor native model/scheduler, strict config/signature/weights | Tiny actual forward/backward, mask/skip/RoPE, reference and schedule comparison |
| P2 | Stream-download and INT8 ConvRot conversion for Base and SFT | Per-shard pinned size/SHA, valid markers, strict reload, quantization error; temporary originals removed only after verified replacement |
| P3 | Shared local TE/tokenizer/VAE resolution and quantized load | Shared HF LFS identities verified before dedup; no dangling paths, unpadded encoding and latent normalization roundtrip |
| P4 | Generation loader/backend/API/metadata/frontend | txt2img/img2img/inpaint/outpaint, sampler/CFG/SLG/seed/batch, previews/cancel, layout JSON preserved, metadata replay |
| P5 | Full/LoRA/ReLoRA/Control training through shared spine | Actual updates, frozen packed bytes, save/reload, optimizer/RNG/batch-cursor resume, adapters via both capability tables |
| P6 | Evaluate every central default/API/UI training field | Complete per-field implementation table with consumer/test/refusal/nonapplicability; implement feasible options rather than silently ignoring |
| P7 | Advanced memory/topology/auxiliaries and frontend | Checkpoint/offload/swap/precision/REPA/crop/TREAD/folding/partition/U-Net contracts; static UI state/default/error/cancel review |
| P8 | Official-weight bounded acceptance and final report | Both variants generate; training/resume artifacts; measured VRAM/time scoped to recipe; owner frontend build/type-check separately recorded |

No stage is accepted by table presence alone. Capability declarations open only
after their path is exercised. Shared optimizers/schedulers/datasets/EMA and
adapter algebra stay in existing architecture-neutral subsystems.
Main's newer uncommitted token-lift work can be reviewed read-only and merged
once committed; do not copy an unstable working tree into this branch.

## Storage and conversion contract

Requested deployment root is the owner's model directory `moss-image`.
Keep Base/SFT packed DiTs separately and shared components once where identities
match. The two published DiTs each contain 10,164,664,216 source bytes.
The TE contains 16,785,478,992 source bytes; VAE 249,521,372 bytes.
Available model-volume space at planning was about 88.6 GB.
Download one original shard into task-owned staging, verify pinned digest,
quantize eligible Linear weights using FP32 rotation, then publish verified
packed shards atomically. Do not create a persistent Hub cache copy.
Embeddings/norms and unsupported widths remain floating components, not a
second original checkpoint. TE ConvRot eligibility must follow actual module
types, including Qwen3.5's hybrid attention; no matrix-shape guessing.
On failure retain only diagnosed staging needed for recovery, never delete
pre-existing owner files. Record provenance/licenses/config and audit alongside
final artifacts. No disk-saving deletion precedes replacement verification.


## 2026-10-17 public-training continuation

Main's committed U-Net/source-grid changes through823d2104 were merged on the
isolated branch (38acb2ee); main was not edited. Native LoRA/Full APIs, token
budget, CFG-null/guidance loss, scheduled previews, residual U-Net and gate
artifacts are connected. FP32 ReLoRA exports cumulative factors; packed bases
and post-merge continuation are refused. Official SFT U-Net training and reloaded
1024px generation pass GPU integration probes. Control remains a documented
native implementation gap, not an enabled SD fallback. See the current design
table, public-training audit and404-key/444-row option census for exact scope.

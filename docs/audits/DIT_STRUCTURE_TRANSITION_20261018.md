# DiT transition audit — 2026-10-18

## Real checkpoint experiment

Source: run 184's backed-up `step_102624.safetensors` and named AdamW8bit
optimizer sidecar. The archived latent refiner is explicitly detached in every
cell. No live-run weights or backup files are changed by this probe.

Artifacts: `outputs/audits/dit_transition_20261018/matrix.png`, `report.json`,
full-size PNGs and FP32 latent tensors. `initial_matrix.png` and
`continuation_matrix.png` provide larger four-/three-column views. Reproduction:
`examples/dit_structure_transition_probe.py` (opt-in `--execute`).

Every cell uses Anima's 28 native blocks, D=2048 and patch 2, Qwen2.1 VAE
64ch/16x with native per-channel normalized diffusion latents
`[1,64,1,56,92]`, 1472×896 pixels, FP32 weights/state/CFG/Euler and full FP32 VAE
decode, BF16 DiT autocast, SDPA, Euler 40, CFG 3.5, shift 3. Each row uses
identical CPU-generated FP32 noise. Portrait seed 611809507; landscape seed
918273645. Generated pixels are saved losslessly before computing metrics.

| Column | Architecture structure | Per-block N |
|---|---|---|
| A | Source low-N flat ssDiT | 1288 × 28 |
| B | ND-preserving flat ssDiT | 5152 × 28 |
| C | ND-preserving U-Net + initialized SDXL-like spatial/skip modules | 5152 × 2, 1288 × 24, 5152 × 2 |
| D | C flattened immediately, before any updates | 1288 × 28 |
| E | C after 8 full-parameter updates | Same as C |
| F | E flattened, retaining updated DiT and optimizer moments | 1288 × 28 |
| G | F after 8 additional full-parameter updates | 1288 × 28 |

Short training uses four real captioned dataset images, center-fitted 512×512,
their VAE latents/text conditions, fresh noise and flow-matching targets.
The model receives only x_t, time and text conditioning. AdamW8bit retains the
source moments, LR 7.5e-7 (latent IO ×10; LLM adapter 2e-7), global clip 1.
This isolated probe does not reproduce the live run's full batch plan or
per-parameter clip history. It verifies continuation mechanics, not convergence
or a quality gain from sixteen updates on four images.

| Comparison | Portrait latent MSE | Portrait RGB PSNR / SSIM | Landscape latent MSE | Landscape RGB PSNR / SSIM |
|---|---:|---:|---:|---:|
| A → B, enlarged flat at initialization | 0.000650108 | 44.45 dB / 0.995512 | 0.000203457 | 46.99 dB / 0.998094 |
| A → C, U-Net + SDXL-like at initialization | 0.000728210 | 43.63 dB / 0.995378 | 0.000222205 | 46.77 dB / 0.998066 |
| A → D, immediate round trip | **0** | **∞ / 1.000000** | **0** | **∞ / 1.000000** |
| C → E, 8 updates in U-Net | 0.0341760 | 28.38 dB / 0.952522 | 0.0318446 | 28.23 dB / 0.957235 |
| E → F, flatten learned branches | 0.00317308 | 37.31 dB / 0.989631 | 0.000113941 | 49.42 dB / 0.998275 |
| F → G, 8 more updates in flat ssDiT | 0.0492852 | 25.23 dB / 0.923307 | 0.0475106 | 23.85 dB / 0.952669 |

A and D are bit-identical in both latent and decoded RGB. B/C preserve the
composition and details with small BF16 numerical differences. The learned
branch removal has a measurable difference, larger for the portrait in these
two samples. Changes after further training are expected weight updates and
must not be attributed solely to the converter. Eight updates do not establish
lossless flattening after long training.

The source has 696 active optimizer parameter records, 691 with moments and
five unused global-adapter tensors without moments. Adding the lifted hybrid
layout adds 60 structural tensors; all 691 existing moments restore. Flattening
removes 60 structural records, restores all 691 common moments, and adds no new
parameter records. Maximum allocated GPU memory during this experiment was
21,193,831,424 bytes (19.74 GiB).

## Verification and operation

Targeted tests cover FP32/BF16 output round trips, source-stride persistence,
strict checkpoint reload with rebound codec identities, named moment and step
retention with reordered parameters, bit-exact next AdamW updates, new/missing
EMA shadows, optimizer-boundary refusals and explicit opt-in. Native port
round trips cover all 13 registered rewiring architectures, including Qwen,
Ming and packed H3. Full official-weight GPU generation is measured for Anima
only; CPU port coverage is not an official-weight acceptance claim for others.

The existing noise-leak, parent-grid, token-lift, rewiring-training, fused-group,
local-refiner and optimizer algorithm/residency suites are included in regression
verification: **265 tests and 8 subtests passed**, including real small aligned
video/audio forward paths. All **18 changed/new Python files** passed py_compile;
**16 backend modules** passed real imports with CUDA initialization stubbed and
confirmed uninitialized. OpenAPI parsed and its transition default matches the
SSOT. Live API defaults and run-parameter restoration both returned false for
the explicitly disabled production-run transition. API/default/YAML and frontend types, saved parameters,
resume-source selection, cancellation and error paths are reviewed statically.
Frontend build/type-check remains owner-run.

The follow-up frontend audit found that `vae_swap_token_policy` was absent from
the form's shared submit/restore list, and its selector was hidden without a new
VAE source. Both are corrected: the topology editor exposes the selector during
explicit conversion, including already-swapped resumes. Validation is keyed to
the selected resume model. Real parameter/preset functions and React static
rendering passed 88 assertions covering both policies, residual/hybrid and null
flatten specs, false/unset values, legacy preset spellings and full-parameter
visibility. This does not replace owner-run browser/build/type-check acceptance.

The owner subsequently delegates type-check/build execution to agents. The
[frontend verification audit](FRONTEND_VERIFICATION_20261018.md) records an actual
run and subsequent repair. Initially, bundle compilation succeeded while the
complete build and standalone type-check failed on existing errors; comparison
to the pre-transition revision found no added diagnostics. The follow-up source
repair clears those errors, and type-checking and the complete build now pass.

Run 184 was normally stopped at step **122587**, which saved weights, optimizer
and training state. The resume pointer was updated to that checkpoint; token
policy remains `target_native`, topology inheritance remains flat, refiner stays
off, LR stays 7.5e-7 and structure transition is explicitly false. Its production
training is resumed separately from the isolated probe.

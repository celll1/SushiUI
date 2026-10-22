# MOSS calibrated-codec crop and mixed-objective acceptance

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `6ba23c68`.

This milestone closes selected previously unaccepted combinations of inherited calibrated VAE swaps, epoch crops, resolution curriculum and REPA. Existing production paths passed the new integration checks; no production behavior, API fields or defaults changed. The shared crop fixture now checks actual codec geometry and final named pending gradients as well as weights and optimizer moments.

| Surface | CPU evidence | Boundary |
|---|---|---|
| Inherited codecs | Prepare a real calibrated Full checkpoint, reload its bundled AutoencoderKL and train all four methods | Tiny synthetic native topology with 1 channel / spatial factor 2; parent-hybrid topology with 3 channels / spatial factor 16; floating FP32 sources |
| Crop + curriculum + REPA | Eight method/topology cases; observe actual cropped VAE inputs, normal/warmup grids, and exact replayed latents | Full, LoRA, FP32 ReLoRA and native Control; MNT2 / accumulation3; live Qwen |
| Teacher targets | Independently reconstruct original RGB crop, Lanczos bucket resize and Bicubic teacher resize; bit-exact target pixels, including replay | Deterministic synthetic frozen six-channel teacher at fixed resolution; actual shared pixel path/projector/loss, not pretrained SigLIP2 quality acceptance |
| Frozen and trainable state | VAE state remains bit-identical and frozen; teacher state unchanged; projector updates; final model/projector, optimizer groups/moments and pending named gradients match continuation within 1e-6 | Selected pre-switch and post-switch checkpoints; ReLoRA post-merge reset included |
| Mixed losses | Four actual REPA + MSE crop-decode runs: Full native, ReLoRA parent-hybrid, outpaint Control parent-hybrid, priority LoRA parent-hybrid | Require crop-decode loss and gradient-ratio metrics from both original and restored training; other decode metrics remain outside this combined matrix |
| Artifact generation | Twelve trained artifacts drive actual CPU generation; reload Full or attach LoRA/ReLoRA/Control to the calibrated base | Assert 128x128 output, actual raw channels, spatial factor, packed channels, pixel stride and codec identity hash |
| Public API | Four ASGI create/edit/params/YAML/preflight cases combine inherited codec, crop, curriculum, REPA, MSE and priority | Full/LoRA/ReLoRA/Control; actual DB/request wiring; no live server or training launch through HTTP |
| Existing crops | Strengthened existing crop regression checks final pending named gradients and codec-derived geometry | Ordinary native and packed parent-hybrid fixtures retain their existing scope |

Validation suites overlap and must not be added as a unique case count:

- 89 passed: mixed codec objectives and existing epoch-crop regression.
- 136 passed, 18 skipped: codec objectives with artifact generation, VAE swap, REPA and crop-decode regression. The skips are CUDA-only cases.
- 16 passed: final complete new module, including the four combined public API cases.

The final module differs from its accepted run only by removing an unused import. Explicit py_compile and real API/trainer/test-module imports run after that cleanup with CUDA initialization false. API defaults equal HEAD and all 15 crop/curriculum OpenAPI defaults match. Frontend static review confirms the existing request types carry the reused fields; no UI source changed. Owner build/type-check and mounted UI verification remain pending.

This is CPU numerical/lifecycle acceptance using tiny real production model/codec/optimizer paths. It does not establish official-weight image quality, GPU memory/speed/transfers, mixed precision, packed calibrated sources, arbitrary codecs, real pretrained teachers, every auxiliary metric or every option cross-product. Online crop injection and curriculum dataset-rebase/schedule-extension remain separate work. Earlier crop/curriculum audits describe their historical acceptance cutoff; this audit supersedes only the selected codec/REPA/MSE cross-product gap. The full MOSS integration objective remains active.

The option census remains 406 top-level defaults / 446 rows, including 52 shared-unexhausted and eight pending/refused rows. Assessments now link to this bounded evidence. See the receipt（非公開証跡） for source and log hashes.

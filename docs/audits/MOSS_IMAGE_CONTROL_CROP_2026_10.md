# MOSS Control epoch crops

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `7e4d674f`.

The epoch crop plan now aligns MOSS Control conditioning with the actual VAE target. Previously Control explicitly refused crop augmentation because its paired conditions and outpaint path resized the entire source canvas. This follow-up removes that refusal after connecting each condition source to the original-image crop box.

| Surface | Implemented behavior | Evidence / remaining gate |
|---|---|---|
| Paired maps | Apply the target crop before resize; maps with another resolution use normalized original-canvas coordinates | Independent full-size and 2x reference pixel oracles; paired maps must describe the same canvas |
| CPU preprocessors | Crop/resize the source first, then run the selected detector on CPU under isolated RNG | Independent detector-input pixels and existing actual Canny regression |
| Condition cache | Crop policy, original dimensions and box join the existing source-content/dimensions/processor/seed key | Same crop reuses the PNG; a changed box at the same output size creates another entry |
| Outpaint | Build known-region pixels/mask on the same crop used by the target VAE | Independent conditioning tensor and raw-codec loss-map oracle |
| Actual training | Paired, auto on-the-fly, auto pre-generated and outpaint modes use native and packed parent-hybrid bodies | Live Qwen, MNT/gradient accumulation, epoch rollover, real Control updates and pending-gradient continuation |
| Continuation | Active Control crop binds `original-pixel-crop-v1` in the existing epoch-crop runtime recipe | Existing non-Control and disabled recipes are unchanged |
| UI / API | Crop is available for MOSS Control and outpaint guidance describes the aligned behavior | Existing request fields/defaults unchanged; OpenAPI updated; UI contracts and static review remain separate from owner build/browser acceptance |

Non-MOSS outpaint keeps its crop refusal. MOSS still requires resize bucket strategy, on-the-fly latents and fixed image datasets; priority, online injection and resolution-curriculum combinations remain future integration work. Arbitrarily misregistered paired images cannot be made aligned by resizing: both maps must describe the same source canvas.

Official-weight GPU quality/VRAM/speed, owner frontend build/browser checks, swapped-codec and REPA/auxiliary-loss crop cross-products remain unaccepted. The full MOSS parity objective remains active.

Final accepted counts, source hashes and log hashes are recorded in the CPU receipt（非公開証跡）. Exploratory logs are excluded from final acceptance.

Validation: **174 CPU regression cases passed** across crop/Control/preprocessor/outpaint/LR suites, followed by **8 Full/Control continuation-refusal cases** (four overlap the broad suite). **103 Node contracts passed**. Changed Python files passed explicit `-m py_compile` and real API/trainer/Control imports with CUDA initialization false; all API defaults are unchanged and all 12 crop OpenAPI defaults match the API source. Static UI review covered Control/outpaint selection, bucket requirements, crop availability, request fields and existing request error/cancellation paths. Owner build/browser acceptance is pending.

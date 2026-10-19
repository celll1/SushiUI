# MOSS native-sigma LMS

MOSS generation and training previews now expose LMS through the existing sampler registry. This is a native flow-coordinate port of the shared linear multistep algorithm; it does not route MOSS through epsilon/VP model preconditioning.

For the native path `x(s)=(1-s)x0+s*epsilon`, the Transformer velocity is `dx/ds=epsilon-x0`. LMS integrates the interpolation polynomial through the most recent velocities directly over the actual native sigma interval. It keeps at most four derivatives. A partial image-edit start begins with one observed derivative even when its index in the full schedule is larger. No velocity is reconstructed by subtracting a rounded clean estimate.

The implementation reuses installed diffusers LMS quadrature coefficients on CPU double sigma scalars while retaining FP32 latent/velocity arithmetic. Native uniform, snapped Karras and exponential schedules retain their prior endpoints and de-duplication. There is no VP input scaling, transformed infinite sigma at s=1, additional model evaluation or random draw. Every trajectory constructs fresh history; inherited schedule reset also discards it.

Generation's sampler endpoint and training's architecture-specific choices derive from the same registry. Existing model-independent training option rendering, restoration, unsupported-value display and API submission retain the new ID. No new API parameter or default is introduced. Preview images and generation receipts record `lms`, `MossLMSScheduler`, the actual grid and model-call count.

## Acceptance scope

Independent polynomial Lagrange integrals cover full and partial starts on all three grids. The reference uses the actual FP32 velocity values and a forward FP32 roundoff bound for multiplication/addition, rather than comparing against unrounded model outputs. Exponential-ODE convergence is compared against its analytic endpoint and Euler. Small direct velocities, history reset, protected pixels, deterministic trajectory replay and cancellation are exercised separately.

Actual parent-hybrid Full, LoRA, FP32 ReLoRA and Control training includes live Qwen, five-step previews, MNT2/GAS4 and continuation from a checkpoint containing pending gradients. Final model/Control/Qwen tensors and optimizer slots are compared. Full/LoRA/ReLoRA/Control public ASGI create/edit/YAML transport is checked. Final CPU acceptance is **452 passed, 29 CUDA-dependent skipped**, including 33 new dedicated cases and 74 passing LMS-specific cases across the expanded suite. The six files cover dedicated LMS, sampling, runtime, generation backend, guidance and NAG. Exact node IDs and source/log hashes are recorded in the receipt（非公開証跡）.

CPU transfer stand-ins exercise generation residency protocols, not physical CUDA DMA. The earlier six-sampler CUDA acceptance in `MOSS_IMAGE_SAMPLING_2026_10.md` does not establish LMS CUDA or image-quality acceptance. Official-weight LMS speed, VRAM, quality and physical GPU integration remain pending. Other sampler ports and reference conditioning remain separate work.

## Static and frontend verification

Seven changed/new Python files passed explicit `-m py_compile`; six production
modules imported with CUDA capability/init stubs, with CUDA uninitialized.
OpenAPI parsed, training choices matched the sampler registry and the SSOT
default file was unchanged. Node contracts passed 62 cases, including LMS
selection independent of the loaded inference model. The final isolated
frontend type-check and production build both exited 0. Browser interaction
was not run. No server lifecycle operation, GPU query or production model
mutation was performed.

Development failures are excluded from accepted counts. API/preview fixtures
initially supplied a Control-only image to other methods and checked sample
settings in the wrong worker section. The expanded generation matrix exposed
a shared CPU-transfer fixture rejecting valid `device=None`; its guard was
fixed. Quadrature was moved from FP32 to double sigma scalars; final numerical
checks use the independent reference and FP32 forward-roundoff bound above.

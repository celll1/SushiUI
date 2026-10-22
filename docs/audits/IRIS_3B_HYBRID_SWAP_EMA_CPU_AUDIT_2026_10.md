# Iris hybrid conventional Swap EMA CPU audit (2026-10-12)

Hybrid Full/LoRA and inherited Standard/LLLite conventional Block Swap now have
explicit EMA update/export/resume evidence with AdamW and Adafactor, region
disabled/enabled. This receipt verifies existing implementation; it changes no
production EMA algebra, trainer defaults, API fields or frontend behavior.

Eight Full/LoRA CPU cases use decay0.5, update_every2 and CPU FP32 shadows.
After step1 the counter is1 and shadows remain initialized. Step1 EMA state is
saved and resumed. At step2 the shadow equals0.25*initial+0.75*updated parameter
within the existing EMA bound. Dotted parameter names include hybrid spatial
weights, and no synthetic unnamed fields occur. Full EMA artifacts reload every
parameter exactly from the shadow and preserve topology. LoRA EMA artifacts
install against the original base and reproduce the shadow-backed model output;
parameter stash restoration is retained.

Eight public ConvRot Standard/LLLite cases run MNT2/GAS2 with REPA/crop/SNR/Energy,
six streamed blocks, AdamW/Adafactor, and region off/on. Continuous step4 is
compared to explicit step2 cross-directory resume→4. The shared snapshot now
includes EMA shadow and counter when EMA is enabled. Shadow, Control, projector,
optimizer and scheduler retain the existing floating3e-7 bound; RNG/non-floating
state and frozen base bytes are exact. Counter2 proves updates track the two
applied optimizer updates rather than four microsteps. Shadows are finite and
named. The step4 EMA Control artifact passes the architecture's header/semantic/
projector completeness check. This is not a claim that its EMA weights-only
artifact is an optimizer-continuation bundle.

Verification:19 tests pass (16 new combinations and3 preexisting EMA regressions),
repository-venv py_compile and real API/training imports with CUDA-init stubs;
CUDA stays uninitialized. Mutable CPU rings emulate CUDA admission/device
placement. The extended helper options leave old cases unchanged, and optional
EMA snapshot fields are absent when EMA is disabled.

Physical CUDA, BF16/FP16, official weights, non-ConvRot packed Control formats,
reference/Vision/text training, other schedules and owner UI/build remain pending.
Owner run176 remained active; main7d24f293 and existing cache were untouched.

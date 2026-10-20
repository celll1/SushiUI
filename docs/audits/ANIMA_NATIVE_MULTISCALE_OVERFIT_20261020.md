# Original Anima: native-grid and narrow-fine-path overfit controls

Status: source protected; actual GPU preflight passed and original28F1000-update
arm running. No overfit result or production recovery is claimed complete.

Owner requested28F/6F16C6F/2F24C2F and corresponding low-N DiT plus high-N CNN
controls, with stronger learning rates and the original28F memorization checked
first. The owner then explicitly stated adapter training was unnecessary.

The historical original-Anima trial generated only300-update images and lost
the unsaved later state during an external pause injection. It did not prove
fine-detail overfitting. This study uses cooperative boundary snapshots and
preserves raw states instead of selecting initialization as the final result.

## Source and scope

All six arms start from the same original pretrained Anima DiT and original
Qwen VAE16ch/stride8, without swap/bridge/R. Native normalized state is
`[1,16,1,128,128]` at1024square, patch2, D2048, F=N4096 and C=N1024. The image
source is the same previously audited general one-image teacher and fixed
caption, with a single Lanczos downscale and fixed posterior.

CNN controls use high-N width256 states: source28F becomes10F8C10F plus CNN8
at blocks10-17;6F16C6F adds CNN16 at6-21;2F24C2F adds CNN24 at2-25,0-based.
The latter two preserve their native grid schedules. Native DiT weights remain
inherited. CNN depths differ, so results are capacity comparisons rather than
fixed-cost causal estimates. U-Net uses common residual-delta avgpool/nearest
and adaptive skip; additional lightweight SDXL-like modules are not installed.

TE, LLM adapter and VAE are frozen. Only image DiT and new image paths train.
Each run asserts optimizer exclusion/absent LLM-adapter gradients and exact
conditioner state hashes before/after. The shared one-image probe defaults to
freezing the LLM adapter; `--train-llm-adapter` is retained solely for explicit
historical reproduction. Earlier original and swap controls did train this
adapter, which is a documented protocol difference.

Each primary run is1000 updates, BS1, fresh AdamW8bit, FP32 weights/BF16 compute,
nativeSDPA, TF32 off. BodyLR3e-5, fineLR9e-5,20-update warmup and cosine decay
to0.1peak. Per-parameter clip8/warmup20 followed by global norm1; all28 native
blocks checkpoint. Evaluation includes raw0/300/600/1000 pure T2I and separate
held-out-noise single-step denoising, before/after fixed VAE reconstructions,
full/face/clothing matrices, fine-path gradients/weight changes/child variation,
and native checkpoint reload. No dataset-wide initialization occurs in probes.

See `docs/decisions/ANIMA_NATIVE_MULTISCALE_OVERFIT_PROTOCOL.md` for exact seeds,
baseline-first visual review gate, provisional numeric criteria and limitations.
No teacher image, reconstruction, generation, crop, matrix, decodable latent,
weight, optimizer or inventory file belongs in Git.

## Verification and live state

Implementation78700b5fa. CPU30 combined checks plus one synthetic-render test
passed: all six true block-grid schedules, inherited source weights, fine-path
gradients and growth, frozen-conditioner optimizer exclusion/hash stability,
disjoint LR groups, native snapshot restoration and raw-update matrix labels.
Syntax and real imports passed without CUDA initialization. No frontend/API or
core runtime was changed, so there is no frontend build for this experiment.

The supervisor normally stopped production at148408, finite loss0.5607244372,
and hash-protected checkpoint/optimizer/state under its registered private
`production_source/`. Production params and sample configuration equal the
previous comparison's pre-stop snapshots. This also confirms that the previous
148151 production restart had progressed before the new authorized interruption.
The old startup monitor was paused and superseded, not reactivated.

One supervisor in exec session57460 owns preflight, first28F run, review gate,
the five remaining arms, consolidated matrices and pristine production restart.
Actual GPU preflight has completed three updates and reported exactly three
image parameter groups,1,956,405,248 trainable parameters, adapter0. Initial
sigma-wise evaluation matches the original-model prior control. The three-update
preflight completed successfully with the conditioner SHA256 identical before
and after: `0337ac043ace81e421172e70c72d9260a83d3f9d5ed4a96e094c7588e1a03726`.
The ordinary native reload prediction has MSE0 and max-absolute difference0.
Final weights share snapshot storage. Three update times were1.445/1.291/1.305s;
this short preflight is a wiring/freeze check, not an overfit or speed result.
The primary28F arm started from pristine original source after the preflight;
its updates do not inherit the preflight state.

Private evidence root `outputs/audits/native_multiscale_overfit_20261020` and
its production source were registered before creation. Snapshots500/1000 retain
weights/optimizer/RNG; the final weight name shares the final snapshot's physical
storage by hardlink. Capacity budget is approximately170GiB including controls,
preflight and production backup. Do not sum parent and child ledger entries.
All artifacts are retained pending review/recovery; nothing is approved for
deletion merely because a trial finishes.

The bounded follow-up `original-anima-multiscale-overfit-and-resume` is active
and app-view verified, with a bounded30-minute schedule near baseline completion.
It must inspect the first28F detail matrices before
authorizing already-requested remaining arms via the local review gate. Normal
unchanged training is quiet. After children exit, restore the original latest
production state once, verify new finite progress and named optimizer restore,
and stop the follow-up. Owner changes override all automatic continuation.

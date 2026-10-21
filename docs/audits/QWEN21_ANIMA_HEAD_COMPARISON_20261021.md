# Qwen2.1, Anima and swapped-Anima output heads

This is a source/checkpoint-header investigation, not a new GPU quality test.
Run184 stays stopped153785. No model, prediction mode, training configuration,
optimizer or server was changed.

The subsequent owner challenge confirmed an operational rollback to80ch in
run184, despite the earlier C_after64 requirement. See the commit/receipt-level
[regression audit](RUN184_NATIVE_CHANNEL_ROLLBACK_AUDIT_20261021.md). The old
artifact is an observed state, not an endorsed implementation of that requirement.

## Native Qwen-Image2.1

The released [transformer config](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/transformer/config.json)
declares64 input/output channels, patch1,32 blocks and32 attention heads of128
dimensions, giving D4096. For a1024-square image, the stride16 VAE has64x64
latent positions:4096 image tokens, excluding text/reference tokens.

The pinned local implementation is recorded in
`backend/core/models/qwen_image_21/vendor/UPSTREAM.md`; its final norm/projection
also agrees with the inspected public
[Diffusers implementation](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_qwenimage21.py).
The remote short-revision URL could not be fetched; this comparison uses the
local pinned code and actual installed Original checkpoint headers as authority.

The output path is:

```text
32 DiT blocks, hidden D4096
  -> LayerNorm without learned affine parameters
  -> multiply by 1+s(t), s(t)=Wnorm SiLU(time_embedding(t))
  -> bias-free Linear4096->64
  -> reshape spatial sequence to the native64ch latent grid
  -> flow scheduler -> native VAE decoder
```

`QwenImage21AdaLayerNormContinuous` has scale-only modulation, no additive
shift. Its timestep-modulation matrix is4096x4096 and `proj_out.weight` is
64x4096; both shapes were confirmed in the owner's Original artifact without
loading a model onto CUDA. Image target tokens use their actual timestep;
text/reference prefix tokens use the t0 modulation row. The output head itself
has no separate text projection: image hidden features already carry text
conditioning from the DiT blocks.

The native head predicts flow velocity, noise-minus-clean, rather than a clean
latent followed by an explicit1/sigma conversion. The pipeline keeps only target
image outputs and the training loss excludes the condition prefix. The64
channels are latent coordinates, not the hidden width inside the DiT. There
is no old16ch channel basis, codec-conversion convolution or output noise R in
this native path. The final pixel reconstruction belongs to the VAE decoder.

In SushiUI's Qwen full-parameter adapter, enabling DiT training enables the
whole transformer, including `norm_out` and `proj_out`; TE and `txt_in` have
their own controls. A post-hoc linear calibration is not a prerequisite of the
native model's architecture. This statement does not infer undocumented stages
of the upstream pretraining recipe.

## Native Anima

The native config and Original checkpoint agree on D2048,28 blocks, latent16ch,
stride8 and spatial patch2. A1024-square image has128x128 latent cells, grouped
into64x64 hidden tokens, again N4096. One token predicts four16ch cells:

```text
28 DiT blocks, hidden D2048
  -> LayerNorm without learned affine parameters
  -> multiply by 1+s(t), then add b(t)
  -> bias-free Linear2048->64 (=2x2x16)
  -> unpatchify to native16ch latent -> flow scheduler -> native VAE
```

`FinalLayer` uses scale AND shift, with local2048->256->4096 AdaLN modulation
plus the shared timestep-derived AdaLN contribution. The256 width must not be
mistaken for a strict256-dimensional bottleneck on all time-conditioning paths.
It is also not the separate Anima LLM/TE adapter. Actual saved head shapes are
`final_layer.linear.weight=[64,2048]` and local modulation weights
`[256,2048]`/`[4096,256]`. The output is native velocity; no codec bridge/R is
needed. Text conditioning reaches the head through the hidden features.

At1024 resolution, both native architectures allocate one hidden image token
per16x16 pixel region. Qwen predicts one stride16 VAE cell, whereas Anima
predicts2x2 stride8 cells. Equal output-vector lengths of64 therefore denote
different spatial/channel coordinates.

## Swapped Anima: keep three conditions distinct

| Condition,1024 square | Image-token grid, D | Existing final Linear | Output interpretation |
|---|---|---|---|
|Native Qwen2.1|4096,4096|4096->64|One native64ch cell, velocity|
|Native Anima|4096,2048|2048->64|Four native16ch cells, velocity|
|Target64 swap, flat patch2|1024,2048|2048->256|Four target64ch cells|
|Target64 swap, tested token lift|4096 fine,2048|2048->256|Select the appropriate64ch phase at each child|
|Actual run184153785|4096fine/1024coarse/4096fine,2048|2048->320|Select an80ch phase, then3x3 bridge80->64 and R|

The projection weights alone have262144 parameters for Qwen,131072 for native
Anima,524288 for target64 patch2, and655360 for run184. Counts exclude timestep
modulation, spatial corrections and body parameters. Output-row count alone
does not establish readout adequacy or a capacity limit.

The native-target policy is the default for NEW swaps
(`TRAINING_DEFAULTS.vae_swap_channel_policy=target`). Fresh spatial initialization
declares `target_channels_v1`, `output_prediction=sample_v1` and, when the noise
policy is present, `output_noise_disabled=True`. It folds maps into target-width
input/output projections and retains optional neighboring spatial head terms.
It does not keep a standalone16ch activation branch in its output coordinates.

Fresh R-free clean readout is specifically:

```text
post-AdaLN hidden z
  -> phase readout (W0 + sigma*Wt) z + optional neighboring spatial terms - bias
  -> predicted target64ch clean latent
  -> (x_t - predicted_clean)/sigma when the sampler requests velocity
```

`fresh_clean_io.fit_readout` fits features[z,sigma*z], updates BOTH W0 and Wt,
and zeros output halo/bias at fresh calibration. Output R is absent; an input
noise-dependent correction may still exist. Original Qwen2.1 does not use this
clean-head parameterization. The1/sigma conversion increases the velocity
effect of a given clean-prediction error near sigma0; sigma0 is refused for
ordinary inference. This is not the explanation for the preceding run184
calibration failure, since THAT experiment retained a velocity head.

Run184 was deliberately rolled back to an older checkpoint. Its current saved
params explicitly retain the legacy channel policy; the checkpoint declares
full80ch passthrough, estimated output residual R and a64x80x3x3 output bridge.
Header checks confirm `[320,2048]` final weights and `[64,80,3,3]` bridge weights.
It is not evidence of what the new default target64/clean path does.

The tested token lift retains four phase-specific output matrices. At each fine
location it selects one phase rather than averaging four predictions. Each
child can acquire its own features, but the readout still depends on that
location's phase within the former parent patch. Native Qwen instead shares
one64x4096 projection across all latent positions. Phase-specific readout is a
structural difference worth measuring, not proof of the observed artifacts.

## What the preceding calibration actually tested

The General64/12/16 experiment changed only run184's existing final linear
matrix. The AdaLN/time path, body, output bridge and R were fixed. Its residual
MLP control also consumed already-normalized/modulated features. It therefore
did not test adaptation of the whole output head, a native64 direct readout,
or the fresh clean head's independent Wt.

The earlier one-image success used the fresh64ch/R-free clean model and a
different training history. Its clean readout fit also has the extra sigma*z
features. Consequently the contrast with the run184 multi-image result cannot
isolate one-image memorization, linear-head capacity or body information loss.
The observed lack of a transferable fine-detail remedy is valid; a unique
causal explanation is not established.

For an unconstrained D2048->256 projection, full row rank256 is mathematically
possible. Reducing hidden coordinates to the required latent-vector size is
not by itself a proof of destructive loss of necessary information. Whether
the learned hidden features expose that information, whether the calibrated
matrix reads it robustly, and whether phase/bridge/time effects are suitable
are separate questions. Native Qwen's linear projection is a working native
design, not a guarantee that an Anima projection on different features works.

A subsequent controlled investigation should match prediction parameterization
and geometry before changing capacity. Candidate comparisons are the existing
linear-only fit versus adaptation of its AdaLN/time path, and a target64 native
velocity readout without the fixed output bridge/R, on the same checkpoint
features/splits. A shared per-cell readout versus the current phase-specific
one is another bounded control. No such new training or conversion was launched
in this investigation, and no native-Qwen weights can be copied meaningfully
into Anima's different hidden basis without a conversion/calibration step.

## Cleanup and dataset-artwork Git audit

Owner authorized the previously proposed9.070091GiB duplicate native checkpoint
copy to be deleted. Its exact path, size, SHA, completed native-reload acceptance
and preserved original/compact head were checked in a fresh dry run; only that
ordinary file was removed. The inventory now records it cleaned with0 remaining
bytes. Other evidence and production sources remain. Before-delete drive free
space was not sampled; the removed artifact's allocated bytes were measured.

Read-only Git inspection covered all local refs and reflog-reachable history:
74632 objects,29389 blobs and4531049523 bytes of blob payload. File signatures
were checked independently of extension, and data-image base64 URIs were
searched. Every blob is smaller than the8MiB preview ceiling, so all payloads
were covered. The current study's344 PNGs have no exact hash match in Git.

The seven recognized historical image blobs were actually viewed: six analytic
plots (one flow schedule plot and five RoPE plots) and an old Nuxt favicon.
No dataset artwork, teacher reconstruction or generation matrix was found.
No output/training probe paths or embedded image URI payloads were found, and
the index was empty. The pre-existing PiD null-caption NPY is a model-conditioning
asset, not a source image. This is an audit of available local Git history and
recognized image payloads, not a guarantee about deleted remote references or
arbitrarily encoded/unknown container formats.

The inspectable manifests and review copies remain ignored under local/;
no images, teacher data, matrices, model weights, dataset captions or inventory
are added to Git by this investigation. Only text findings are committed.
Run184 was independently confirmed stopped153785/training inactive afterward.

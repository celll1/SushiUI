# Iris public Full reference/Vision CPU audit (2026-10-11)

Full reference conditioning and optional dense Qwen Vision updates now pass
normal API admission, YAML generation, runner preflight and real shared training.
This supersedes the historical public-Full refusal in the reference encoder,
artifact, training, loading, resume, sampling and transport foundation audits.

## Public contract

- Only full_finetune admits use_reference_images and train_vision_encoder.
  Vision updates require references. Vision-only, Vision+decoder, all three
  components, and frozen-Vision/denoiser training are valid scopes.
- The local Qwen multimodal source owns processor, decoder and Vision. External
  vision_encoder_path, train_image_encoder and gradient_routing_ve remain refused.
  LoRA/ReLoRA/Control reference or Vision updates remain refused before loading.
- Auto token budget inherits immutable reference bundles; explicit mismatches
  refuse before tensor loads. Native/learned-decoder/reference sources use the
  production factory. Complete exports retain frozen conditioning companions.
- Ordered sample reference_image_paths condition previews. Singular
  reference_image_path remains diagnostic GT. Create/edit/live temp uploads are
  copied to run-owned assets; ordered missing uploads fail without YAML revision.
- Live status reports reference_images_supported from the actual Full run/model
  and YAML reference flag. The optional frontend property preserves older-server
  compatibility. No API defaults were introduced outside param_defaults.py.

## Evidence and fixes

The Full fixture now only constructs real tiny local Qwen/Iris packages, images,
and cache location. It does not replace admission or conditioning math. Actual
Full updates, group/LR ownership, EMA, pending/latest continuation, model/moment/
RNG restoration, semantic recipe/layout refusal and shared ordered previews use
ordinary public guards. ASGI create/edit, SQLite/YAML and live RPC-to-preview
transport run through the same contract.

The new iris_3b_public_reference_training_test checks four real public scope
configurations through request, generated YAML and the actual
_prepare_training_process_config dispatcher, plus method/strict-bool refusals and
exported capability agreement. Extending coverage found two wiring defects:
a later broad capability loop overwrote Full permission; the initial dispatcher
validation omitted the method and treated generated Full YAML as default LoRA.
Both production paths were corrected rather than substituting test admission.

Before the added dispatcher assertion, ten combined suites passed 271 cases in
98.05 seconds. Compilation and real imports passed with CUDA uninitialized.
After the dispatcher fix, the public-scope/component/cache/Full-Vision suites
passed 172 cases in 36.01 seconds. Compilation and real imports again passed
with CUDA uninitialized. These cases overlap the earlier 271-case receipt.
Warnings are existing anyio rewrite/Pydantic.dict and SWIG teardown notices.

## Frontend static review

TrainingConfig exposes Full Vision selection/LR and token budget. Ordered image
upload, thumbnail, move/remove and live edit controls retain order and separate
GT. Outgoing inactive prefix fields are removed. Vision-only submit scope is
admitted and submission waits for uploads.

Upload guards bind prompt owner, paths, revision, mounted/disabled state and a
unique busy token. Failed uploads delete only newly-owned temp assets; removing a
shared image does not delete its store entry. The latest change callback is used
at completion so editing another live prompt during upload is retained. Run
switch/unmount cannot clear a different upload's busy state. Apply waits for all
uploads. Syntax-only TypeScript parsing covers four changed frontend files;
this is not owner build/type-check or browser acceptance.

## Remaining gates

Ordinary generation image-prefix transport remains pending. The later
[generation-loading audit](IRIS_3B_REFERENCE_GENERATION_LOADING_CPU_AUDIT_2026_10.md)
supersedes this receipt's historical ordinary Vision-bundle loader refusal. Other-method
Vision ownership/adapters, external Vision source and gradient routing remain
unimplemented. Recipe/layout receipts do not establish a complete dataset byte
manifest or every interrupted concept/GAS window. Official-weight GPU resource,
quality/composition acceptance and owner frontend build/type-check/browser checks
remain open. This receipt does not complete the whole Iris integration goal.

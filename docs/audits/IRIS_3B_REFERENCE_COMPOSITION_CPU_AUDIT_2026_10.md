# Iris ordered-reference composition CPU audit (2026-10-11)

The new `iris_3b_reference_composition_test.py` exercises the production Iris
Txt2Img mixin with a learned decoder/Vision bundle, actual tiny Qwen3-VL image
processing and DeepStack, and two ordered image prefixes. These are CPU subset
receipts; they do not declare all generation combinations accepted.

| Combination | CPU evidence | Remaining acceptance |
| --- | --- | --- |
| Ordered prefixes + Standard/LLLite Control with a dense trained decoder companion + style + RGB Reference Guide | Both Control kinds, Euler/Heun/DPM++ 2M, four steps; deterministic output and an output byte effect relative to prefixes alone. Temporary decoder embeddings exactly match a separate trained decoder. | Official weights/GPU; Img2Img/Inpaint/Outpaint compositions; runtime-packed decoder with dense Control companion; rewired topology combinations. |
| The same Control composition on cancellation or denoiser exception | Exact decoder, Vision and transformer state restoration; decoder/Vision checkpoint identities retained; CPU residency and no remaining denoiser pre-hooks/style state. | Other exception boundaries and process interruption. |
| Ordered prefixes + exported mixed transformer/text LoRA, LoHa, LoKr, DoRA, DoHa, DoKr + style + RGB Reference Guide | Every pair matches independently trained decoder embeddings within 2e-5 relative/2e-6 absolute tolerance. A [500,1000] adapter window with four steps causes exactly two positive image-prefix encodings, matching inactive and active oracles. Cancellation after activation restores modules and exact base state. | Dense Control companion combined with these adapters; all adapter stacking/strength/window values; official weights/GPU, rewiring and accelerators. |

Adapters in this fixture are updated with native text-only flow training. The
fixture does not enable or validate public reference-image LoRA training. Learned
Vision is borrowed unchanged during adapter generation. The Control companion is
trained with the same native caption/tokenizer contract as the bundle; strict
conditioning declarations remain enforced.

Verification uses the repository venv, API-first real imports, py_compile and
CUDA trigger stubs. `torch.cuda.is_initialized()` remains false. Production code,
API/defaults and frontend are unchanged in this receipt. Earlier public-reference
API/UI static review still applies; owner build/type-check/browser acceptance is
pending. No backend/frontend server was started or restarted. Main is untouched.

## Release license reconfirmation

On 2026-10-11 the official [model card](https://huggingface.co/speridlabs/iris-3b)
continues to declare Apache-2.0 for the weights, and the official
[code LICENSE](https://github.com/speridlabs/iris-3b/blob/main/LICENSE) is Apache
License 2.0. Existing retained LICENSE/NOTICE and derivative provenance remain
part of the integration. This reconfirms the 2026-10-10 design-note check.

## Final receipt

Final related regression: **146 passed in 52.68 seconds**, including all 24 new
composition cases after the adapter-activation cancellation assertion was added.
The other suites are reference_generation_api, control_text_artifacts,
text_adapter and style_generation. Real imports and py_compile passed; CUDA
initialized: false. The only warning is the existing anyio pytest assertion
rewrite warning from API-first imports. The initial new-test run exposed a test
fixture mistake (ControlNetManager returns a module, not a tuple); correcting that
fixture yielded 24 passes. No production defect was found in this bounded subset.

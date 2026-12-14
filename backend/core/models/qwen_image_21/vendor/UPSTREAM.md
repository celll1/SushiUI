# Diffusers provenance

The files in this directory derive from Hugging Face Diffusers commit
`6256aa7` and retain their Apache License 2.0 headers.

Local changes are limited to imports that bind the components to SushiUI's
installed Diffusers package and to integration fixes recorded in git history.

Caption encoding limits unused vocabulary logits to one token and retains the scoped final-RMSNorm bypass required by the released DiT's conditioning.

DiT recomputation delegates block selection to SushiUI's shared prefix/token-grid
checkpoint policy; native block math and inference execution are unchanged.

`kv_cache_mode="prefix"` extracts prefix K/V without running the target
(optionally shifted on the rotary frame axis to another layout's target frame), and the
SDPA processor's target rows take an optional `negative_attention_routing` hook
armed only during the conditional pass (`core/inference/negative_attention_qwen_image_21.py`).

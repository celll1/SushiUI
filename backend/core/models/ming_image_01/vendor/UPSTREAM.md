# Ming-Image provenance

Pinned inclusionAI/Ming-Image commit `3515cd7b1e3049fc517eed7d35020251cd06519a`.
Source files retain their original notices. Local adaptations use package-relative imports, native Torch FX instead of a removed Transformers helper, and device-aware autocast while preserving native CUDA BF16/FP32 behavior. See [file ledger](../../../../../docs/legal/MING_IMAGE_01_PROVENANCE.md) and Git history for subsequent compatibility changes. No weights or CLI external-service integrations are included.

Additional adaptations preserve native default/partial RoPE, expose an explicit live-conditioning graph flag, map tied-weight declarations, and initialize tokenizer BOS state after the base constructor. Whitespace cleanup is checked for AST equivalence. The external loader regenerates nonpersistent rotary buffers after low-memory loading.

- `BailingTokenizer.convert_to_native_format` loads the complete `tokenizer.json` (merges, NFC normalizer, byte-level pre-tokenizer). Transformers 5 otherwise rebuilds a subclass with its own `__init__` from the vocabulary alone; that tokenizer splits prompts into single ASCII characters and drops spaces and non-ASCII text, so the DiT received spelled-out template words.

- Vision declares `supports_gradient_checkpointing=True` so Transformers can configure its existing block checkpoint path during full TE training.

- Vision activation-dtype discovery and language FlashAttention recasting use a packed Linear's `compute_dtype`, preserving the floating fallback for ordinary checkpoints.

- DiT accepts optional full-canvas target spatial coordinates; that path packs target tiles and full reference grids independently and reconstructs target frames only. The ordinary native path retains its original reference-output behavior.

- Main-stream gradient checkpointing accepts an explicit block limit with shared prefix/token-grid placement; refiners retain the native global switch.

- An optional global input residual is shape-checked and added only to target patch embeddings before refinement, leaving reference and padding embeddings intact.

- DiT caption padding and caption embedding/refinement moved unchanged into `_pad_caption` / `_refine_captions`. When `../negative_attention.py` arms a forward, the unified rows pass through its `pack` before the main blocks, and `../attention.py`'s native processor delegates main-block attention to its `attend` (the rotary step is shared as `rotary`); unarmed forwards are unchanged.

Local style attention integration lives outside this vendor directory: `../attention.py` retains its Apache-2.0 native processor notice and delegates scoped target-only K/V capture/injection to `../style_transfer.py`; `../residual_unet.py` reports current target token counts at coarse main layers. Shared style algebra and its retained community MIT notice are recorded in the provenance ledger. This does not enable public style generation by itself.

The local pipeline rejects nonfinite decoded pixels before PNG postprocessing.

Conditioning calls the MLLM and connector decoders directly, avoiding unused vocabulary logits while retaining native hidden states and gradients. MoE token counts use a one-dimensional scatter-add; native top-k routing selects distinct experts per token.

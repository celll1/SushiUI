"""One inventory for YuE2 stage residency and fixed-prefix producer guards."""

def ar_modules(model):
    yield model.model.embed_tokens
    yield model.model.norm
    yield model.lm_head
    for layer in model.model.layers:
        yield from (layer.input_layernorm, layer.self_attn, layer.post_attention_layernorm, layer.mlp)


def nar_modules(model):
    yield from (model.vae2llm, model.llm2vae, model.time_embedder, model.latent_pos_embed, model.nar_norm)
    for layer in model.model.layers:
        yield from (layer.nar_input_layernorm, layer.nar_self_attn, layer.nar_pre_mlp_layernorm, layer.nar_mlp)

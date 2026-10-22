"""Actual small Qwen3.5 recurrent/full-attention conditioner and packed states."""
import json

import torch
from safetensors.torch import save_file
from transformers import Qwen3_5Model

from core.models.moss_image.text import text_config, text_linear_shapes, eligible_text_linears, load_text_encoder
from core.models.moss_image.conversion import convert_shard


def config():
    return dict(model_type='qwen3_5',image_token_id=61,video_token_id=62,
        vision_start_token_id=59,vision_end_token_id=60,
        text_config=dict(model_type='qwen3_5_text',vocab_size=64,hidden_size=256,intermediate_size=256,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=64,
            layer_types=['linear_attention','full_attention'],full_attention_interval=2,
            linear_num_key_heads=2,linear_num_value_heads=4,linear_key_head_dim=8,linear_value_head_dim=8,
            linear_conv_kernel_dim=4,attn_output_gate=True,
            rope_parameters=dict(rope_type='default',rope_theta=10000.,partial_rotary_factor=.5,
                                 mrope_section=[5,5,6],mrope_interleaved=True)),
        vision_config=dict(model_type='qwen3_5_vision',hidden_size=32,intermediate_size=64,
            depth=1,num_heads=4,out_hidden_size=256,num_position_embeddings=16,
            patch_size=2,spatial_merge_size=2,temporal_patch_size=2))


def test_actual_qwen_native_reload_and_eligible_module_types(tmp_path):
    torch.manual_seed(7)
    value=config()
    model=Qwen3_5Model(text_config(value)).eval()
    shapes=text_linear_shapes(value)
    actual={name:(layer.out_features,layer.in_features) for name,layer in model.named_modules() if isinstance(layer,torch.nn.Linear)}
    assert shapes==actual
    candidates=eligible_text_linears(value)
    assert candidates and all(name.startswith('language_model.layers.') for name in candidates)
    assert all('.in_proj_a' not in name and '.in_proj_b' not in name for name in candidates)
    assert not any('embed_tokens' in name or name.startswith('visual.') for name in candidates)
    (tmp_path/'config.json').write_text(json.dumps(value))
    save_file(model.state_dict(),str(tmp_path/'model.safetensors'))
    loaded=load_text_encoder(tmp_path,dtype=torch.float32)
    for key,tensor in model.state_dict().items():
        assert torch.equal(tensor,loaded.state_dict()[key]),key
    ids=torch.tensor([[1,2,3,4,5]])
    with torch.no_grad():
        expected=model(input_ids=ids,use_cache=False).last_hidden_state
        actual=loaded(input_ids=ids,use_cache=False).last_hidden_state
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=0)


def test_actual_qwen_convrot_output_and_input_gradient(tmp_path):
    torch.manual_seed(8)
    value=config()
    model=Qwen3_5Model(text_config(value)).eval()
    source=tmp_path/'source.safetensors'
    save_file(model.state_dict(),str(source))
    root=tmp_path/'packed'
    root.mkdir()
    (root/'config.json').write_text(json.dumps(value))
    row=convert_shard(source,root/'model.safetensors',value,expected_keys=model.state_dict(),
        provenance={'test':True},component='text_encoder')
    assert len(row['layers'])==len(eligible_text_linears(value))
    loaded=load_text_encoder(root,dtype=torch.float32)
    ids=torch.tensor([[1,2,3,4,5]])
    with torch.no_grad():
        expected=model(input_ids=ids,use_cache=False).last_hidden_state
        actual=loaded(input_ids=ids,use_cache=False).last_hidden_state
    relative=(actual-expected).norm()/expected.norm()
    assert relative<.03
    embeddings=loaded.get_input_embeddings()(ids).detach().requires_grad_(True)
    output=loaded(inputs_embeds=embeddings,use_cache=False).last_hidden_state
    output[:,:,0].square().mean().backward()
    assert torch.isfinite(embeddings.grad).all() and embeddings.grad.abs().sum()>0
    bf16=load_text_encoder(root,dtype=torch.bfloat16)
    scales=[module.weight_scale for module in bf16.modules() if hasattr(module,'weight_scale')]
    assert scales and all(scale.dtype==torch.float32 for scale in scales)

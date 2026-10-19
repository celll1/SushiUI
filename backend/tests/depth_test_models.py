"""Small native models for CPU and opt-in CUDA depth acceptance."""
import torch


def case(architecture, device='cpu', dtype=torch.float32):
    def random(*shape):return torch.randn(*shape,device=device,dtype=dtype)
    time=torch.tensor([.4],device=device,dtype=dtype)
    if architecture=='anima':
        from core.models.anima.anima_models import Anima
        from core.models.anima.anima_attention import set_attention_backend
        from core.attention import AttentionMode
        model=Anima(max_img_h=32,max_img_w=32,max_frames=1,in_channels=2,out_channels=2,
            model_channels=24,num_blocks=6,num_heads=2,mlp_ratio=1.,crossattn_emb_channels=12,
            use_adaln_lora=True,adaln_lora_dim=8,use_llm_adapter=False).to(device=device,dtype=dtype)
        set_attention_backend(model,'native',AttentionMode.TRAINING)
        for block in model.blocks:
            for name,p in block.named_parameters():
                if name.startswith('adaln_'):torch.nn.init.normal_(p,std=.12)
        x,text=random(1,2,1,8,8),random(1,3,12)
        return model,lambda m:m(x,time,text,padding_mask=x.new_zeros(1,1,8,8))
    if architecture=='qwen_image_21':
        from core.models.qwen_image_21.vendor import QwenImage21Transformer2DModel
        model=QwenImage21Transformer2DModel(in_channels=8,out_channels=8,num_layers=6,
            attention_head_dim=16,num_attention_heads=2,context_in_dim=32,mlp_ratio=2,axes_dims_rope=(4,6,6)).to(device=device,dtype=dtype)
        grid,text=random(1,16,8),random(1,2,32)
        mask=torch.tensor([[False,False,True,True,True,True]],device=device)
        return model,lambda m:m(hidden_states=grid,timestep=time,encoder_hidden_states=text,
                                img_shapes=[[(1,4,4)]],img_mask=mask,return_dict=False)
    if architecture=='ming_image_01':
        from core.models.ming_image_01.model_definition import create_transformer
        config=dict(dim=24,n_layers=6,n_refiner_layers=1,n_heads=3,n_kv_heads=3,cap_feat_dim=8,
            in_channels=16,axes_dims=[2,2,4],axes_lens=[128,32,32],alignment_padding_mode='zero_masked',multi_frame_output=False)
        model=create_transformer(config,device=device,dtype=dtype)
        x,q,text=[random(16,1,8,8)],[random(3,8)],[random(3,24)]
        return model,lambda m:m(x,time,q,cap_feats_2=text)
    if architecture=='zimage':
        from core.models.zimage_transformer import ZImageTransformer2DModel
        model=ZImageTransformer2DModel(in_channels=4,dim=24,n_layers=6,n_refiner_layers=1,
            n_heads=2,n_kv_heads=2,cap_feat_dim=12,axes_dims=[4,4,4],axes_lens=[128,32,32]).to(device=device,dtype=dtype)
        torch.nn.init.normal_(model.x_pad_token,std=.02)
        torch.nn.init.normal_(model.cap_pad_token,std=.02)
        x,text=[random(4,1,8,8)],[random(3,12)]
        return model,lambda m:m(x,time,text)
    if architecture=='moss_image':
        from core.models.moss_image.model import MOSSImageTransformer
        model=MOSSImageTransformer(dim=32,ffn_dim=64,freq_dim=8,latent_channels=8,num_heads=2,num_layers=6,text_dim=16).to(device=device,dtype=dtype)
        image,text=random(1,8,4,4),random(1,3,16)
        return model,lambda m:m(image,time*1000,text)
    if architecture=='krea2':
        from core.models.krea2.vendor.transformer import Krea2Transformer2DModel
        model=Krea2Transformer2DModel(in_channels=4,num_layers=6,attention_head_dim=12,num_attention_heads=2,
            num_key_value_heads=1,intermediate_size=32,timestep_embed_dim=8,text_hidden_dim=12,num_text_layers=2,
            text_num_attention_heads=2,text_num_key_value_heads=1,text_intermediate_size=16,
            num_layerwise_text_blocks=1,num_refiner_text_blocks=1,axes_dims_rope=(4,4,4)).to(device=device,dtype=dtype)
        image,text=random(1,16,4),random(1,3,2,12)
        positions=torch.zeros(19,3,device=device)
        positions[3:,1]=torch.arange(4,device=device).repeat_interleave(4)
        positions[3:,2]=torch.arange(4,device=device).repeat(4)
        mask=torch.tensor([[True,True,False]],device=device)
        return model,lambda m:m(image,text,time,positions,mask,return_dict=False)
    raise ValueError(architecture)

# Modified by SushiUI: packed runtime, global summaries, tile coordinates and query chunks.
"""MOSSImage modeling and text-to-image pipeline (no Motor/TorchTitan imports).

Dependencies: torch>=2.9, diffusers>=0.38, transformers>=5.3, safetensors,
accelerate, Pillow. Copy this file anywhere and import it normally.

    import torch
    # Import MOSSImagePipeline from this file for component-level loading.
    pipe = MOSSImagePipeline.from_components_pretrained(
        transformer_path="exported_transformer",  # save_pretrained directory
        text_encoder_path="Qwen/Qwen3.5-9B",
        vae_path="black-forest-labs/FLUX.2-klein-4B",
    ).to("cuda")
    pipe("A cat", generator=torch.Generator("cuda").manual_seed(42)).images[0].save("cat.png")

Default guidance uses CFG 3 and skips block 22 only in the negative branch
(zero-based main DiT block indices; two forwards per sampling step):
    pipe("A cat", guidance_scale=3.0, uncond_skip_layers=[22])
    pipe("A cat", uncond_skip_layers=[])  # disable negative-branch skipping
Optional additional positive-branch SLG adds a third forward:
    pipe("A cat", slg_layers=[24], slg_scale=3.0)
The additional SLG layer/scale above illustrates the API, not a quality-tuned setting.

For a consolidated training state dict, create MOSSImageTransformer and
call load_training_state_dict(state), then save_pretrained("exported_transformer").
Select raw or EMA weights explicitly before calling it; distributed checkpoint
shards/optimizer states are not model state dicts. Defaults match the finalized dense MOSSImage model,
not MoE, CFG-distilled, video, or reference-image variants. Prompt strings are
already-rendered captions (dataset-specific quality/domain tags are not added).

First-release defaults: bf16 DiT/text-encoder weights, fp32 RoPE frequencies
and phase/sin/cos calculation, then RoPE cast to the video activation dtype.
Initial Gaussian noise is sampled directly in fp32, including with bf16 weights.
CFG and Euler latent updates use fp32; VAE decoding defaults to fp32. Scheduler
shift defaults to 5.0. Exact numerical parity with the original fp32-master
inference pipeline is not a release requirement.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from diffusers import AutoencoderKLFlux2, DiffusionPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.schedulers.scheduling_utils import SchedulerMixin  # Required by custom-component discovery.
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
from diffusers.utils.torch_utils import randn_tensor
from transformers import AutoModel, AutoTokenizer


class _RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight


def _situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def _validate_skip_layers(layers, depth, name='skip_layers'):
    layers = () if layers is None else tuple(layers)
    if any(type(index) is not int or not 0 <= index < depth for index in layers):
        raise ValueError(f'{name} must contain integer block indices in [0, {depth}).')
    return frozenset(layers)


def _rotate(x, rope):
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def _attention(q, k, v, rope, heads, *, backend=None, training=False, context=None, query_chunk_tokens=None, block_index=None, operator=None, operator_grid=None, caption_copies=1,regional_kv=None):
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    q = _rotate(q.reshape(shape), rope).transpose(1, 2)
    k = _rotate(k.reshape(shape), rope).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    if context is not None and hasattr(context, 'routed'):
        return context.routed(q, k, v, backend=backend, query_chunk_tokens=query_chunk_tokens)
    from core.attention import AttentionMode
    from core.models.moss_image.attention import full_kv_attention
    kwargs={} if context is None else dict(attn_mask=context.mask(q.transpose(1,2)))
    if operator is not None and context is not None and hasattr(context,'style'):raise ValueError('MOSS spatial operators do not support reference-style injection')
    if context is not None and hasattr(context,'style'):
        q,k,v,kwargs['attn_mask']=context.style(block_index,q,k,v,kwargs['attn_mask'])
    reference=None if context is None or not hasattr(context,'reference') else context.reference(block_index,q,k,v,operator_grid)
    if operator is not None:
        if operator_grid is None:raise ValueError('MOSS spatial operators require an explicit image grid')
        h,w,prefix,origin=operator_grid;images=h*w
        region_data=None
        if regional_kv is not None:
            rk,rv=regional_kv
            weights=context.image_weights(operator_grid,q.shape[0])
            region_data=(rk.expand(q.shape[0],-1,-1,-1).transpose(1,2),rv.expand(q.shape[0],-1,-1,-1).transpose(1,2),weights)
        order=torch.cat((torch.arange(images,images+prefix,device=q.device),torch.arange(images,device=q.device)))
        def text_first(value):return value.transpose(1,2).index_select(1,order)
        mask=kwargs.get('attn_mask')
        if mask is not None:mask=mask.index_select(-1,order)
        output=operator(text_first(q.to(v.dtype)),text_first(k.to(v.dtype)),text_first(v),operator_grid,mask,
            backend=backend or 'native',mode=AttentionMode.TRAINING if training else AttentionMode.INFERENCE,caption_copies=caption_copies,query_chunk_tokens=query_chunk_tokens,regional=region_data,references=reference)
        output=torch.cat((output[:,prefix:],output[:,:prefix]),1)
    elif reference is not None:
        from core.models.moss_image.outpaint_reference import attend as reference_attention
        images=operator_grid[0]*operator_grid[1]
        groups=[reference.dense()]
        if regional_kv is not None:
            rk,rv=regional_kv;weights=context.image_weights(operator_grid,q.shape[0])
            groups.append((rk.expand(q.shape[0],-1,-1,-1),rv.expand(q.shape[0],-1,-1,-1),weights,
                torch.ones(q.shape[0],rk.shape[-2],device=q.device,dtype=torch.bool)))
        image_mask=kwargs.get('attn_mask');caption_mask=image_mask
        if image_mask is not None and image_mask.shape[-2]!=1:
            caption_mask=image_mask[...,images:,:];image_mask=image_mask[...,:images,:]
        image=reference_attention(q[...,:images,:].to(v.dtype),k.to(v.dtype),v,groups,image_mask,
            backend=backend,mode=AttentionMode.INFERENCE,query_chunk_tokens=query_chunk_tokens)
        caption=full_kv_attention(q[...,images:,:].to(v.dtype),k.to(v.dtype),v,attn_mask=caption_mask,
            backend=backend,mode=AttentionMode.INFERENCE,query_chunk_tokens=query_chunk_tokens)
        output=torch.cat((image,caption),-2).transpose(1,2).flatten(2)
    elif regional_kv is not None:
        output=context.apply(q.to(v.dtype),k.to(v.dtype),v,kwargs.get('attn_mask'),operator_grid,regional_kv,
            backend=backend,mode=AttentionMode.TRAINING if training else AttentionMode.INFERENCE,query_chunk_tokens=query_chunk_tokens)
        output=output.transpose(1,2).flatten(2)
    else:
        sparse = {} if operator_grid is None or context is not None else dict(
            sparse_site='joint', sparse_exact=(operator_grid[0]*operator_grid[1], operator_grid[2]),
            sparse_layer=block_index)
        output = full_kv_attention(q.to(v.dtype), k.to(v.dtype), v,query_chunk_tokens=query_chunk_tokens,
            backend=backend, mode=AttentionMode.TRAINING if training else AttentionMode.INFERENCE, **sparse, **kwargs)
        output=output.transpose(1, 2).flatten(2)
    return output if context is None else context.guide(output)


def _activation_dtype(module):
    while hasattr(module, 'original_module'):
        module = module.original_module
    return getattr(module, 'compute_dtype', module.weight.dtype)


class _TextBlock(nn.Module):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = _RMSNorm(dim), _RMSNorm(dim)
        self.q_norm, self.k_norm = _RMSNorm(dim // heads), _RMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate, self.ffn_up = nn.Linear(dim, ffn_dim), nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x, rope):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj(_attention(q, k, v, rope, self.heads, backend=getattr(self, '_attention_backend', None), training=self.training,query_chunk_tokens=getattr(self,'_attention_query_chunk_tokens',None)))
        y = self.norm2(x)
        return x + self.ffn_down(_situ(self.ffn_up(y), self.ffn_gate(y)))


class _TextProjection(nn.Module):
    def __init__(self, text_dim, dim, ffn_dim, heads):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([_TextBlock(dim, ffn_dim, heads) for _ in range(2)])

    def forward(self, x, rope):
        x = self.proj(x.to(_activation_dtype(self.proj)))
        for block in self.blocks:
            x = block(x, rope)
        return x


class _Block(nn.Module):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = _RMSNorm(dim), _RMSNorm(dim)
        self.q_norm, self.k_norm = _RMSNorm(dim // heads), _RMSNorm(dim // heads)
        self.proj = nn.ModuleDict({
            name: nn.Linear(dim, dim, bias=False) for name in ('q', 'k', 'v', 'o')
        })
        self.proj['ffn_up_gate'] = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj['ffn_down'] = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x, rope, modulation, attention_context=None, operator_grid=None, operator_caption_copies=1):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
        dtype = _activation_dtype(self.proj['q'])
        y = y.to(dtype)
        fused = getattr(self, '_generation_fused_qkv', None)
        if fused is not None:
            from core.models.common.qkv_fusion import request_qkv
            fused = request_qkv(fused)
        fused_v = None
        if fused is None:
            q = self.q_norm(self.proj['q'](y).unflatten(-1, (self.heads, -1))).flatten(2)
            k = self.k_norm(self.proj['k'](y).unflatten(-1, (self.heads, -1))).flatten(2)
        else:
            q, k, fused_v = fused(y)
            q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
            k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        regional_kv=None if attention_context is None or not hasattr(attention_context,'regional_kv') else attention_context.regional_kv(self,shift_a,scale_a)
        x = x + self.proj['o'](_attention(q, k, self.proj['v'](y) if fused_v is None else fused_v, rope, self.heads, backend=getattr(self, '_attention_backend', None), training=self.training, context=attention_context,query_chunk_tokens=getattr(self,'_attention_query_chunk_tokens',None),block_index=getattr(self,'_joint_index',None),operator=getattr(self,'spatial_operator',None),operator_grid=operator_grid,caption_copies=operator_caption_copies,regional_kv=regional_kv)) * gate_a[:, None]
        y = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj['ffn_up_gate'](y.to(dtype)).chunk(2, -1)
        return x + self.proj['ffn_down'](_situ(hidden, gate)) * gate_f[:, None]


class _RoPE(nn.Module):
    def __init__(self, head_dim, base):
        super().__init__()
        self.num_bands = head_dim // 8
        self.base = base
        self.register_buffer('bands', self._default_bands(torch.device('cpu')))

    def _default_bands(self, device):
        # Match training's CPU fp32 construction, including under meta init.
        exponent = torch.arange(self.num_bands, device='cpu', dtype=torch.float32) / self.num_bands
        return (1 / (self.base ** exponent)).to(device)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # .float() cannot recover frequencies already rounded by .to(bf16).
        self.bands = self._default_bands(self.bands.device)
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        # Frequencies are derived constants; retain the key for checkpoint compatibility.
        self.bands = self._default_bands(self.bands.device)

    def forward(self, height, width, text_length, device, partition=None, text_offset=0):
        # Diffusers/Accelerate can install tensors directly, bypassing load hooks.
        if self.bands.dtype != torch.float32:
            self.bands = self._default_bands(device)
        # Coordinates: (r, f, h, w); sequence order is image followed by text.
        # text_offset moves the whole layout on f (relative positions unchanged).
        h, w = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing='ij')
        image = torch.stack((torch.zeros_like(h), torch.full_like(h, text_length + text_offset), h, w), -1).flatten(0, 1).float()
        image[:, 2] -= (height - 1) / 2
        image[:, 3] -= (width - 1) / 2
        if partition is not None:
            from core.models.moss_image.partition import positions
            image[:,2:4]=positions(height,width,partition,device)
        text = torch.zeros(text_length, 4, device=device, dtype=torch.float32)
        text[:, 1] = torch.arange(text_offset, text_offset + text_length, device=device)
        phase = torch.cat((image, text), 0).unsqueeze(-1) * self.bands
        return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


class MOSSImageTransformer(ModelMixin, ConfigMixin):
    """MOSSImage DiT with training-compatible state-dict names and SDPA attention.

    Each sample is evaluated at its true text length, including text refinement;
    padded tokens cannot influence either text or joint attention.
    """
    @register_to_config
    def __init__(self, dim=3072, ffn_dim=8192, num_heads=24, num_layers=42,
                 text_dim=4096, freq_dim=256, latent_channels=128, rope_base=10000.0):
        super().__init__()
        if dim % num_heads or (dim // num_heads) % 8 or freq_dim % 2:
            raise ValueError('Require dim divisible by heads, head_dim divisible by 8, and even freq_dim.')
        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = _TextProjection(text_dim, dim, ffn_dim, num_heads)
        self.rope = _RoPE(dim // num_heads, rope_base)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([_Block(dim, ffn_dim, num_heads) for _ in range(num_layers)])
        for index,layer in enumerate(self.layers):layer._joint_index=index
        self.gradient_checkpointing = False
        self.final_norm_video = _RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def _native_codec_channel_geometry(self):
        packed = self.config.latent_channels
        if (type(packed) is not int or packed < 4 or packed % 4
                or self.video_embedder.in_features != packed
                or self.final_linear_video.out_features != packed):
            raise ValueError('MOSS native codec requires consistent outer-packed patch2 IO')
        return packed // 4, packed // 4

    def enable_gradient_checkpointing(self, gradient_checkpointing_func=None):
        if gradient_checkpointing_func is not None:
            raise ValueError('MOSS uses non-reentrant joint-block checkpointing')
        self.gradient_checkpointing = True

    def _apply(self,fn,recurse=True):
        if getattr(self,'_moss_convrot_cache',None) is not None:
            from core.models.moss_image.convrot_training import release_cache
            release_cache(self,'cpu')
        return super()._apply(fn,recurse=recurse)

    def _should_checkpoint_block(self,index):
        conductor=getattr(self,'_layer_offload_conductor',None)
        swapped=() if getattr(conductor,'_closed',False) else getattr(conductor,'swappable',())
        from core.rewiring.checkpoint_policy import should_checkpoint
        return ((self.training or getattr(self,'_moss_refiner_conditioning_grad',False)) and self.gradient_checkpointing and torch.is_grad_enabled()
            and (should_checkpoint(self,index,len(self.layers))
                or index in swapped))

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing = False

    def load_training_state_dict(self, state_dict, *, prefix=''):
        """Load a consolidated raw/EMA model mapping, strictly; no silent key drops."""
        if prefix:
            if any(not key.startswith(prefix) for key in state_dict):
                raise ValueError('All keys must start with the explicit prefix.')
            state_dict = {key[len(prefix):]: value for key, value in state_dict.items()}
        return self.load_state_dict(state_dict, strict=True)

    def forward(self, hidden_states, timestep, encoder_hidden_states,
                encoder_attention_mask=None, return_dict=True, skip_layers=None,
                control=None,control_images=None,control_strength=1.0,nag=None,partition=None,full_canvas=None,
                _partition_refiner_features=None,_folded_base=False,return_clean_prediction=False,negative_attention=None):
        from core.models.components.target_channel_io import predicts_clean,velocity_from_clean
        clean=predicts_clean(self) and not getattr(getattr(self,'vae_latent_bridge',None),'_calibrating_velocity',False)
        if type(return_clean_prediction) is not bool or return_clean_prediction and not clean:
            raise ValueError('MOSS clean output requires its saved sample prediction head')
        result=self._forward_requested(hidden_states,timestep,encoder_hidden_states,
            encoder_attention_mask,False,skip_layers,control,control_images,control_strength,nag,
            partition,full_canvas,_partition_refiner_features,_folded_base,negative_attention=negative_attention)[0]
        if clean and not return_clean_prediction and not _folded_base:
            result=velocity_from_clean(result,hidden_states,torch.as_tensor(timestep,device=hidden_states.device)/1000)
        return Transformer2DModelOutput(sample=result) if return_dict else (result,)

    def _forward_requested(self, hidden_states, timestep, encoder_hidden_states,
                encoder_attention_mask=None, return_dict=True, skip_layers=None,
                control=None,control_images=None,control_strength=1.0,nag=None,partition=None,full_canvas=None,
                _partition_refiner_features=None,_folded_base=False,negative_attention=None):
        if _folded_base:
            from core.models.moss_image.training_depth import fold_base_active
            if not fold_base_active(self):raise ValueError('MOSS folded-base entry requires its internal execution scope')
            return self._forward_base(hidden_states,timestep,encoder_hidden_states,encoder_attention_mask,
                return_dict,skip_layers,control,control_images,control_strength,nag,
                _refiner_features=_partition_refiner_features,partition=partition,full_canvas=full_canvas,
                negative_attention=negative_attention)
        if _partition_refiner_features is not None and (partition is None or getattr(self, "latent_detail_refiner", None) is None):
            raise ValueError("MOSS refiner feature export requires an equipped partition forward")
        if getattr(self, 'latent_detail_refiner', None) is None:
            return self._forward_training_base(hidden_states,timestep,encoder_hidden_states,
                encoder_attention_mask,return_dict,skip_layers,control,control_images,control_strength,nag,partition=partition,
                negative_attention=negative_attention,**({} if full_canvas is None else dict(full_canvas=full_canvas)))
        if partition is not None and _partition_refiner_features is None:
            raise ValueError("MOSS partition refiner requires full-canvas core assembly")
        from core.models.moss_image.local_refiner import validate_execution,base_context,refine
        validate_execution(self,skip_layers=skip_layers,control=control,nag=nag)
        features=[] if _partition_refiner_features is None else _partition_refiner_features
        with base_context(self,conditioning_requires_grad=encoder_hidden_states.requires_grad):
            base=self._forward_training_base(hidden_states,timestep,encoder_hidden_states,
                encoder_attention_mask,False,skip_layers,control,control_images,control_strength,nag,
                _refiner_features=features,partition=partition,full_canvas=full_canvas,
                negative_attention=negative_attention)[0]
        sample=base if partition is not None else refine(self,hidden_states,base,features,timestep)
        return Transformer2DModelOutput(sample=sample) if return_dict else (sample,)

    def _forward_training_base(self,hidden_states,timestep,encoder_hidden_states,encoder_attention_mask=None,
                return_dict=True,skip_layers=None,control=None,control_images=None,control_strength=1.,nag=None,
                *,_refiner_features=None,partition=None,full_canvas=None,negative_attention=None):
        from core.models.moss_image.training_depth import folded_unet_base
        def call(features):
            return self(hidden_states,timestep,encoder_hidden_states,encoder_attention_mask,False,
                skip_layers,control,control_images,control_strength,nag,partition=partition,full_canvas=full_canvas,
                _partition_refiner_features=features,_folded_base=True,negative_attention=negative_attention)[0]
        sample=folded_unet_base(self,call,_refiner_features,skip_layers=skip_layers,control=control,
            nag=nag if negative_attention is None else negative_attention)
        if sample is None:
            return self._forward_base(hidden_states,timestep,encoder_hidden_states,encoder_attention_mask,
                return_dict,skip_layers,control,control_images,control_strength,nag,
                _refiner_features=_refiner_features,partition=partition,full_canvas=full_canvas,
                negative_attention=negative_attention)
        return Transformer2DModelOutput(sample=sample) if return_dict else (sample,)

    def _forward_base(self, hidden_states, timestep, encoder_hidden_states,
                encoder_attention_mask=None, return_dict=True, skip_layers=None,
                control=None,control_images=None,control_strength=1.0,nag=None,*,_refiner_features=None,partition=None,full_canvas=None,
                negative_attention=None):
        skip_layers = _validate_skip_layers(skip_layers, len(self.layers))
        if negative_attention is not None:
            from core.models.moss_image.negative_attention import validate
            validate(self, negative_attention, nag=nag, partition=partition, batch=hidden_states.shape[0])
        from core.models.moss_image.vae_alignment import input_boundary,output_boundary
        hidden_states,codec_context=input_boundary(self,hidden_states,timestep,partition=partition,full_canvas=full_canvas)
        if hidden_states.ndim != 4 or hidden_states.shape[1] != self.config.latent_channels:
            raise ValueError('hidden_states must be [B, latent_channels, H, W].')
        if partition is not None and nag is not None:
            raise ValueError("MOSS partition forward does not support NAG")
        if partition is not None:
            from core.models.moss_image.partition import validate_topology
            validate_topology(getattr(self,'_residual_unet_spec',None))
        batch, _, height, width = hidden_states.shape
        from core.models.moss_image.spatial_operators import validate_grid
        validate_grid(self,height,width)
        from core.models.moss_image.partition_global import residual as global_residual
        from core.models.moss_image.control import validate_control
        control_features=validate_control(self,control,control_images,control_strength,height,width,batch)
        from core.models.moss_image.vae_alignment import PartitionBoundary,DirectBoundary
        summary_canvas=codec_context.canvas if isinstance(codec_context,PartitionBoundary) else full_canvas
        global_features=global_residual(self,hidden_states,partition,summary_canvas,control=control,control_strength=control_strength,sigma=codec_context.sigma if isinstance(codec_context,DirectBoundary) else None,
            noise_estimate=codec_context.full_estimate if isinstance(codec_context,DirectBoundary) else None)
        if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[0] != batch:
            raise ValueError('encoder_hidden_states must be [B, S, text_dim].')
        mask = encoder_attention_mask
        if mask is None:
            mask = torch.ones(encoder_hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device)
        if mask.shape != encoder_hidden_states.shape[:2] or not torch.all((mask == 0) | (mask == 1)):
            raise ValueError('encoder_attention_mask must be a binary [B, S] mask.')
        if nag is not None:
            if not isinstance(nag,dict) or not {'negative','mask','options'}<=nag.keys():raise ValueError('Invalid MOSS NAG context')
            negative,nag_mask=nag['negative'],nag['mask']
            if negative.ndim!=3 or negative.shape[0]!=batch or negative.shape[2]!=encoder_hidden_states.shape[2]:raise ValueError('MOSS NAG negative conditioning shape mismatch')
            if nag_mask is None:nag_mask=torch.ones(negative.shape[:2],device=negative.device,dtype=torch.bool)
            if nag_mask.shape!=negative.shape[:2] or not torch.all((nag_mask==0)|(nag_mask==1)):raise ValueError('MOSS NAG mask must be binary [B,S]')
        times = torch.as_tensor(timestep, device=hidden_states.device, dtype=torch.float32).reshape(-1)
        times = times.expand(batch)
        # Training computes the sinusoid in float64 and feeds float32 into its MLP.
        half = self.config.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, device=times.device, dtype=torch.float64) / half)
        phase = times.double()[:, None] * freq
        embedding = torch.cat((phase.cos(), phase.sin()), -1).float()
        time = self.time_embedding(embedding.to(_activation_dtype(self.time_embedding[0]))).float()
        mod = self.shared_block_modulation(time.to(_activation_dtype(self.shared_block_modulation))).view(batch, 6, -1)
        head = self.video_head_modulation(time.to(_activation_dtype(self.video_head_modulation))).view(batch, 2, -1)
        outputs = []
        for index in range(batch):
            context = encoder_hidden_states[index:index + 1, mask[index].bool()]
            if context.shape[1] == 0:
                raise ValueError('Each sample needs at least one valid text token.')
            video = hidden_states[index:index + 1].flatten(2).transpose(1, 2)
            if nag is not None:video=video.expand(2,-1,-1)
            video = self.video_embedder(video.to(_activation_dtype(self.video_embedder)).contiguous())
            if isinstance(codec_context,DirectBoundary):
                video=video+codec_context.embedding[index:index+1].reshape(1,-1,video.shape[-1]).to(video)
            if global_features is not None:video=video+global_features[index:index+1].to(video.dtype)
            from core.models.moss_image.parent_spatial_input import bind as bind_parent_input
            bind_parent_input(self,codec_context,index,video.shape[0],partition)
            # Match the reference activation dtype under fp32 weights + autocast.
            rope_kwargs={} if partition is None else dict(partition=partition)
            rope = self.rope(height, width, context.shape[1], hidden_states.device,**rope_kwargs).to(video.dtype)
            attention_context=None
            if negative_attention is not None:
                from core.models.moss_image.negative_attention import prepare_joint as prepare_routed
                x,rope,attention_context=prepare_routed(self,video,context,negative_attention,index,height,width)
                routed_context=attention_context
            elif nag is None:
                text = self.text_embedder(context, rope[:, height * width:])
                x = torch.cat((video, text), 1)
            else:
                from core.models.moss_image.nag import prepare_joint
                negative_text=negative[index:index+1,nag_mask[index].bool()]
                x,rope,attention_context=prepare_joint(self,video,context,negative_text,height,width,nag['options'])
            if not self.training:
                from core.models.moss_image.style_transfer import attach
                attention_context=attach(self,index,attention_context,x.shape[1]-height*width)
            if not self.training:
                from core.models.moss_image.outpaint_reference import attach as attach_reference
                attention_context=attach_reference(self,index,attention_context,x.shape[1]-height*width,height,width,partition)
            if not self.training:
                from core.models.moss_image.regional_attention import attach as attach_regional
                attention_context=attach_regional(self,index,attention_context,x.shape[1]-height*width,height,width,partition)
            if negative_attention is not None and attention_context is not routed_context:
                raise ValueError('MOSS negative attention routing cannot share the joint attention with style, '
                                 'outpaint reference or regional attention')
            origin=(0,0) if partition is None else (partition.box.top,partition.box.left)
            layer_kwargs=dict(operator_grid=(height,width,x.shape[1]-height*width,origin))
            if attention_context is not None:layer_kwargs['attention_context']=attention_context
            def execute_joint():
                value=x
                if getattr(self, '_residual_unet_spec', None) is not None:
                    from core.models.moss_image.residual_unet import run_joint
                    value = run_joint(self, value, rope, mod[index:index + 1], height, width, skip_layers,
                        control=control,control_features=None if control_features is None else control.select_batch(control_features,index),
                        control_strength=control_strength,attention_context=attention_context,repa_sample=index,partition=partition,
                        detail_condition=time[index:index+1].expand(value.shape[0],-1))
                else:
                    from core.models.moss_image.training_depth import run as run_training_depth
                    transformed=run_training_depth(self,value,rope,mod[index:index+1],height,width,
                        sample=index,skip_layers=skip_layers,layer_kwargs=layer_kwargs,control=control,
                        control_features=None if control_features is None else control.select_batch(control_features,index),control_strength=control_strength)
                    if transformed is not None:
                        return transformed
                    for layer_index, layer in enumerate(self.layers):
                        if layer_index not in skip_layers:
                            if control_features is not None and control_strength:
                                value=control.apply_block(value,control.select_batch(control_features,index),layer_index,height,width,control_strength)
                            if self._should_checkpoint_block(layer_index):
                                from core.models.moss_image.checkpointing import checkpoint
                                from core.models.moss_image.block_offload import checkpoint_context
                                value = checkpoint(self, layer, value, rope, mod[index:index + 1], use_reentrant=False,**checkpoint_context(self),**layer_kwargs)
                            else:
                                value = layer(value, rope, mod[index:index + 1],**layer_kwargs)
                            from core.models.moss_image.repa import record as record_repa
                            record_repa(self,index,layer_index,value,height,width)
                return value
            from core.models.moss_image.inference_cache import joint
            x=joint(self,index,x,x.shape[1]-height*width,execute_joint)
            if _refiner_features is not None:
                _refiner_features.append(x[:1,:height*width].reshape(1,height,width,-1))
            x = self.final_norm_video(x[:, :height * width].to(self.final_norm_video.weight.dtype))
            x = x * (1 + head[index:index + 1, 1, None]) + head[index:index + 1, 0, None]
            features=x.to(_activation_dtype(self.final_linear_video))
            x = self.final_linear_video(features)
            if isinstance(codec_context,DirectBoundary):
                from core.models.components.vae_registry import _pack_2x2,_unpack_2x2
                from core.rewiring.parent_grid import project_spatial_head
                def unpack(value):return _unpack_2x2(value[:1].transpose(1,2).reshape(1,-1,height,width))[:,:,None]
                pair=self.vae_latent_bridge;state=codec_context.raw[index:index+1,:,None]
                estimate=None if codec_context.estimate is None else codec_context.estimate[index:index+1]
                pixels=pair.readout(unpack(x),features[:1],unpack,x_t=state,sigma=codec_context.sigma[index:index+1],estimate=estimate,
                    project=lambda weight:project_spatial_head(self,features[:1],weight,unpack),
                    return_clean=pair.declaration.get('output_prediction')=='sample_v1' and not getattr(pair,'_calibrating_velocity',False))
                outputs.append(_pack_2x2(pixels[:,:,0]))
            else:outputs.append(x[:1].transpose(1, 2).reshape(1, -1, height, width))
        sample = output_boundary(self,torch.cat(outputs),codec_context)
        return Transformer2DModelOutput(sample=sample) if return_dict else (sample,)


class MOSSImageScheduler(FlowMatchEulerDiscreteScheduler):
    """Euler integration using the training project's V2, nearest-grid schedule."""
    @register_to_config
    def __init__(self, num_train_timesteps=1000, shift=5.0, training_shift=1.0):
        super().__init__(num_train_timesteps=num_train_timesteps, shift=1.0)
        self.register_to_config(shift=shift, training_shift=training_shift)

    def set_timesteps(self, num_inference_steps=50, device=None):
        if num_inference_steps < 1 or self.config.shift <= 0 or self.config.training_shift <= 0:
            raise ValueError('Steps and shifts must be positive.')
        total = self.config.num_train_timesteps
        def grid(count, shift):
            lower = shift / (total + shift - 1)
            values = torch.linspace(1, lower, count)
            return shift * values / (1 + (shift - 1) * values)
        sigmas = grid(num_inference_steps, self.config.shift)
        training = grid(total, self.config.training_shift).flip(0)
        upper = torch.searchsorted(training, sigmas).clamp(max=total - 1)
        lower = (upper - 1).clamp(min=0)
        nearest = torch.where((sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(), lower, upper)
        sigmas = torch.unique_consecutive(training[nearest])
        # Our sigmas have already been shifted and snapped. Avoid a second shift.
        self._shift = 1.0
        super().set_timesteps(device=device, sigmas=sigmas.tolist())


class MOSSImagePipeline(DiffusionPipeline):
    model_cpu_offload_seq = 'text_encoder->transformer->vae'
    _optional_components = ['text_encoder', 'tokenizer', 'vae']

    def __init__(self, transformer: MOSSImageTransformer,
                 scheduler: MOSSImageScheduler, text_encoder=None, tokenizer=None, vae=None):
        super().__init__()
        self.register_modules(transformer=transformer, scheduler=scheduler,
                              text_encoder=text_encoder, tokenizer=tokenizer, vae=vae)
        self.image_processor = VaeImageProcessor(vae_scale_factor=16)

    @classmethod
    def from_components_pretrained(cls, transformer_path, text_encoder_path, vae_path,
                                   torch_dtype=torch.bfloat16, vae_dtype=torch.float32,
                                   local_files_only=False):
        common = dict(local_files_only=local_files_only)
        transformer = MOSSImageTransformer.from_pretrained(transformer_path, torch_dtype=torch_dtype, **common)
        tokenizer = AutoTokenizer.from_pretrained(text_encoder_path, **common)
        text_encoder = AutoModel.from_pretrained(text_encoder_path, dtype=torch_dtype, **common).eval()
        subfolder = None if (Path(vae_path) / 'config.json').is_file() else 'vae'
        vae = AutoencoderKLFlux2.from_pretrained(vae_path, subfolder=subfolder, torch_dtype=vae_dtype, **common).eval()
        return cls(transformer.eval(), MOSSImageScheduler(), text_encoder, tokenizer, vae)

    @torch.no_grad()
    def encode_prompt(self, prompt, max_sequence_length=4096):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError('Text encoder/tokenizer required for string prompts.')
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        if not prompts or not all(isinstance(p, str) for p in prompts):
            raise ValueError('prompt must be a string or a nonempty list of strings.')
        rows = []
        # Unpadded individual forwards also avoid padding effects in Qwen GDN.
        for value in prompts:
            formatted = self.tokenizer.apply_chat_template(
                [{'role': 'user', 'content': value}], tokenize=False,
                add_generation_prompt=True, enable_thinking=True)
            inputs = self.tokenizer(formatted, return_tensors='pt', truncation=True,
                                    max_length=max_sequence_length).to(self._execution_device)
            output = self.text_encoder(**inputs, use_cache=False, return_dict=True)
            rows.append(output.last_hidden_state[0])
        length = max(row.shape[0] for row in rows)
        embeds = rows[0].new_zeros(len(rows), length, rows[0].shape[-1])
        mask = torch.zeros(len(rows), length, device=embeds.device, dtype=torch.bool)
        for index, row in enumerate(rows):
            embeds[index, :row.shape[0]] = row
            mask[index, :row.shape[0]] = True
        return embeds, mask

    @torch.no_grad()
    def __call__(self, prompt=None, *, height=1024, width=1024, num_inference_steps=50,
                 guidance_scale=3.0, negative_prompt='', num_images_per_prompt=1,
                 generator=None, latents=None, prompt_embeds=None, prompt_attention_mask=None,
                 negative_prompt_embeds=None, negative_prompt_attention_mask=None,
                 max_sequence_length=4096, output_type='pil', return_dict=True,
                 uncond_skip_layers=(22,), slg_layers=None, slg_scale=0.0,
                 slg_start=0.0, slg_stop=1.0):
        """Generate images with optional full-block skipping (zero-based indices).

        uncond_skip_layers defaults to (22,) and replaces CFG's negative-prompt
        prediction with a skipped-block prediction, retaining two forwards per
        step. Pass None or an empty sequence to disable skipping. slg_layers
        adds a skipped positive-prompt forward and the fp32 correction
        slg_scale * (cond - cond_skip) to CFG. With guidance_scale=1, active
        SLG uses cond_skip + slg_scale * (cond - cond_skip), matching Diffusers'
        default SkipLayerGuidance formulation, with two forwards and no negative
        branch. Both options can combine. slg_scale=1 then gives normal cond.
        Both uncond skipping and SLG are active where
        slg_start <= step_index / num_steps < slg_stop;
        the interval follows denoising order, from initial noise to final image.
        Outside it, inference uses normal CFG without skipping.
        slg_scale=0 or empty slg_layers disables the additional forward.
        """
        uncond_skip_layers = _validate_skip_layers(
            uncond_skip_layers, len(self.transformer.layers), 'uncond_skip_layers')
        slg_layers = _validate_skip_layers(slg_layers, len(self.transformer.layers), 'slg_layers')
        if not math.isfinite(slg_scale) or slg_scale < 0:
            raise ValueError('slg_scale must be finite and nonnegative.')
        if not 0 <= slg_start <= slg_stop <= 1:
            raise ValueError('Require 0 <= slg_start <= slg_stop <= 1.')
        if height <= 0 or width <= 0 or height % 16 or width % 16:
            raise ValueError('height and width must be positive multiples of 16.')
        if output_type not in {'pil', 'np', 'pt', 'latent'}:
            raise ValueError('output_type must be pil, np, pt or latent.')
        if num_images_per_prompt < 1 or not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError('Invalid image count or guidance scale.')
        if not 1 <= max_sequence_length <= 4096:
            raise ValueError('max_sequence_length must be between 1 and 4096.')
        if (prompt is None) == (prompt_embeds is None):
            raise ValueError('Provide exactly one of prompt and prompt_embeds.')
        device = self._execution_device
        if prompt_embeds is None:
            prompt_embeds, prompt_attention_mask = self.encode_prompt(prompt, max_sequence_length)
        batch = prompt_embeds.shape[0]
        def prepare(embeds, mask):
            if embeds.ndim != 3 or embeds.shape[0] != batch:
                raise ValueError('Prompt embeddings must be [B, S, C] with matching batch size.')
            if mask is None:
                mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=embeds.device)
            return (embeds.to(device).repeat_interleave(num_images_per_prompt, 0),
                    mask.to(device).repeat_interleave(num_images_per_prompt, 0))
        positive, positive_mask = prepare(prompt_embeds, prompt_attention_mask)
        do_cfg = guidance_scale != 1.0
        if do_cfg:
            if negative_prompt_embeds is None:
                negatives = [negative_prompt] * batch if isinstance(negative_prompt, str) else negative_prompt
                if len(negatives) != batch:
                    raise ValueError('negative_prompt must match prompt batch size.')
                negative_prompt_embeds, negative_prompt_attention_mask = self.encode_prompt(negatives, max_sequence_length)
            negative, negative_mask = prepare(negative_prompt_embeds, negative_prompt_attention_mask)
        shape = (batch * num_images_per_prompt, self.transformer.config.latent_channels, height // 16, width // 16)
        if latents is None:
            # Sample in fp32: promoting bf16 noise afterward cannot restore its precision.
            latents = randn_tensor(shape, generator=generator, device=device, dtype=torch.float32)
        elif tuple(latents.shape) != shape:
            raise ValueError(f'latents must have shape {shape}.')
        else:
            latents = latents.to(device=device, dtype=torch.float32)
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        num_steps = len(self.scheduler.timesteps)
        for step_index, timestep in enumerate(self.progress_bar(self.scheduler.timesteps)):
            skip_active = slg_start <= step_index / num_steps < slg_stop
            # CFG must combine fp32 predictions, even when the DiT runs in bf16.
            # Converting only the combined velocity would preserve rounding errors.
            prediction = self.transformer(latents, timestep, positive, positive_mask).sample.float()
            conditional = prediction
            if do_cfg:
                skip_kwargs = {'skip_layers': uncond_skip_layers} if uncond_skip_layers and skip_active else {}
                uncond = self.transformer(latents, timestep, negative, negative_mask, **skip_kwargs).sample.float()
                prediction = uncond + guidance_scale * (prediction - uncond)
            if slg_layers and slg_scale > 0 and skip_active:
                skipped = self.transformer(
                    latents, timestep, positive, positive_mask, skip_layers=slg_layers).sample.float()
                if not do_cfg:
                    prediction = skipped
                prediction = prediction + slg_scale * (conditional - skipped)
            latents = self.scheduler.step(prediction, timestep, latents, return_dict=False)[0]
        if output_type == 'latent':
            images = latents
        else:
            if self.vae is None:
                raise ValueError('A FLUX.2 VAE is required for decoded output.')
            z = latents.to(dtype=self.vae.dtype)
            bn = self.vae.bn
            eps = self.vae.config.batch_norm_eps
            z = z * (bn.running_var + eps).sqrt().to(z).view(1, -1, 1, 1) + bn.running_mean.to(z).view(1, -1, 1, 1)
            b, c, h, w = z.shape
            z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
            images = self.vae.decode(z, return_dict=False)[0].clamp(-1, 1)
            images = self.image_processor.postprocess(images, output_type=output_type)
        self.maybe_free_model_hooks()
        return ImagePipelineOutput(images=images) if return_dict else (images,)

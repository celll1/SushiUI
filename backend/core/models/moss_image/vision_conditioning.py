"""Strict native Qwen image packets for the shared MOSS conditioner."""
from collections.abc import Mapping
from contextlib import contextmanager
import torch
from PIL import Image


def prepare_reference_inputs(model,tokenizer,processor,prompts,references,*,device,max_sequence_length):
    if not isinstance(references,(list,tuple)) or len(references)!=len(prompts):
        raise ValueError('MOSS references require one image list per prompt')
    if any(not isinstance(row,(list,tuple)) or any(not isinstance(image,Image.Image) for image in row) for row in references):
        raise ValueError('MOSS references must be per-prompt PIL image lists')
    if not any(references):return [None]*len(prompts)
    validate_processor(model,tokenizer,processor)
    packets=[]
    for prompt,images in zip(prompts,references):
        if not images:
            packets.append(None);continue
        if any(token in prompt for token in (processor.image_token,processor.video_token,processor.vision_start_token,processor.vision_end_token)):
            raise ValueError('MOSS reference prompts cannot contain reserved vision tokens')
        content=[dict(type='image') for _ in images]+[dict(type='text',text=prompt)]
        formatted=tokenizer.apply_chat_template([dict(role='user',content=content)],tokenize=False,
            add_generation_prompt=True,enable_thinking=True)
        inputs=processor(text=[formatted],images=list(images),return_tensors='pt',truncation=False,return_mm_token_type_ids=True)
        validate_packet(model,inputs,len(images),max_sequence_length)
        packets.append(inputs.to(device))
    return packets


def validate_packet(model,inputs,image_count,budget):
    required={'input_ids','attention_mask','pixel_values','image_grid_thw','mm_token_type_ids'}
    if not isinstance(inputs,Mapping) or not required.issubset(inputs) or any(key in inputs for key in ('pixel_values_videos','video_grid_thw')):
        raise ValueError('MOSS reference processor must return a complete image-only packet')
    if not all(torch.is_tensor(inputs[key]) for key in required):
        raise ValueError('MOSS reference processor must return tensor inputs')
    ids=inputs['input_ids'];mask=inputs['attention_mask'];types=inputs['mm_token_type_ids']
    integer=(torch.int32,torch.int64)
    if (ids.ndim!=2 or ids.shape[0]!=1 or ids.shape[1]>budget or ids.shape[1]==0
            or ids.dtype not in integer or mask.shape!=ids.shape or not bool((mask==1).all())
            or types.shape!=ids.shape or types.dtype not in integer):
        raise ValueError('MOSS reference token packet exceeds budget or has invalid geometry')
    vision=model.config.vision_config;grid=inputs['image_grid_thw'];pixels=inputs['pixel_values']
    merge=vision.spatial_merge_size
    if (grid.shape!=(image_count,3) or grid.dtype not in integer or not bool((grid>0).all())
            or not bool((grid[:,0]==1).all()) or bool((grid[:,1:]%merge!=0).any())):
        raise ValueError('MOSS reference image grid differs from Qwen geometry')
    volumes=grid.prod(dim=1);width=vision.in_channels*vision.temporal_patch_size*vision.patch_size**2
    if pixels.ndim!=2 or pixels.shape!=(int(volumes.sum()),width) or not pixels.is_floating_point() or not bool(torch.isfinite(pixels).all()):
        raise ValueError('MOSS reference pixel patches differ from image grid')
    config=model.config;image_mask=ids==config.image_token_id
    if not torch.equal(types,image_mask.to(types.dtype)):
        raise ValueError('MOSS reference modality types differ from image placeholders')
    starts=(ids[0]==config.vision_start_token_id).nonzero().flatten().tolist()
    ends=(ids[0]==config.vision_end_token_id).nonzero().flatten().tolist()
    expected=(volumes//merge**2).tolist()
    if len(starts)!=image_count or len(ends)!=image_count or int(image_mask.sum())!=sum(expected):
        raise ValueError('MOSS reference placeholders do not match image grids')
    previous=-1
    for start,end,count in zip(starts,ends,expected):
        if start<=previous or end-start-1!=count or not bool(image_mask[0,start+1:end].all()):
            raise ValueError('MOSS reference image placeholder block is incomplete')
        previous=end


@contextmanager
def preserve_position_state(model):
    # Qwen stores image M-RoPE deltas even with use_cache=False.
    previous=model.rope_deltas
    try:yield
    finally:model.rope_deltas=previous

def validate_processor(model,tokenizer,processor):
    if processor is None or getattr(processor,'tokenizer',None) is not tokenizer:
        raise ValueError('MOSS reference processor must share the active tokenizer')
    vision=model.config.vision_config;image_processor=processor.image_processor
    for field,expected in (('patch_size',vision.patch_size),('temporal_patch_size',vision.temporal_patch_size),('merge_size',vision.spatial_merge_size)):
        if getattr(image_processor,field,None)!=expected:raise ValueError('MOSS reference processor geometry differs from Qwen')
    for token,field in ((processor.image_token,'image_token_id'),(processor.vision_start_token,'vision_start_token_id'),(processor.vision_end_token,'vision_end_token_id')):
        if tokenizer.convert_tokens_to_ids(token)!=getattr(model.config,field):
            raise ValueError('MOSS reference tokenizer special tokens differ from Qwen')

"""Explicit SigLIP2 prefixes for MOSS joint-attention conditioning."""
import torch
from torch.nn import functional as F
from .conditioning import encode_prompts

PREFIX='text_encoder.__moss_external_vision__.'
FORMAT='moss-siglip2-prefix-v1'


def encode_reference_prompts(encoder,tokenizer,prompts,references,vision,*,device,max_sequence_length,
        train_text_encoder=False,train_vision_encoder=False,gradient_routing=False,drop_mask=None,reconstruction_mask=None):
    if not isinstance(prompts,(list,tuple)) or not prompts or not isinstance(references,(list,tuple)) or len(prompts)!=len(references):
        raise ValueError('MOSS external references must align with prompt rows')
    drop_mask=[False]*len(prompts) if drop_mask is None else drop_mask
    reconstruction_mask=[False]*len(prompts) if reconstruction_mask is None else reconstruction_mask
    if len(drop_mask)!=len(prompts) or len(reconstruction_mask)!=len(prompts):
        raise ValueError('MOSS external reference masks must align with prompt rows')
    if type(max_sequence_length) is not int or max_sequence_length<1:
        raise ValueError('MOSS external references require a positive token budget')
    processor=getattr(vision.processor,'image_processor',vision.processor)
    patches=processor.max_num_patches
    if type(patches) is not int or patches<1:raise ValueError('Invalid external vision patch budget')
    if tuple(vision.header_token.shape)!=(1,1,vision.hidden_size):raise ValueError('External vision header geometry differs')
    rows=[]
    for prompt,images,dropped,reconstruction in zip(prompts,references,drop_mask,reconstruction_mask):
        if not isinstance(images,(list,tuple)):raise ValueError('MOSS references must be explicit image lists')
        images=[] if dropped else images
        reserved=1+len(images)*patches if images else 0
        if reserved>=max_sequence_length:raise ValueError('MOSS external references exceed the conditioning token budget')
        if reconstruction and not dropped and not images:raise ValueError('VE reconstruction requires its explicit reference image')
        features,mask=encode_prompts(encoder,tokenizer,['' if dropped or reconstruction else prompt],device=device,
            max_sequence_length=max_sequence_length-reserved,requires_grad=train_text_encoder)
        features=features[0,mask[0].bool()]
        if images:
            if vision.hidden_size>features.shape[-1]:raise ValueError('MOSS external vision features cannot be truncated')
            if reconstruction:features=features*0
            if gradient_routing:features=features.detach()
            modes=[(module,module.training) for module in vision.model.modules()]
            try:
                external,_=vision.encode(images,target_dim=features.shape[-1],dtype=features.dtype,with_grad=train_vision_encoder)
            finally:
                for module,training in modes:module.training=training
            if external.shape!=(1,reserved,features.shape[-1]):raise ValueError('External vision token geometry differs')
            if not train_vision_encoder:external=external.detach()
            features=torch.cat((features,external[0].to(device=features.device,dtype=features.dtype)),dim=0)
        rows.append(features)
    length=max(row.shape[0] for row in rows)
    result=torch.stack([F.pad(row,(0,0,0,length-row.shape[0])) for row in rows])
    masks=torch.stack([torch.arange(length,device=result.device)<row.shape[0] for row in rows])
    return result,masks

KEY='moss_external_vision'
FIELDS={'format','target_dim','source_sha256','state_sha256','processor_sha256'}


def read_record(metadata):
    import json
    from core.models.common.vision_processor_artifact import _unique
    raw=metadata.get(KEY)
    if raw is None:return None
    if not isinstance(raw,str) or len(raw.encode())>64*1024:raise ValueError('Invalid MOSS external vision metadata')
    try:record=json.loads(raw,object_pairs_hook=_unique)
    except (TypeError,ValueError) as exc:raise ValueError('Invalid MOSS external vision JSON') from exc
    if not isinstance(record,dict) or set(record)!=FIELDS or record['format']!=FORMAT:
        raise ValueError('Invalid MOSS external vision declaration')
    if type(record['target_dim']) is not int or record['target_dim']<1:
        raise ValueError('Invalid MOSS external vision target width')
    for key in ('source_sha256','state_sha256','processor_sha256'):
        value=record[key]
        if not isinstance(value,str) or len(value)!=64 or any(char not in '0123456789abcdef' for char in value):
            raise ValueError('Invalid MOSS external vision identity')
    return record


def artifact_payload(vision,*,target_dim,source_sha256):
    import json
    from core.rewiring.fitting import state_digest
    from core.models.common.vision_processor_artifact import describe
    if type(target_dim) is not int or target_dim<vision.hidden_size:
        raise ValueError('MOSS external vision features cannot be truncated')
    state={key:value.detach().cpu().contiguous().clone() for key,value in vision.state_dict_for_save().items()}
    if any(value.is_floating_point() and not torch.isfinite(value).all() for value in state.values()):
        raise ValueError('MOSS external vision requires finite weights')
    processor=describe(vision.processor,vision.model.config.patch_size)
    record=dict(format=FORMAT,target_dim=target_dim,source_sha256=source_sha256,
        state_sha256=state_digest(state),processor_sha256=processor['sha256'])
    metadata=dict(vision.artifact_metadata(),**{KEY:json.dumps(record,sort_keys=True)})
    read_record(metadata)
    return {PREFIX+key:value for key,value in state.items()},metadata


def load_payload(source,*,target_dim):
    from core.vision_encoder import SigLIP2VisionEncoderWrapper
    from core.models.common.vision_processor_artifact import read_prefixed_tensors,describe
    from core.rewiring.fitting import state_digest
    state,metadata=read_prefixed_tensors(source,PREFIX)
    record=read_record(metadata)
    if record is None:raise ValueError('MOSS external vision payload requires its declaration')
    if record['target_dim']!=target_dim or state_digest(state)!=record['state_sha256']:
        raise ValueError('MOSS external vision payload identity or target width differs')
    del state
    vision=SigLIP2VisionEncoderWrapper(str(source),local_files_only=True,state_prefix=PREFIX)
    if vision.hidden_size>target_dim:raise ValueError('MOSS external vision features cannot be truncated')
    if describe(vision.processor,vision.model.config.patch_size)['sha256']!=record['processor_sha256']:
        raise ValueError('MOSS external vision processor identity differs')
    if state_digest(vision.state_dict_for_save())!=record['state_sha256']:
        raise ValueError('MOSS external vision weights changed during loading')
    vision._moss_external_record=record
    return vision
"""Transactional MOSS codec settings over the shared tiled decode implementations."""
from types import SimpleNamespace
import torch
from core.inference.context_tiled_decode import spatial_compression_of
from core.inference.global_group_norm import is_global_group_norm,_tiling_engaged,supports_global_group_norm

FIELDS=('vae_tiling','vae_tile_threshold','vae_tile_mode','vae_tile_global_norm')
METHODS={'encode','decode','tiled_decode','_tiled_encode'}
PREFIXES=('tile_','_sushi_ctx_','_sushi_gn_','_sushi_tile_')


def normalize(params):
    from api.param_defaults import GENERATION_DEFAULTS as D
    values={key:params.get(key,D[key]) for key in FIELDS}
    if any(type(values[key]) is not bool for key in ('vae_tiling','vae_tile_global_norm')):
        raise ValueError('MOSS VAE tiling flags must be boolean')
    threshold=values['vae_tile_threshold']
    if type(threshold) is not int or threshold<0:raise ValueError('MOSS VAE tile threshold must be a nonnegative integer')
    if values['vae_tile_mode'] not in ('blend','context'):raise ValueError('MOSS VAE tile mode must be blend or context')
    return values


def describe(values):
    return dict(requested=dict(values),configured=False,restored=True,targets=[])


def leaves(vae):
    seen=set();result=[]
    def visit(module):
        if id(module) in seen:return
        seen.add(id(module));children=[]
        for name in ('vae','real_vae','inner'):
            child=getattr(module,name,None)
            if child is not None and child is not module and callable(getattr(child,'decode',None)):
                children.append(child)
        if children:
            for child in children:visit(child)
        else:result.append(module)
    visit(vae);return result


def tracked(key):
    return key in METHODS or key in ('use_tiling','use_slicing') or key.startswith(PREFIXES)


class GenerationTiling:
    def __init__(self,manager,vae,values,record):
        self.record=record;self.handles=[];self.snapshots=[]
        targets=leaves(vae)
        self.snapshots=[(target,{k:v for k,v in target.__dict__.items() if tracked(k)}) for target in targets]
        record.update(configured=True,restored=False)
        controller=SimpleNamespace(_vae_tile_threshold=values['vae_tile_threshold'],
            _vae_tile_mode=values['vae_tile_mode'],_vae_tile_global_norm=values['vae_tile_global_norm'])
        try:
            for target in targets:
                controller._vae_tile_threshold=values['vae_tile_threshold']
                if values['vae_tiling'] and hasattr(target,'tile_sample_min_size'):
                    scale=spatial_compression_of(target);alignment=4*scale
                    threshold=values['vae_tile_threshold']
                    if not threshold:
                        sample=getattr(target.config,'sample_size',None)
                        if isinstance(sample,(list,tuple)):sample=min(sample)
                        threshold=int(sample*1.5) if sample else int(target.tile_sample_min_size)
                    if threshold<alignment:
                        raise ValueError(f'MOSS square-codec tile budget must be at least {alignment} pixels')
                    # A 25% blend grid needs four whole latent cells to preserve output geometry.
                    controller._vae_tile_threshold=(threshold//alignment)*alignment
                type(manager)._apply_vae_tiling(controller,target,values['vae_tiling'])
                self.install(target,values)
        except BaseException:
            self.close();raise

    def install(self,target,values):
        from core.inference.context_tiled_decode import _MARK_ATTR as CONTEXT_MARK
        from core.inference.global_group_norm import _ORIG_ATTR as GN_ORIGINAL
        # Global-norm decode wraps context decode, so inspect its captured inner function.
        decode=target.decode
        context=getattr(target.__dict__.get(GN_ORIGINAL,decode),CONTEXT_MARK,False)
        global_norm=is_global_group_norm(target)
        enabled=values['vae_tiling']
        if enabled and values['vae_tile_mode']=='context' and not context:
            from api.generation_status import add_warning
            add_warning('MOSS codec context tiling is unavailable; using native blend tiling','vae_tile_context_unsupported')
            if callable(getattr(target,'enable_tiling',None)):target.enable_tiling()
        if enabled and not context and not getattr(target,'use_tiling',False):
            raise ValueError('MOSS codec could not enable bounded native VAE tiling')
        threshold=getattr(target,'tile_sample_min_size',None) or getattr(target,'tile_sample_min_height',None)
        entry=dict(vae_class=type(target).__name__,spatial_scale=spatial_compression_of(target),
            threshold_px=threshold,context_installed=bool(context),global_norm_installed=global_norm,
            global_norm_applicable=supports_global_group_norm(target),context_fallback_calls=0,
            encode_calls=0,decode_calls=0,successful_decodes=0,tiled_decode_calls=0,global_norm_calls=0,
            native_blend_calls=0,decoder_calls=0,mode_counts=dict(whole=0,blend=0,context=0))
        self.record['targets'].append(entry)
        decoder=getattr(target,'decoder',None)
        if isinstance(decoder,torch.nn.Module):
            def count(*args):entry['decoder_calls']+=1
            self.handles.append(decoder.register_forward_pre_hook(count))
        tiled=getattr(target,'tiled_decode',None)
        if callable(tiled):
            def native(*args,**kwargs):entry['native_blend_calls']+=1;return tiled(*args,**kwargs)
            target.__dict__['tiled_decode']=native
        encode=target.encode
        def encode_tiled(*args,**kwargs):
            entry['encode_calls']+=1;before=getattr(target,'use_tiling',None)
            try:
                if enabled and context:target.enable_tiling()
                return encode(*args,**kwargs)
            finally:
                if before is not None:target.use_tiling=before
        target.__dict__['encode']=encode_tiled
        def decode_tiled(z,*args,**kwargs):
            entry['decode_calls']+=1;before=getattr(target,'use_tiling',None)
            blend_before=entry['native_blend_calls']
            try:
                if context:target.disable_tiling()
                engaged=isinstance(z,torch.Tensor) and _tiling_engaged(target,z,int(threshold or 0),context)
                if engaged:
                    entry['tiled_decode_calls']+=1
                    if global_norm:entry['global_norm_calls']+=1
                result=decode(z,*args,**kwargs)
                entry['successful_decodes']+=1
                blend=entry['native_blend_calls']>blend_before
                if blend and not engaged:entry['tiled_decode_calls']+=1
                if context and blend:entry['context_fallback_calls']+=1
                mode='blend' if blend else 'context' if engaged and context else 'whole'
                entry['mode_counts'][mode]+=1
                return result
            finally:
                if before is not None:target.use_tiling=before
        target.__dict__['decode']=decode_tiled

    def close(self):
        for handle in self.handles:handle.remove()
        self.handles.clear()
        for target,snapshot in reversed(self.snapshots):
            for key in list(target.__dict__):
                if tracked(key):target.__dict__.pop(key,None)
            target.__dict__.update(snapshot)
        self.snapshots.clear();self.record['restored']=True

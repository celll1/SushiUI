"""Phase-packed attention and local convolution; native conditioning stays outside."""
import torch
from torch import nn
from torch.nn import functional as F


def pack(value, height, width, factor, origin=(0, 0)):
    """Keep phases and a validity mask; anchor phase zero to the full canvas."""
    if value.ndim < 3 or value.shape[1] != height*width or min(height, width) < 1:
        raise ValueError('Block operator requires a rectangular image token grid')
    top, left = (int(v) % factor for v in origin)
    bottom, right = (-(height+top)) % factor, (-(width+left)) % factor
    tail = value.shape[2:]
    grid = value.reshape(value.shape[0], height, width, -1).movedim(-1, 1)
    if top or left or bottom or right:
        grid = F.pad(grid, (left, right, top, bottom))
    grid = grid.movedim(1, -1)
    ph, pw = grid.shape[1]//factor, grid.shape[2]//factor
    grouped = grid.reshape(value.shape[0], ph, factor, pw, factor, *tail)
    grouped = grouped.permute(0, 1, 3, 2, 4, *range(5, grouped.ndim)).reshape(value.shape[0], ph*pw, factor*factor, *tail)
    valid = torch.ones(1, 1, height, width, device=value.device, dtype=torch.bool)
    valid = F.pad(valid, (left, right, top, bottom)).reshape(1, ph, factor, pw, factor)
    valid = valid.permute(0, 1, 3, 2, 4).reshape(ph*pw, factor*factor)
    return grouped, valid, (height, width, ph, pw, top, left, factor)


def unpack(value, layout):
    height, width, ph, pw, top, left, factor = layout
    tail = value.shape[3:]
    grid = value.reshape(value.shape[0], ph, pw, factor, factor, *tail)
    grid = grid.permute(0, 1, 3, 2, 4, *range(5, grid.ndim))
    grid = grid.reshape(value.shape[0], ph*factor, pw*factor, *tail)
    return grid[:, top:top+height, left:left+width].reshape(value.shape[0], height*width, *tail)


def shared_ffn(value, function, grid, factor):
    height, width, prefix, origin = grid
    if value.shape[1] != prefix+height*width:
        raise ValueError('Shared FFN grid differs from its native positions')
    # A position-wise FFN commutes with packing; avoid two full hidden copies.
    return function(value)


def _attention(q, k, v, mask=None, *, backend='native', mode=None, query_chunk_tokens=None):
    from core.attention import dispatch_attention
    from core.attention import AttentionMode
    kwargs=dict(backend=backend,mode=mode or (AttentionMode.TRAINING if torch.is_grad_enabled() else AttentionMode.INFERENCE),attn_mask=mask,enable_gqa=q.shape[2]!=k.shape[2],sparse_site='spatial')
    if query_chunk_tokens is None or type(query_chunk_tokens) is int and query_chunk_tokens==0:return dispatch_attention(q.contiguous(),k.contiguous(),v.contiguous(),layout='BSHD',**kwargs)
    if type(query_chunk_tokens) is not int or query_chunk_tokens<1:raise ValueError('Operator query chunk must be a nonnegative integer')
    return torch.cat([dispatch_attention(q[:,i:i+query_chunk_tokens].contiguous(),k.contiguous(),v.contiguous(),layout='BSHD',**kwargs) for i in range(0,q.shape[1],query_chunk_tokens)],1)


def _expanded(value, heads):
    if heads % value.shape[2]:
        raise ValueError('Block operator requires divisible grouped-query heads')
    return value.repeat_interleave(heads//value.shape[2], dim=2)


class SpatialOperator(nn.Module):
    def __init__(self, width, specification):
        super().__init__()
        self.kind, self.factor = specification['kind'], specification['factor']
        self.width = width
        rank = min(specification['rank'], width)
        self.rank = rank
        self.local = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        self.reduce = nn.Conv2d(width, rank, 1, bias=False)
        self.expand = nn.Conv2d(rank, width, 1, bias=False)
        self.global_gain = nn.Parameter(torch.tensor(0.5 if self.kind.endswith('cnn_attention') else 0.))
        with torch.no_grad():
            self.expand.weight.zero_()
            self.local.weight.fill_(1/9 if self.kind.endswith('cnn_attention') else 0.)

    def features(self, value, height, width):
        if self.kind == 'phase_cnn_attention':
            if height % self.factor or width % self.factor:
                raise ValueError('Phase CNN requires complete spatial groups')
            grouped, _, layout = pack(value,height,width,self.factor)
            batch, groups, phases, channels = grouped.shape
            image = grouped.transpose(1,2).reshape(batch*phases,groups,channels)
            result = self._features(image,layout[2],layout[3])
            return unpack(result.reshape(batch,phases,groups,channels).transpose(1,2),layout)
        return self._features(value,height,width)

    def _features(self, value, height, width):
        grid = value.reshape(value.shape[0], height, width, self.width).movedim(-1, 1)
        local = self.local(grid)
        if self.kind.endswith('cnn_attention'):
            result = .5*local + self.global_gain*grid.mean((-2, -1), keepdim=True)
        else:
            result = local + self.global_gain*grid.mean((-2, -1), keepdim=True)
        result = result + self.expand(F.silu(self.reduce(grid)))
        return result.movedim(1, -1).reshape_as(value)

    def forward(self, q, k, v, grid, mask=None, *, backend='native', mode=None, caption_copies=1, query_chunk_tokens=None, regional=None, references=None):
        from functools import partial
        attend = partial(_attention, backend=backend, mode=mode,query_chunk_tokens=query_chunk_tokens)
        def regional_attend(q,k,v,extra,weights,mask):
            from core.models.moss_image.regional_attention import attend as append_attention
            rk,rv=extra
            return append_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                (rk.transpose(1,2),rv.transpose(1,2)),weights,mask,backend=backend,mode=mode,query_chunk_tokens=query_chunk_tokens).transpose(1,2)
        def appended(q,k,v,regional,reference,mask):
            from core.models.moss_image.outpaint_reference import attend as reference_attention
            groups=[reference]
            if regional is not None:
                rk,rv,weights=regional
                groups.append((rk.transpose(1,2),rv.transpose(1,2),weights,
                    torch.ones(q.shape[0],rk.shape[1],device=q.device,dtype=torch.bool)))
            return reference_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),groups,mask,
                backend=backend,mode=mode,query_chunk_tokens=query_chunk_tokens).transpose(1,2)
        height, width, prefix, origin = grid
        if (v.ndim != 4 or v.shape[1] != prefix+height*width or len(origin) != 2
                or any(type(i) is not int for i in (height, width, prefix, *origin))):
            raise ValueError('Invalid explicit block operator grid')
        if mask is not None and (mask.dtype != torch.bool or mask.shape != (v.shape[0], 1, 1, v.shape[1])):
            raise ValueError('Block operators require a boolean key-validity mask')
        heads = self.width//v.shape[-1]
        image_v = _expanded(v[:, prefix:], heads).flatten(2)
        local = self.features(image_v, height, width)
        text = attend(q[:, :prefix], k, v, mask).flatten(2) if prefix else None
        if self.kind.endswith('cnn_attention'):
            image = local
            if prefix:
                text_mask=None if mask is None else mask[..., :prefix]
                if references is not None:output=appended(q[:,prefix:],k[:,:prefix],v[:,:prefix],regional,references.dense(),text_mask)
                else:output=attend(q[:, prefix:],k[:, :prefix],v[:, :prefix],text_mask) if regional is None else regional_attend(q[:,prefix:],k[:,:prefix],v[:,:prefix],regional[:2],regional[2],text_mask)
                image = image + output.flatten(2)
        else:
            qs, valid, layout = pack(q[:, prefix:], height, width, self.factor, origin)
            ks, _, _ = pack(k[:, prefix:], height, width, self.factor, origin)
            vs, _, _ = pack(v[:, prefix:], height, width, self.factor, origin)
            batch, groups, phases = qs.shape[:3]
            def phase_batch(value):
                return value.transpose(1, 2).reshape(batch*phases, groups, *value.shape[3:])
            qp, kp, vp = map(phase_batch, (qs, ks, vs))
            keys = valid.T[None].expand(batch, -1, -1).reshape(batch*phases, 1, 1, groups)
            if mask is not None and not bool(mask[..., prefix:].all()):
                raise ValueError('Packed image tokens must be unmasked')
            if prefix:
                def repeated(value):
                    return value[:, None].expand(-1, phases, -1, -1, -1).reshape(batch*phases, value.shape[1], *value.shape[2:])
                if type(caption_copies) is not int or caption_copies<1 or prefix%caption_copies:raise ValueError('Caption copies must preserve complete native tokens')
                text_k,text_v=k[:,:prefix:caption_copies],v[:,:prefix:caption_copies]
                kp, vp = torch.cat((repeated(text_k), kp), 1), torch.cat((repeated(text_v), vp), 1)
                text_length=prefix//caption_copies
                pm = v.new_ones(batch, 1, 1, text_length, dtype=torch.bool) if mask is None else mask[..., :prefix:caption_copies]
                pm = pm[:, None].expand(-1, phases, -1, -1, -1).reshape(batch*phases, 1, 1, text_length)
                keys = torch.cat((pm, keys), -1)
            elif not (height % self.factor or width % self.factor
                    or origin[0] % self.factor or origin[1] % self.factor):
                keys = None
            phase_region=None
            if regional is None and references is None:output=attend(qp,kp,vp,keys)
            else:
                def phase_extra(value):
                    value=value[:,::caption_copies]
                    return value[:,None].expand(-1,phases,-1,-1,-1).reshape(batch*phases,value.shape[1],*value.shape[2:])
                if regional is not None:
                    rk,rv,weights=regional
                    gate,_,_=pack(weights[:,:,None],height,width,self.factor,origin)
                    gate=phase_batch(gate).squeeze(-1)
                    phase_region=(phase_extra(rk),phase_extra(rv),gate)
                if references is not None:output=appended(qp,kp,vp,phase_region,references.phases(self.factor),keys)
                else:output=regional_attend(qp,kp,vp,phase_region[:2],phase_region[2],keys)
            result = output.reshape(batch, phases, groups, heads, -1).transpose(1, 2)
            image = unpack(result, layout).flatten(2) + local
        return torch.cat((text, image), 1) if prefix else image

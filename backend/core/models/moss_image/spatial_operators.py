"""Physical operator grid requirements and globally anchored phase coordinates."""
from math import gcd,lcm


def origin_for(coordinates,native_h,native_w,height,width):
    if coordinates is None:return (0,0)
    y,x=coordinates.box.top*height,coordinates.box.left*width
    if y%native_h or x%native_w:raise ValueError('MOSS operator coordinates must align with the physical token grid')
    return y//native_h,x//native_w


def alignment(model):
    spec=getattr(model,'_residual_unet_spec',None) or {};operators=getattr(model,'_block_operators',())
    factors={};height=width=1
    for region in spec.get('regions',()):
        ph,pw=factors.get(region['parent'],(1,1));fh,fw=region['down_factor']
        factors[region['id']]=(ph,pw) if region['id'] in spec.get('phase_regions',()) else (ph*fh,pw*fw)
    up=down=1
    if spec.get('parent_grid'):
        from core.models.components.parent_grid import ParentGrid
        up,down=ParentGrid.read(spec['parent_grid']).ratio
    for operator in operators:
        if operator['kind']!='phase_cnn_attention':continue
        active=[r for r in spec.get('regions',()) if r['start_block']<=operator['block']<r['end_block']]
        ph,pw=factors[active[-1]['id']] if active else (1,1)
        mh,mw=down*ph*operator['factor'],down*pw*operator['factor']
        height,width=lcm(height,mh//gcd(up,mh)),lcm(width,mw//gcd(up,mw))
    return height,width


def validate_grid(model,height,width):
    ah,aw=alignment(model)
    if height%ah or width%aw:raise ValueError(f'MOSS phase CNN requires a packed grid aligned to {ah}x{aw}')

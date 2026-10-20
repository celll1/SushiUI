"""Mean/detail preservation includes trained boundaries, skips and new gradients."""
from copy import deepcopy

import pytest
import torch

from depth_test_models import case
from core.depth.conversion import construct
from core.depth.ports import port_for
from core.rewiring.spec import build_spec, OPERATORS, preview_plan


def source(dtype=torch.float32, hybrid=False, device='cpu'):
    model,forward = case('anima',dtype=dtype,device=device)
    port = port_for('anima')
    spec = build_spec('anima',[dict(name='main',block_count=6)],
        [dict(id='middle',stream='main',parent=None,start_block=2,end_block=4,
              down_factor=[2,2],**dict(OPERATORS,up='nearest',position_policy='parent_average'))],port.config(model))
    if hybrid:
        from core.rewiring.hybrid_spec import build_hybrid_spec
        spec = build_hybrid_spec(spec,stream_widths={'main':24},
            boundaries=[dict(id='boundary',region='middle',rank=4,kernel=3)],
            refiners=[dict(id='local',stream='main',after_block=2,rank=4,kernel=3)],
            skips=[dict(id='skip',stream='main',source_after=2,destination_before=3,rank=4,storage='gpu'),
                   dict(id='outer',stream='main',source_after=0,destination_before=5,rank=4,storage='gpu')])
    spec = dict(spec,detail_skip='adaptive_parent_v1')
    port.topology_port().restore_topology(model,spec)
    if hybrid:
        for name,p in model.rewiring_modules.named_parameters():
            if 'expand' in name or 'restore' in name:torch.nn.init.normal_(p,std=.03)
    model.rewiring_detail_gates.regions['middle'].coefficients.data.copy_(torch.tensor([.1,.03,-.02,.04]))
    return model,forward

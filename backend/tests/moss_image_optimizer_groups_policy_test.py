"""Grouping ownership, memory geometry and strict post-merge empty-state contracts."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from core.models.moss_image import optimizer_groups as policy


def config(**changes):return dict(blocks_to_swap=3,num_optimizer_groups=3,optimizer='adamw',gradient_accumulation_steps=1,use_ema=False,**changes)


@pytest.mark.parametrize('key,value',[('num_optimizer_groups',True),('num_optimizer_groups',-1),('blocks_to_swap',0),
 ('block_swap_h2d_only',True),('optimizer','adamw8bit'),('optimizer','paged_adamw'),('gradient_accumulation_steps',2),('use_ema',True)])
def test_invalid_policy_refuses(key,value):
    values=config();values[key]=value
    with pytest.raises(ValueError):policy.validate(values)


@pytest.mark.parametrize('count,ring,accepted',[(1,2,False),(1,3,True),(2,2,False),(3,2,True),(4,1,True),(20,1,True)])
def test_physical_groups_and_required_ring(count,ring,accepted):
    layers=nn.ModuleList([nn.Linear(2,2) for _ in range(4)]);text=nn.Linear(2,2)
    body=list(layers.parameters());outside=list(text.parameters())
    groups=[dict(params=body,lr=.001,component='unet'),dict(params=outside,lr=.003,component='text_encoder')]
    trainer=SimpleNamespace(layer_offload_conductor=SimpleNamespace(layers=layers,swappable=(1,2,3),ring_size=ring),num_optimizer_groups=count)
    if not accepted:
        with pytest.raises(ValueError,match='ring_size'):policy.partitions(trainer,groups)
        return
    shards=policy.partitions(trainer,groups)
    ids=[id(p) for shard in shards for group in shard for p in group['params']]
    assert len(ids)==len(set(ids))==len(body)+len(outside)
    assert set(ids)=={id(p) for p in body+outside} and len(shards)<=count
    assert all(group['lr']==(.001 if group['component']=='unet' else .003) for shard in shards for group in shard)


@pytest.mark.parametrize('preserve',[False,True])
def test_shared_constructor_keeps_legacy_behavior_and_opt_in_components(preserve):
    from core.training.optimizers.fused_optimizer_groups import create_optimizer_groups
    a=nn.Parameter(torch.tensor([1.,2.]));b=nn.Parameter(torch.tensor([3.,4.]));c=nn.Parameter(torch.tensor([5.,6.]))
    groups=[dict(params=[a,b],lr=.01,weight_decay=.12,component='unet'),dict(params=[c],lr=.02,eps=1e-5,component='text_encoder')]
    opts=create_optimizer_groups(groups,'adamw',2,.3,preserve_param_groups=preserve)
    if not preserve:
        assert all(group['lr']==.3 and 'component' not in group for opt in opts for group in opt.param_groups)
        return
    clone=[nn.Parameter(p.detach().clone()) for p in (a,b,c)]
    reference=torch.optim.AdamW([dict(groups[0],params=clone[:2]),dict(groups[1],params=clone[2:])],lr=.3)
    for _ in range(2):
        sum(p.square().sum() for p in (a,b,c)).backward();sum(p.square().sum() for p in clone).backward()
        for opt in opts:opt.step();opt.zero_grad(set_to_none=True)
        reference.step();reference.zero_grad(set_to_none=True)
    for p,q in zip((a,b,c),clone):torch.testing.assert_close(p,q,atol=0,rtol=0)


@pytest.mark.parametrize('damage',[None,'class','names','moment','merges','step','missing_marker'])
def test_empty_reset_requires_complete_ownership(damage):
    model=nn.ModuleList([nn.Linear(2,2),nn.Linear(2,2)])
    opts=[torch.optim.AdamW(block.parameters()) for block in model]
    names={id(p):name for name,p in model.named_parameters()}
    trainer=SimpleNamespace(merge_count=2,optimizer_reset_strategy='full_reset',_moss_relora_last_merge_step=4,_loaded_checkpoint_path='run_step_000004.safetensors',
        _build_ema_param_name_map=lambda:names)
    states=[]
    for opt in opts:
        state=opt.state_dict();state['_sushi_opt_class']=type(opt).__name__
        state['_sushi_param_names']=[[names[id(p)] for p in group['params']] for group in opt.param_groups];states.append(state)
    payload=policy.empty_reset_marker(trainer,4,states);assert payload
    if damage=='class':states[0]['_sushi_opt_class']='Other'
    if damage=='names':states[0]['_sushi_param_names'][0][0]='other'
    if damage=='moment':states[0]['state'][0]={'step':1}
    if damage=='merges':payload[policy.RESET_KEY]['merges']=1
    if damage=='step':payload[policy.RESET_KEY]['step']=3
    if damage=='missing_marker':
        assert not policy.restore_empty_reset(trainer,{},states,opts);return
    if damage:
        with pytest.raises(ValueError):policy.restore_empty_reset(trainer,payload,states,opts)
    else:assert policy.restore_empty_reset(trainer,payload,states,opts)

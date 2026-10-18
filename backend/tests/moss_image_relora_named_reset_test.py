"""ReLoRA intentional empty moments keep exact LR/groups instead of rewarming."""
from copy import deepcopy
from types import SimpleNamespace
import torch
import pytest
from core.models.moss_image.relora_optimizer_reset import KEY,capture,restore
from core.training.base_trainer import BaseTrainer


def fixture():
    def optimizer(parameters,lr):
        return torch.optim.AdamW([dict(params=[parameters[0],parameters[2]],name='body',component='unet',lr=lr),
            dict(params=[parameters[1]],name='caption',component='adapter',lr=lr*2)],weight_decay=.01)
    original=[torch.nn.Parameter(torch.full((2,),.5+i*.1)) for i in range(3)]
    baseline=optimizer(original,.1)
    for p in original:p.grad=torch.ones_like(p)
    baseline.step();baseline.zero_grad(set_to_none=True)
    for p in original[:2]:baseline.state.pop(p)
    state=deepcopy(baseline.state_dict());state['_sushi_opt_class']='AdamW';state['_sushi_param_names']=[['p0','p2'],['p1']]
    trainer=SimpleNamespace(merge_count=1,optimizer_reset_strategy='full_reset',_moss_relora_last_merge_step=6,
        _moss_relora_restored_merges=1,_loaded_checkpoint_path='run_step_000008.safetensors',
        _optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param)
    payload={};payload.update(capture(trainer,8,[state]))
    parameters=[torch.nn.Parameter(p.detach().clone()) for p in original]
    resumed=optimizer(parameters,0.)
    trainer._build_ema_param_name_map=lambda:{id(p):f'p{i}' for i,p in enumerate(parameters)}
    return trainer,payload,state,baseline,resumed,original,parameters


@pytest.mark.parametrize("has_last",[True,False])
def test_partial_reset_preserves_mixed_group_lr_and_exact_next_update(has_last,monkeypatch):
    trainer,payload,state,baseline,resumed,original,parameters=fixture()
    if not has_last:del trainer._moss_relora_last_merge_step
    from core.training import base_trainer
    checked=[]
    monkeypatch.setattr(base_trainer,"assert_loaded_state_host_resident",lambda owner,optimizers:checked.append(optimizers))
    assert payload[KEY]['empty']==['p0','p1']
    assert restore(trainer,payload,[state],[resumed])
    assert len(resumed.param_groups)==2
    assert checked==[[resumed]] and trainer._moss_relora_last_merge_step==6
    assert [g['lr'] for g in resumed.param_groups]==[.1,.2]
    assert len(resumed.state)==1 and not getattr(trainer,'_optimizer_state_partially_fresh',False)
    for a,b in zip(original,parameters):a.grad=torch.full_like(a,.3);b.grad=torch.full_like(b,.3)
    baseline.step();resumed.step()
    for a,b in zip(original,parameters):torch.testing.assert_close(a,b,atol=0,rtol=0)


@pytest.mark.parametrize('bad',['legacy','step','merges','class','ownership','group','lost_moment','empty'])
def test_reset_proof_rejects_tampering_and_legacy_before_loading(bad):
    trainer,payload,state,_,resumed,_,_=fixture()
    if bad=='legacy':payload.pop(KEY)
    elif bad=='step':payload[KEY]['step']=7
    elif bad=='merges':payload[KEY]['merges']=2
    elif bad=='class':state['_sushi_opt_class']='Other'
    elif bad=='ownership':state['_sushi_param_names'][0].reverse()
    elif bad=='group':state['param_groups'][0]['name']='changed'
    elif bad=='lost_moment':state['state'].clear()
    else:payload[KEY]['empty']=[]
    with pytest.raises(ValueError,match='MOSS'):restore(trainer,payload,[state],[resumed])
    assert not resumed.state


def test_nonreset_and_unmerged_runs_do_not_emit_proof():
    trainer,_,state,_,_,_,_=fixture()
    trainer.merge_count=0;assert capture(trainer,8,[state])=={}
    trainer.merge_count=1;trainer.optimizer_reset_strategy='random_pruning';assert capture(trainer,8,[state])=={}


def test_empty_names_are_preserved_only_for_explicit_moss_reset_proof():
    from core.training.arch.moss_image import MossImageArchHandler
    handler=MossImageArchHandler()
    assert handler.preserve_empty_optimizer_names(None,{KEY:{}})
    assert not handler.preserve_empty_optimizer_names(None,{})

"""Inactive moments and EMA must survive refiner-only training and mode changes."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from core.training.base_trainer import BaseTrainer
from core.training.local_refiner import prepare_optimizer_states, guard_resume_state, restore_ema


class Trainer:
    _build_ema_param_name_map = BaseTrainer._build_ema_param_name_map
    _optimizer_state_entry_fits_param = staticmethod(BaseTrainer._optimizer_state_entry_fits_param)
    _load_optimizer_state_by_parameter_name = BaseTrainer._load_optimizer_state_by_parameter_name

    def __init__(self):
        self.transformer = torch.nn.Module()
        self.transformer.base = torch.nn.Linear(3, 3)
        self.transformer.latent_detail_refiner = torch.nn.Linear(3, 3)
        self.transformer.local_refiner_training_mode = "refiner_only"
        self.transformer.local_refiner_manifest = {"test": True}
        self.log_prefix = "[test]"
        self.local_refiner_newly_attached = True


def named_state(trainer, optimizer):
    result = optimizer.state_dict()
    names = trainer._build_ema_param_name_map()
    result["_sushi_param_names"] = [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    result["_sushi_opt_class"] = type(optimizer).__name__
    return result


def step(optimizer):
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


@pytest.mark.parametrize('source_mode',['joint','refiner_only','base_only'])
def test_detach_retains_base_moments_and_drops_branch_ema(source_mode):
    from core.training.local_refiner import detach, training_state
    trainer=Trainer()
    base=list(trainer.transformer.base.parameters())
    branch=list(trainer.transformer.latent_detail_refiner.parameters())
    joint=torch.optim.AdamW([{'params':base},{'params':branch}],lr=1e-3)
    step(joint)
    saved=named_state(trainer,joint)
    expected={id(p):deepcopy(joint.state[p]) for p in base}
    if source_mode!='joint':
        active=torch.optim.AdamW(branch if source_mode=='refiner_only' else base,lr=1e-3)
        states=prepare_optimizer_states(trainer,[active],[saved])
        assert trainer._load_optimizer_state_by_parameter_name(active,states[0],states[0]['_sushi_param_names'],states[0]['_sushi_param_names'],'test')
        saved=named_state(trainer,active)
    parked=deepcopy(getattr(trainer,'_local_refiner_parked',None))
    shadow={name:torch.ones_like(p) for name,p in trainer.transformer.named_parameters()}
    manifest=deepcopy(trainer.transformer.local_refiner_manifest)
    detach(trainer,trainer.transformer)
    assert not hasattr(trainer.transformer,'latent_detail_refiner')
    assert training_state(trainer) is None
    guard_resume_state(trainer,dict(global_step=4,gradient_accumulation_steps=2,
        local_refiner_state=dict(manifest=manifest,mode=source_mode)))
    with pytest.raises(ValueError,match='optimizer boundary'):
        guard_resume_state(trainer,dict(global_step=3,gradient_accumulation_steps=2))
    optimizer=torch.optim.AdamW(base,lr=1e-3)
    states=prepare_optimizer_states(trainer,[optimizer],[saved],parked)
    assert trainer._load_optimizer_state_by_parameter_name(optimizer,states[0],states[0]['_sushi_param_names'],states[0]['_sushi_param_names'],'test')
    for p in base:
        for key,value in expected[id(p)].items():
            torch.testing.assert_close(optimizer.state[p][key],value,rtol=0,atol=0)
    restore_ema(trainer,shadow)
    assert all('latent_detail_refiner' not in name for name in shadow)
    assert all('latent_detail_refiner' not in name for name in trainer.transformer.state_dict())


def test_default_off_export_cannot_restore_the_removed_anima_branch(tmp_path):
    import json
    from safetensors.torch import save_file
    from backend.tests.anima_local_refiner_test import tiny,equip,call
    from core.models.anima.local_refiner import configure_training
    from core.models.anima.residual_unet import native_config
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.components.local_refiner import metadata_for
    from core.models.components.spatial_swap import artifact_metadata
    model=equip(tiny()).eval()
    torch.nn.init.normal_(model.latent_detail_refiner.out.weight,std=.01)
    trainer=SimpleNamespace(transformer=model,config={},trains_base_weights=True,
        train_unet=True,model_path=str(tmp_path/'source.safetensors'))
    configure_training(trainer)
    assert not hasattr(model,'latent_detail_refiner') and metadata_for(model)=={}
    path=tmp_path/'detached.safetensors'
    save_file({'net.'+name:value.contiguous() for name,value in model.state_dict().items()},str(path),
        metadata=dict(artifact_metadata(model),transformer_config=json.dumps(native_config(model))))
    restored=load_anima_dit(str(path),dtype=torch.float32,device='cpu')
    assert not hasattr(restored,'latent_detail_refiner')
    args=(torch.randn(1,4,1,8,8),torch.tensor([.4]),torch.randn(1,3,12))
    torch.testing.assert_close(call(restored,*args),call(model,*args),rtol=0,atol=0)


def test_refiner_only_round_trip_restores_frozen_moments_and_counters(tmp_path):
    trainer = Trainer()
    base = list(trainer.transformer.base.parameters())
    branch = list(trainer.transformer.latent_detail_refiner.parameters())
    original = torch.optim.AdamW(base, lr=1e-3)
    step(original)
    expected = {id(p): deepcopy(original.state[p]) for p in base}
    frozen_values = [p.detach().clone() for p in base]
    live = torch.optim.AdamW(branch, lr=1e-3)
    states = prepare_optimizer_states(trainer, [live], [named_state(trainer, original)])
    assert len(trainer._local_refiner_parked["entries"]) == len(base)
    assert trainer._load_optimizer_state_by_parameter_name(
        live, states[0], states[0]["_sushi_param_names"], states[0]["_sushi_param_names"], "test")
    step(live)
    for saved, parameter in zip(frozen_values, base):
        assert torch.equal(saved, parameter)
    path = tmp_path / "state.pt"
    torch.save(dict(active=named_state(trainer, live), parked=trainer._local_refiner_parked), path)
    loaded = torch.load(path, weights_only=True)
    trainer.local_refiner_newly_attached = False
    trainer.transformer.local_refiner_training_mode = "joint"
    joint = torch.optim.AdamW([{"params": base}, {"params": branch}], lr=1e-3)
    prepared = prepare_optimizer_states(trainer, [joint], [loaded["active"]], loaded["parked"])
    assert trainer._local_refiner_parked["entries"] == {}
    assert trainer._load_optimizer_state_by_parameter_name(
        joint, prepared[0], prepared[0]["_sushi_param_names"], prepared[0]["_sushi_param_names"], "test")
    for parameter in base:
        for key, value in expected[id(parameter)].items():
            torch.testing.assert_close(joint.state[parameter][key], value, rtol=0, atol=0)
    for parameter in branch:
        assert joint.state[parameter]["step"] == 1


def test_transition_refuses_pending_gradients_but_same_mode_preserves_them():
    trainer = Trainer()
    state = dict(global_step=4, gradient_accumulation_steps=2, occurrence_gradients={"parameter_count": 1})
    with pytest.raises(ValueError, match="pending gradients"):
        guard_resume_state(trainer, state)
    state.pop("occurrence_gradients")
    guard_resume_state(trainer, state)
    trainer.local_refiner_newly_attached = False
    state["local_refiner_state"] = dict(mode="refiner_only", manifest=trainer.transformer.local_refiner_manifest)
    state["occurrence_gradients"] = {"parameter_count": 1}
    guard_resume_state(trainer, state)
    trainer.transformer.local_refiner_training_mode = "joint"
    with pytest.raises(ValueError, match="pending gradients"):
        guard_resume_state(trainer, state)


def test_ema_keeps_inactive_base_shadows_and_updates_only_live_branch():
    trainer = Trainer()
    trainer.transformer.base.requires_grad_(False)
    trainer.ema_shadow = {}
    trainer._ema_param_order = []
    shadows = {name: torch.ones_like(p)*.123 for name, p in trainer.transformer.named_parameters()}
    shadows = {"transformer."+name: value for name, value in shadows.items()}
    restore_ema(trainer, shadows)
    original = {name: value.clone() for name, value in shadows.items()}
    trainer.use_ema, trainer.ema_update_every, trainer.ema_decay, trainer.ema_device = True, 1, .9, "cpu"
    trainer._ema_step_counter = 0
    BaseTrainer._update_ema(trainer)
    for name in shadows:
        if ".base." in name:
            assert torch.equal(trainer.ema_shadow[name], original[name])
        else:
            assert not torch.equal(trainer.ema_shadow[name], original[name])


def test_wrong_optimizer_class_is_refused_before_state_relocation():
    trainer = Trainer()
    original = torch.optim.AdamW(trainer.transformer.base.parameters(), lr=1e-3)
    step(original)
    live = torch.optim.SGD(trainer.transformer.latent_detail_refiner.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="optimizer algorithm"):
        prepare_optimizer_states(trainer, [live], [named_state(trainer, original)])

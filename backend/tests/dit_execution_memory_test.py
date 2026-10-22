"""Execution-scoped calibration and topology-aware recomputation preserve training."""
from copy import deepcopy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
torch.set_num_threads(1)

from core.memory_management.activation_dispatcher import ActivationDispatcher
from core.rewiring.checkpoint_policy import checkpoint_indices
from core.training.activation_workload import ActivationWorkload, dispatcher_key


def test_fine_grid_selection_uses_the_same_count_instead_of_a_prefix():
    topology = dict(regions=[dict(stream='main', start_block=6, end_block=22, down_factor=[2,2])])
    selected = checkpoint_indices(28,24,topology,policy='token_grid')
    assert len(selected) == 24
    assert set(range(6)).union(range(22,28)).issubset(selected)
    assert checkpoint_indices(28,24,topology,policy='prefix') == tuple(range(24))
    assert checkpoint_indices(28,16,topology,policy='token_grid') == tuple(range(10))+tuple(range(22,28))


def test_nested_and_flat_grids_have_deterministic_checkpoint_order():
    topology = dict(regions=[dict(stream='main',start_block=1,end_block=7,down_factor=[2,2]),
                            dict(stream='main',start_block=3,end_block=5,down_factor=[2,2])])
    assert checkpoint_indices(8,4,topology,policy='token_grid') == (0,1,2,7)
    assert checkpoint_indices(8,4,policy='token_grid') == (0,1,2,3)
    assert checkpoint_indices(8,0,topology,policy='token_grid') == ()
    with pytest.raises(ValueError):
        checkpoint_indices(8,True,topology)


def test_sequential_traffic_cannot_overwrite_a_measured_base_with_its_sum():
    dispatcher = ActivationDispatcher(budget_gb=48)
    dispatcher.record(96,96,4,'base',peak_gb=20,resident_gb=12)
    dispatcher.record(96,96,4,'offload',peak_gb=16,resident_gb=12,
                      offloaded_gb=8,recover_base_from_offload=False)
    assert dispatcher.base_act(96,96,4) == 8
    assert dispatcher.decide(96,96,4,10) == 'fast'


def test_full_and_region_predictors_do_not_share_calibration():
    from core.training.base_trainer import BaseTrainer
    owner = SimpleNamespace(activation_dispatch_seed_coef=24e-6, activation_dispatch_margin_gb=1,
        activation_dispatch_residual_frac=.85,activation_dispatch_threshold_mb=4)
    full = ActivationWorkload(96,96,1,4,'full')
    region = ActivationWorkload(80,96,1,4,'region',sequential=True)
    a = BaseTrainer._activation_dispatcher_for_family(owner,'image',48,full)
    b = BaseTrainer._activation_dispatcher_for_family(owner,'image',48,region)
    a.record(96,96,4,'base',peak_gb=20,resident_gb=12)
    assert a is not b and not b.use_cross_bucket_fit
    assert dispatcher_key([0]*9+['image',region.registry_key('image')]) == ('image','region')


def test_sequential_lowered_threshold_and_oom_sentinel_do_not_measure_default_savings():
    dispatcher = ActivationDispatcher(budget_gb=48)
    dispatcher.record(96,96,4,'base',peak_gb=20,resident_gb=12)
    dispatcher.record(96,96,4,'offload',peak_gb=16,resident_gb=12,
        offloaded_gb=8,recover_base_from_offload=False,measured_threshold_bytes=256*1024)
    assert not dispatcher._offload_cache and not dispatcher._offloaded_act_cache
    dispatcher.mark_overflow(96,96,4)
    dispatcher.record(96,96,4,'offload',peak_gb=16,resident_gb=12,
        offloaded_gb=8,recover_base_from_offload=False)
    assert not dispatcher._offload_cache and dispatcher.base_act(96,96,4) == 1e6
    assert dispatcher.decide(96,96,4,6)=='offload'
    assert dispatcher.decide(96,96,4,3)=='escalate'
    dispatcher.mark_overflow(96,96,4)
    assert not dispatcher._offloaded_act_cache


def test_api_default_and_config_preserve_explicit_checkpoint_placement():
    from api.param_defaults import TRAINING_DEFAULTS
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import _build_train_section
    assert TrainingRunCreateRequest.model_fields['dit_gradient_checkpointing_policy'].default == TRAINING_DEFAULTS['dit_gradient_checkpointing_policy']
    values=dict(training_method='full_finetune',train_unet=True,dit_gradient_checkpointing_policy='token_grid')
    for architecture in ('anima','qwen_image_21','ming_image_01','moss_image'):
        section=_build_train_section(values,total_steps=1,epochs=None,train_unet=True,train_text_encoder=False,arch=architecture)
        assert section['dit_gradient_checkpointing_policy']=='token_grid'
    with pytest.raises(ValueError,match='unsupported'):
        _build_train_section(values,total_steps=1,epochs=None,train_unet=True,train_text_encoder=False,arch='sdxl')


def test_anima_memory_view_is_the_largest_halo_region_and_leaves_inputs_untouched():
    from core.models.anima.partition_training import activation_workload,training_plan
    topology = dict(regions=[])
    model = SimpleNamespace(_residual_unet_spec=topology, model_channels=24,
                            blocks=[SimpleNamespace(gradient_checkpoint_mode='standard') for _ in range(4)])
    owner = SimpleNamespace(config=dict(dit_partition_training_enabled=True,dit_partition_mode='fixed',
        dit_partition_fixed_count=2,dit_partition_halo_tokens=2),transformer=model)
    clean = torch.randn(4,64,48,80)
    before = clean.clone()
    plan = training_plan(owner,clean)
    workload = activation_workload(owner,clean)
    assert workload.sequential and workload.height*workload.width == 4*plan.largest_input_tokens
    assert workload.batch == 4 and clean.shape == before.shape and torch.equal(clean,before)
    owner.config['dit_partition_training_enabled'] = False
    full = activation_workload(owner,clean)
    assert not full.sequential and full.scope != workload.scope and (full.height,full.width)==(48,80)


@pytest.mark.parametrize('rewired',[False,True])
def test_qwen_token_grid_recomputation_preserves_output_and_gradients(rewired):
    from hybrid_qwen_test import model_and_spec
    from qwen_partition_full_checkpoint_test import _forward
    from core.models.qwen_image_21.residual_unet import restore_topology
    torch.manual_seed(317)
    original,spec,_=model_and_spec()
    if rewired:restore_topology(original,spec)
    current=deepcopy(original)
    current.enable_gradient_checkpointing()
    current._training_gradient_checkpointing_policy='token_grid'
    current._training_gradient_checkpointing_blocks=3
    calls=[];checkpoint=current._gradient_checkpointing_func
    def capture(block,*args,**kwargs):
        calls.append(next(i for i,value in enumerate(current.transformer_blocks) if value is block))
        return checkpoint(block,*args,**kwargs)
    current._gradient_checkpointing_func=capture
    grid=torch.randn(1,8,12,8);results=[]
    for model in (original,current):
        value=_forward(model,grid)
        value.square().mean().backward();results.append(value)
    expected=checkpoint_indices(6,3,spec if rewired else None,policy='token_grid')
    assert calls==list(expected)
    torch.testing.assert_close(*results,rtol=0,atol=0)
    for (_,a),(_,b) in zip(original.named_parameters(),current.named_parameters()):
        assert (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,rtol=1e-5,atol=1e-7)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('partitioned',[False,True])
def test_real_anima_token_grid_checkpointing_preserves_outputs_and_all_gradients(partitioned):
    from core.models.anima.anima_models import Anima
    from core.models.anima.residual_unet import restore_topology,native_config
    from core.models.anima.checkpointing import configure,partition_scope
    from core.rewiring.spec import build_spec,OPERATORS
    torch.manual_seed(315)
    original = Anima(max_img_h=32,max_img_w=32,max_frames=1,in_channels=4,out_channels=4,
        model_channels=24,num_blocks=7,num_heads=2,mlp_ratio=1.,crossattn_emb_channels=12,
        use_adaln_lora=True,adaln_lora_dim=8,use_llm_adapter=False)
    with torch.no_grad():
        for parameter in original.parameters():
            if parameter.ndim>=2: parameter.normal_(0,.02)
    topology = build_spec('anima',[dict(name='main',block_count=7)],
        [dict(id='middle',stream='main',parent=None,start_block=1,end_block=6,
              down_factor=[2,2],**OPERATORS)],native_config(original))
    restore_topology(original,topology)
    current = deepcopy(original)
    current.enable_gradient_checkpointing()
    config = dict(dit_gradient_checkpointing_policy='token_grid',dit_gradient_checkpointing_blocks=3,
                  dit_partition_gradient_checkpointing_blocks=4)
    configure(current,config)
    before = [block.gradient_checkpoint_mode for block in current.blocks]
    assert before[-1] == 'standard'
    x,text = torch.randn(2,4,1,16,16),torch.randn(2,3,12)
    results = []
    for model in (original,current):
        scope = partition_scope(model,config) if partitioned else __import__('contextlib').nullcontext()
        with scope:
            value = model(x,torch.tensor([.2,.7]),text,padding_mask=torch.zeros(2,1,16,16))
            value.square().mean().backward()
            results.append(value)
    torch.testing.assert_close(*results,rtol=0,atol=0)
    for (_,a),(_,b) in zip(original.named_parameters(),current.named_parameters()):
        assert (a.grad is None)==(b.grad is None)
        if a.grad is not None: torch.testing.assert_close(a.grad,b.grad,rtol=1e-5,atol=1e-7)
    assert before == [block.gradient_checkpoint_mode for block in current.blocks]
    assert not torch.cuda.is_initialized()

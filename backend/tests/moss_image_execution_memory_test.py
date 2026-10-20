"""MOSS memory scopes and public checkpoint placement preserve execution."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.execution_memory import activation_workload
from moss_image_checkpoint_options_test import model


def test_region_memory_uses_largest_halo_and_separates_full_canvas_and_owners():
    from core.models.moss_image.partition import training_plan
    current=model('residual')
    trainer=SimpleNamespace(transformer=current,config=dict(dit_partition_training_enabled=True,
        dit_partition_mode='fixed',dit_partition_fixed_count=2,dit_partition_halo_tokens=2))
    states=torch.randn(2,8,12,20);before=states.clone()
    plan=training_plan(trainer,states)
    view=activation_workload(trainer,states)
    assert view.sequential and view.height*view.width==plan.largest_input_tokens
    assert view.batch==2 and torch.equal(states,before)
    for key,value in [('train_vision_encoder',True),('dit_gradient_checkpointing_policy','token_grid')]:
        trainer.config[key]=value
        assert activation_workload(trainer,states).scope!=view.scope
        del trainer.config[key]
    current._training_gradient_checkpointing_blocks=1
    assert activation_workload(trainer,states).scope!=view.scope
    del current._training_gradient_checkpointing_blocks
    trainer.config['dit_partition_training_enabled']=False
    full=activation_workload(trainer,states)
    assert not full.sequential and full.scope!=view.scope and (full.height,full.width)==(12,20)
    trainer.config['dit_partition_training_enabled']=True
    assert activation_workload(trainer,torch.zeros(2,8,12,24)).scope!=view.scope
    assert not torch.cuda.is_initialized()


def test_partition_count_restores_without_changing_policy_and_swap_tail_is_mandatory():
    from core.models.ming_image_01.checkpointing import partition_scope
    current=model('residual');current.enable_gradient_checkpointing()
    current._training_gradient_checkpointing_policy='token_grid'
    current._training_gradient_checkpointing_blocks=2
    assert [i for i in range(4) if current._should_checkpoint_block(i)]==[0,3]
    with partition_scope(current,dict(dit_partition_gradient_checkpointing_blocks=1)):
        assert [i for i in range(4) if current._should_checkpoint_block(i)]==[0]
    assert [i for i in range(4) if current._should_checkpoint_block(i)]==[0,3]
    current._layer_offload_conductor=SimpleNamespace(swappable=(2,),_closed=False)
    assert [i for i in range(4) if current._should_checkpoint_block(i)]==[0,2,3]
    current.eval();assert not any(current._should_checkpoint_block(i) for i in range(4))


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_checkpoint_policy_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,checkpoint_blocks=1,
        extra_training_options=dict(dit_gradient_checkpointing_policy='token_grid',
            dit_gradient_checkpointing_blocks=1,dit_partition_gradient_checkpointing_blocks=2))


@pytest.mark.parametrize('profile',['residual','gated','hybrid','nested','anisotropic'])
def test_token_grid_partitions_match_independent_outputs_and_gradients(profile):
    from moss_image_unet_partition_test import model as unet_model,independent
    from moss_image_partition_test import owner
    from core.models.moss_image.partition import execute,training_plan
    torch.manual_seed(725)
    actual=unet_model(profile,True);reference=deepcopy(actual)
    actual.enable_gradient_checkpointing()
    actual._training_gradient_checkpointing_policy='token_grid'
    trainer=owner(actual,dict(dit_partition_fixed_count=2,dit_partition_halo_tokens=1,
        dit_partition_gradient_checkpointing_blocks=2,dit_gradient_checkpointing_policy='token_grid'))
    args=[torch.randn(2,8,8,12,requires_grad=True),torch.tensor([200.,600.],requires_grad=True),
        torch.randn(2,5,16,requires_grad=True)]
    copies=[value.detach().clone().requires_grad_() for value in args]
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    output=execute(trainer,*args,mask)
    expected,_=independent(reference,*copies,mask,training_plan(trainer,args[0]),global_summary=True)
    torch.testing.assert_close(output,expected,atol=3e-6,rtol=1e-5)
    output.square().mean().backward();expected.square().mean().backward()
    for left,right in zip(args,copies):torch.testing.assert_close(left.grad,right.grad,atol=3e-6,rtol=1e-4)
    for (name,left),(other,right) in zip(actual.named_parameters(),reference.named_parameters()):
        assert name==other and (left.grad is None)==(right.grad is None)
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=3e-6,rtol=1e-4,msg=name)
    assert actual._training_gradient_checkpointing_policy=='token_grid'
    assert not hasattr(actual,'_training_gradient_checkpointing_blocks')
    assert not torch.cuda.is_initialized()

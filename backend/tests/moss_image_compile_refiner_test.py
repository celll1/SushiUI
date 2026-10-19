"""Compiled native blocks with eager full-canvas refiners and physical-grid replay."""
from copy import deepcopy
import pytest
import torch
from moss_image_compile_test import backend,owner
from core.models.moss_image.training_compile import configure


@pytest.mark.parametrize('profile',['native','gated','parent_hybrid'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('partitioned',[False,True])
def test_actual_aot_refiner_all_gradients(monkeypatch,profile,mode,partitioned,*,dtype=torch.float32):
    from moss_image_partition_refiner_test import factory
    from moss_image_local_refiner_test import codec
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    from core.models.moss_image.partition import execute
    from moss_image_partition_test import owner as tiled_owner
    graphs,calls=backend(monkeypatch);torch.manual_seed(41)
    declaration=read_vae_declaration(native_metadata(codec()))
    reference=factory(profile,True,declaration,mode,dtype);value=factory(profile,True,declaration,mode,dtype)
    value.load_state_dict(reference.state_dict());configure(owner(value,dynamic=False))
    left=[torch.randn(2,8,4,6,dtype=dtype,requires_grad=True),torch.tensor([200.,600.],requires_grad=True),torch.randn(2,5,16,dtype=dtype,requires_grad=True)]
    right=[tensor.detach().clone().requires_grad_() for tensor in left]
    mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    def run(model,values):
        if not partitioned:return model(*values,mask).sample
        trainer=tiled_owner(model,dict(dit_partition_fixed_count=2,dit_partition_halo_tokens=1,dit_partition_gradient_checkpointing_blocks=1))
        return execute(trainer,*values,mask)
    expected=run(reference,left);actual=run(value,right)
    atol=.002 if dtype==torch.bfloat16 else 3e-6;rtol=.03 if dtype==torch.bfloat16 else 2e-4
    torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol)
    expected.float().square().mean().backward();actual.float().square().mean().backward()
    for a,b in zip(left,right):
        assert (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=atol,rtol=rtol)
    for name,p in reference.named_parameters():
        q=dict(value.named_parameters())[name];assert (p.grad is None)==(q.grad is None),name
        if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=atol,rtol=rtol,msg=name)
    assert all(p.dtype==torch.float32 for p in value.latent_detail_refiner.parameters())
    assert graphs and all(entry['status']=='executed' for entry in value._moss_compile_report['blocks'].values())
    assert not any('_orig_mod' in name for name in value.state_dict())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('partitioned',[False,True])
def test_bf16_parent_refiner_all_gradients(monkeypatch,mode,partitioned):
    test_actual_aot_refiner_all_gradients(monkeypatch,'parent_hybrid',mode,partitioned,dtype=torch.bfloat16)

@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('compile_mode',['default','reduce-overhead','max-autotune','max-autotune-no-cudagraphs'])
def test_policy_accepts_resident_full_refiner(mode,compile_mode):
    from core.models.moss_image.local_refiner import validate_options
    from moss_image_local_refiner_training_test import OPTIONS
    validate_options(dict(OPTIONS,training_method='full_finetune',latent_refiner_training_mode=mode,torch_compile=compile_mode))


@pytest.mark.parametrize('change',[dict(training_method='lora'),dict(train_unet=False),dict(blocks_to_swap=1,block_swap_h2d_only=True),
 dict(torch_compile_dynamic='auto'),dict(repa_enable=True,latent_refiner_training_mode='refiner_only')])
def test_policy_keeps_ownership_and_streaming_refusals(change):
    from core.models.moss_image.local_refiner import validate_options
    from moss_image_local_refiner_training_test import OPTIONS
    config=dict(OPTIONS,training_method='full_finetune',torch_compile='default');config.update(change)
    with pytest.raises(ValueError):validate_options(config)

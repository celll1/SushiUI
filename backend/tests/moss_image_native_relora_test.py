"""Native MOSS ReLoRA learns structural payloads without equipped Full sources."""
import pytest
import torch
from copy import deepcopy
import moss_image_frozen_text_execution_test as shared
from moss_image_native_structural_adapter_test import native_source


FIXED_CASES=[('gated','cpu',False),('hybrid','partition_swap',False),('hybrid','partition_aot',False),
    ('residual','partition_swap',False),('gated','cpu',True),('hybrid','partition_swap',True),
    ('hybrid','partition_aot',True),('hybrid','partition_swap_aot',False),
    ('gated_hybrid','cpu',False),('gated_hybrid','partition_swap',False)]


def native(root,profile,packed=False):
    spec=native_source(root,'gated' if profile=='gated_hybrid' else profile,packed)
    if profile=='gated_hybrid':
        from core.rewiring.hybrid_spec import default_hybrid_spec
        from core.models.moss_image.model import load_transformer
        model=load_transformer(root/'base',dtype=torch.float32)
        spec=default_hybrid_spec(spec,{'main':model.config.dim})
    return spec


@pytest.mark.parametrize('profile,kind,packed',FIXED_CASES)
def test_native_structural_relora_fixed_qwen_learning_resume_generation(tmp_path,monkeypatch,profile,kind,packed):
    original_source=shared.source;original_owner=shared.owner;specs={}
    def source(root,profile,packed=False):
        with monkeypatch.context() as context:
            context.setattr(shared,'source',original_source)
            specs[root]=native(root,profile,packed)
    def owner(root,folder,method,path,kind,*,override=None,**kwargs):
        if packed and method=='lora':method='relora'
        config=dict(dit_rewiring_mode='configure',dit_rewiring_spec=specs[root],
            full_finetune_dequantize_int8_base=packed and method=='relora')
        config.update(override or {})
        return original_owner(root,folder,method,path,kind,override=config,**kwargs)
    monkeypatch.setattr(shared,'source',source)
    monkeypatch.setattr(shared,'owner',owner)
    shared.test_fixed_qwen_structural_updates_match_resident_and_resume_without_seed(tmp_path,monkeypatch,profile,'relora',kind,packed)


@pytest.mark.parametrize('profile,packed,role',[
    ('gated',False,'dit'),('gated',False,'joint'),('hybrid',False,'dit'),('hybrid',False,'joint'),
    ('gated',True,'dit'),('hybrid',True,'joint'),('gated_hybrid',False,'joint'),('gated_hybrid',True,'dit')])
def test_native_owned_structure_and_moments_survive_linear_merge(tmp_path,monkeypatch,profile,packed,role):
    import moss_image_structural_relora_test as structural
    import moss_image_relora_accumulation_test as accumulation
    original_owner=accumulation.owner;specs={}
    def source(root,profile,packed):specs[root]=native(root,profile,packed)
    def owner(root,*args,extra=None,**kwargs):
        config=dict(dit_rewiring_mode='configure',dit_rewiring_spec=specs[root])
        config.update(extra or {})
        return original_owner(root,*args,extra=config,**kwargs)
    monkeypatch.setattr(structural,'source',source)
    monkeypatch.setattr(accumulation,'owner',owner)
    structural.test_actual_structural_relora_continuation(tmp_path,monkeypatch,profile,packed,role,2,3,4)


@pytest.mark.parametrize('profile',['residual','gated','hybrid'])
def test_native_configured_resume_can_inherit_adapter_topology(tmp_path,profile):
    from moss_image_relora_accumulation_test import owner
    from moss_image_control_training_test import dataset,train
    spec=native(tmp_path,profile)
    baseline=owner(tmp_path,tmp_path/'run','dit',gas=1,extra=dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec))
    items=dataset(tmp_path);train(baseline,items,total_steps=3,save_every_n_steps=3)
    resumed=owner(tmp_path,baseline.output_dir,'dit',gas=1,resume='latest')
    assert resumed.transformer._residual_unet_spec==spec
    assert resumed.config['dit_rewiring_mode']=='configure'
    for key,value in baseline.transformer.state_dict().items():
        torch.testing.assert_close(value,resumed.transformer.state_dict()[key],atol=2e-6,rtol=2e-6)
    train(resumed,items,total_steps=4,resume='latest')
    assert resumed._optimizer_update_step==4

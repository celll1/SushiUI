"""Patch-only Iris keeps RGB samplers and actual region trainer continuation."""
from dataclasses import asdict
import importlib
from contextlib import nullcontext
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_partition_swap_test import emulate_cuda_contract


@pytest.fixture(autouse=True)
def cpu_math_attention():
    from torch.nn.attention import SDPBackend,sdpa_kernel
    with sdpa_kernel(SDPBackend.MATH):yield


def packages(monkeypatch):
    import iris_3b_rewiring_test as topology
    import iris_3b_partition_training_test as cases
    from core.models.iris_3b.vendor.models import IrisDiT
    from core.models.iris_3b.residual_unet import streams
    from core.models.iris_3b.loader import save_model
    from core.rewiring.spec import build_spec
    original=topology.fixture;setup=cases.setup
    def fixture():
        _,cfg,spec=original();cfg.model.pixel.enabled=False
        model=IrisDiT(cfg.model);torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
        spec=build_spec('iris_3b',streams(cfg.model),[region for region in spec['regions'] if region['stream']=='main'],asdict(cfg.model))
        assert model.pixel_blocks is None and cfg.model.pixel.depth>0
        return model,cfg,spec
    def create(*args,**kwargs):
        owner,data,root=setup(*args,**kwargs);owner.cleanup()
        model,cfg,_=fixture();save_model(model,cfg,root)
        return owner,data,root
    monkeypatch.setattr(topology,'fixture',fixture)
    monkeypatch.setattr(cases,'setup',create)


def observe(monkeypatch,method,swap):
    module=importlib.import_module('core.training.full_parameter_trainer' if method=='full_finetune' else 'core.training.lora_trainer')
    name='FullParameterTrainer' if method=='full_finetune' else 'LoRATrainer';original=getattr(module,name);owners=[]
    def create(**kwargs):
        if swap and kwargs.get('train_config',{}).get('dit_partition_training_enabled'):kwargs['blocks_to_swap']=3
        owner=original(**kwargs)
        if not kwargs.get('train_config',{}).get('dit_partition_training_enabled'):return owner
        owners.append(owner);train=owner.train
        def run(*args,**kwargs):
            assert owner.transformer.pixel_blocks is None
            result=train(*args,**kwargs)
            from core.models.iris_3b.loader import load_model
            from core.models.iris_3b.lora import generation_adapters
            from core.models.iris_3b.runtime import sample,IrisCancelled
            checkpoint=sorted(owner.output_dir.glob('*step_*.safetensors'))[-1]
            states={item:item.training for item in owner.transformer.modules()}
            try:
                with torch.random.fork_rng(devices=[]),torch.no_grad():
                    owner.transformer.eval()
                    inference,cfg=load_model(checkpoint if method=='full_finetune' else owner.model_path,dtype=torch.float32);inference.eval()
                    assert inference.pixel_blocks is None
                    before={key:value.detach().clone() for key,value in inference.state_dict().items()}
                    positive=owner.iris_3b_encoder.encode(['red fox']);negative=owner.iris_3b_encoder.encode(['blue bird'])
                    scope=generation_adapters(inference,[dict(path=str(checkpoint),strength=1.)],resolve_path=str) if method=='lora' else nullcontext()
                    with scope:
                        for sampler in ['euler','heun','dpmpp_2m']:
                            settings=dict(height=16,width=24,steps=3,cfg_scale=3.,seed=17,device='cpu',sampler=sampler)
                            expected=sample(owner.transformer,owner.iris_3b_config,positive,negative,**settings)
                            actual=sample(inference,cfg,positive,negative,**settings)
                            torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
                            source=torch.rand(1,3,16,24)*2-1;mask=torch.zeros(1,1,16,24);mask[:,:,:,8:16]=1
                            zero=sample(inference,cfg,positive,negative,source=source,strength=0,**settings)
                            torch.testing.assert_close(zero,source,rtol=0,atol=0)
                            masked=sample(inference,cfg,positive,negative,source=source,mask=mask,strength=.7,**settings)
                            keep=(mask==0).expand_as(source)
                            assert torch.equal(masked[keep],source[keep]) and torch.isfinite(masked).all()
                        with pytest.raises(IrisCancelled):
                            sample(inference,cfg,positive,negative,cancelled=lambda:True,**settings)
                    assert set(inference.state_dict())==set(before)
                    for key,value in inference.state_dict().items():torch.testing.assert_close(value,before[key],rtol=0,atol=0)
            finally:
                for item,training in states.items():item.training=training
            return result
        owner.train=run
        return owner
    monkeypatch.setattr(module,name,create)
    return owners


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('profile,swap,folded',[('native',False,False),('residual',False,False),
    ('hybrid',False,False),('native',True,False),('residual',True,False),('native',True,True)])
def test_patch_only_region_crop_regularization_save_resume_and_rgb_samplers(tmp_path,monkeypatch,method,profile,swap,folded):
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual
    from iris_3b_partition_crop_loss_test import spy_actual_crop
    from iris_3b_partition_regularization_test import spy_regularizers
    packages(monkeypatch);owners=observe(monkeypatch,method,swap)
    active=emulate_cuda_contract(monkeypatch) if swap else []
    crop=spy_actual_crop(monkeypatch);regular=spy_regularizers(monkeypatch,(32,32))
    options=dict(blocks_to_swap=3 if swap else 0,block_swap_h2d_only=False,
        regularization_type='both',snr_penalty_mode='abs',energy_penalty_mode='abs',
        crop_decode_loss_enable=True,crop_decode_loss_weight=.2,crop_decode_loss_metric='mse',
        crop_decode_loss_out_cells=8,crop_decode_loss_snr_range='')
    if folded:options.update(blockskip_enable=True,blockskip_front=1,blockskip_back=0)
    actual(tmp_path,monkeypatch,method,profile,4,extra_options=options)
    assert len(owners)==3 and crop and any(value>0 for value in crop)
    assert all(values and any(value>0 for value in values) for values in regular.values())
    if swap:
        assert len(active)==3 and all(c.num_layers==4 and c.blocks_to_swap==3 for c in active)
        assert all(c.engine.stats().d2h_bytes>0 and not c.engine.active for c in active)
    assert not torch.cuda.is_initialized()

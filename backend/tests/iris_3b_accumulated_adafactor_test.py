"""Accumulated Iris Swap uses whole-optimizer Adafactor updates and resume."""
import importlib
import pytest
from iris_3b_full_trainer_test import cpu_threads


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('profile,regions',[('native',True),('residual',True),('hybrid',True),('hybrid',False)])
def test_actual_adafactor_swap_mnt_gas_save_resume(tmp_path,monkeypatch,method,profile,regions):
    from iris_3b_partition_swap_test import emulate_cuda_contract
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual
    active=emulate_cuda_contract(monkeypatch)
    module=importlib.import_module('core.training.full_parameter_trainer' if method=='full_finetune' else 'core.training.lora_trainer')
    name='FullParameterTrainer' if method=='full_finetune' else 'LoRATrainer';original=getattr(module,name)
    owners=[]
    def construct(**kwargs):
        kwargs['blocks_to_swap']=1
        kwargs['train_config']=dict(kwargs.get('train_config',{}),optimizer='adafactor')
        owner=original(**kwargs)
        if owner.config.get('dit_partition_training_enabled') or (getattr(owner.transformer,'_residual_unet_spec',None) or {}).get('method')=='hybrid_unet_ssdit':
            owners.append(owner);train=owner.train
            def run(*args,**kw):
                kw['optimizer_type']='adafactor'
                result=train(*args,**kw)
                assert type(owner.optimizer).__name__=='Adafactor'
                assert not getattr(owner,'use_fused_backward',False) and getattr(owner,'fused_optimizer_groups',None) is None
                assert owner.optimizer.state
                return result
            owner.train=run
        return owner
    monkeypatch.setattr(module,name,construct)
    actual(tmp_path,monkeypatch,method,profile,4,extra_options=dict(blocks_to_swap=1,
        block_swap_h2d_only=False,dit_partition_training_enabled=regions,optimizer='adafactor'))
    assert len(owners)==3 and active and all(c.engine.stats().d2h_bytes>0 for c in active)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('regions',[False,True])
def test_public_adafactor_hybrid_control_continuation(tmp_path,monkeypatch,kind,regions):
    from iris_3b_partition_control_swap_continuation_test import test_packed_control_swap_repa_crop_optimizer_rng_continuation as actual
    import iris_3b_control_runner_test as runner
    original=runner.runner_constructor;owners=[]
    def constructor(*args,**kwargs):
        owner,result=original(*args,**kwargs);owners.append(owner)
        assert owner.config['optimizer']=='adafactor'
        train=owner.train
        def run(*args,**kw):
            kw['optimizer_type']='adafactor'
            value=train(*args,**kw)
            assert type(owner.optimizer).__name__=='Adafactor' and owner.optimizer.state
            assert not getattr(owner,'use_fused_backward',False) and getattr(owner,'fused_optimizer_groups',None) is None
            return value
        owner.train=run
        return owner,result
    monkeypatch.setattr(runner,'runner_constructor',constructor)
    actual(tmp_path,monkeypatch,'int8_convrot',kind,'hybrid',False,
        extra_options=dict(dit_partition_training_enabled=regions,optimizer='adafactor'))
    assert len(owners)==2


@pytest.mark.parametrize('regions',[False,True])
def test_adafactor_route_resolves_saved_hybrid_header(tmp_path,regions):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.residual_unet import restore_topology,stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.models.iris_3b.loader import save_model
    from core.models.iris_3b.partition_memory import conventional_adafactor_requested
    model,cfg,spec=fixture();restore_topology(model,default_hybrid_spec(spec,stream_widths(cfg.model)))
    path=save_model(model,cfg,tmp_path/'hybrid.safetensors')
    options=dict(optimizer='adafactor',blocks_to_swap=1,num_optimizer_groups=0,
        dit_partition_training_enabled=regions)
    assert conventional_adafactor_requested(options,model_path=str(path))
    for changes in [dict(optimizer='adamw8bit'),dict(num_optimizer_groups=2),dict(blocks_to_swap=0)]:
        assert not conventional_adafactor_requested(dict(options,**changes),model_path=str(path))


def test_adafactor_route_retains_noniris_and_native_fullframe_fused_policy(tmp_path,monkeypatch):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.loader import save_model
    from core.models.iris_3b.partition_memory import conventional_adafactor_requested
    model,cfg,_=fixture();path=save_model(model,cfg,tmp_path/'native.safetensors')
    options=dict(optimizer='adafactor',blocks_to_swap=1,num_optimizer_groups=0)
    assert not conventional_adafactor_requested(options,model_path=str(path))
    monkeypatch.setattr('core.model_loader.ModelLoader.detect_model_type',lambda _: 'anima')
    assert not conventional_adafactor_requested(dict(options,dit_partition_training_enabled=True),model_path='missing')

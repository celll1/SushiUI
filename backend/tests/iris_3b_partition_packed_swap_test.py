"""Packed region swaps preserve frozen bytes and actual optimizer continuation."""
from dataclasses import asdict
import importlib
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_partition_swap_test import emulate_cuda_contract
from core.models.iris_3b.training_quantization import packed_contract


def bytes_of(value):
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).clone()


def packages(monkeypatch,format):
    import iris_3b_rewiring_test as topology
    import iris_3b_partition_training_test as cases
    source=topology.fixture;setup=cases.setup
    def create():
        from core.models.iris_3b.vendor.models import IrisDiT
        from core.models.iris_3b.residual_unet import streams
        from core.models.iris_3b.quantization import convert_model
        from core.rewiring.spec import build_spec
        _,cfg,spec=source()
        cfg.model.hidden_size=256;cfg.model.num_heads=8;cfg.model.num_kv_heads=2
        cfg.model.adaln_zero_init=False
        model=IrisDiT(cfg.model)
        torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
        spec=build_spec('iris_3b',streams(cfg.model),spec['regions'],asdict(cfg.model))
        if format is not None:assert convert_model(model,format)['converted']>0
        return model,cfg,spec
    def packed_setup(*args,**kwargs):
        from core.models.iris_3b.loader import save_model
        owner,data,root=setup(*args,**kwargs)
        owner.cleanup()
        model,cfg,_=create();save_model(model,cfg,root)
        return owner,data,root
    monkeypatch.setattr(topology,'fixture',create)
    monkeypatch.setattr(cases,'setup',packed_setup)


def constructors(monkeypatch,method,format,folded):
    module=importlib.import_module('core.training.full_parameter_trainer' if method=='full_finetune' else 'core.training.lora_trainer')
    name='FullParameterTrainer' if method=='full_finetune' else 'LoRATrainer';original=getattr(module,name)
    observed=[]
    def create(**kwargs):
        from core.models.iris_3b.partition_memory import hybrid_swap_enabled
        settings=kwargs.get('train_config',{})
        enabled=settings.get('dit_partition_training_enabled') or hybrid_swap_enabled(settings)
        if enabled:kwargs['blocks_to_swap']=6
        owner=original(**kwargs)
        if not enabled:return owner
        contract=packed_contract(owner.transformer)
        if method=='full_finetune':
            assert contract is None
            assert owner.transformer._iris_full_initialization['lossy_source']
        else:
            assert contract is not None and contract['formats']['fp8' if format in ('fp8','fp8_e5m2') else format]>0
        observed.append(owner)
        train=owner.train
        def run(*args,**kw):
            frozen={name:bytes_of(value) for name,value in owner.transformer.named_parameters() if not value.requires_grad}
            frozen.update({name:bytes_of(value) for name,value in owner.transformer.named_buffers()})
            skipped={name:bytes_of(value) for name,value in owner.transformer.state_dict().items() if folded and name.startswith('blocks.0.')}
            result=train(*args,**kw)
            current=owner.transformer.state_dict()
            for name,value in (frozen|skipped).items():assert torch.equal(value,bytes_of(current[name])),name
            from core.models.iris_3b.loader import load_model
            from core.models.iris_3b.lora import generation_adapters
            from contextlib import nullcontext
            checkpoint=sorted(owner.output_dir.glob('*step_*.safetensors'))[-1]
            states={module:module.training for module in owner.transformer.modules()}
            try:
                with torch.random.fork_rng(devices=[]),torch.no_grad():
                    owner.transformer.eval()
                    image=torch.randn(1,3,16,24);time=torch.tensor([200.])
                    encoding=owner.iris_3b_encoder.encode(['red fox'])
                    expected_output=owner.transformer(image,time,encoding.embeddings,y_mask=encoding.mask).x
                    base_path=checkpoint if method=='full_finetune' else getattr(owner,'iris_runtime_fp8_base_path',None) or owner.model_path
                    generated,_=load_model(base_path,dtype=torch.float32);generated.eval()
                    before={key:bytes_of(value) for key,value in generated.state_dict().items()}
                    for cancel in (False,True):
                        try:
                            scope=generation_adapters(generated,[dict(path=str(checkpoint),strength=1.)],resolve_path=str) if method=='lora' else nullcontext()
                            with scope:
                                actual_output=generated(image,time,encoding.embeddings,y_mask=encoding.mask).x
                                torch.testing.assert_close(actual_output,expected_output,rtol=1e-5,atol=1e-6)
                                if cancel:raise RuntimeError('Injected generation cancellation')
                        except RuntimeError as error:assert str(error)=='Injected generation cancellation'
                        assert set(generated.state_dict())==set(before)
                        for key,value in generated.state_dict().items():assert torch.equal(bytes_of(value),before[key]),key
            finally:
                for module,training in states.items():module.training=training
            return result
        owner.train=run
        return owner
    monkeypatch.setattr(module,name,create)
    return observed


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('profile,folded',[('native',False),('native',True),('residual',False)])
def test_actual_packed_swap_crop_mnt_gas_save_optimizer_continuation(tmp_path,monkeypatch,format,method,profile,folded):
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual
    packages(monkeypatch,format)
    active=emulate_cuda_contract(monkeypatch);observed=constructors(monkeypatch,method,format,folded)
    options=dict(blocks_to_swap=6,block_swap_h2d_only=False,full_finetune_dequantize_int8_base=True,
        regularization_type='both',crop_decode_loss_enable=True,crop_decode_loss_weight=.2,
        crop_decode_loss_metric='mse',crop_decode_loss_out_cells=8,crop_decode_loss_snr_range='')
    if folded:options.update(blockskip_enable=True,blockskip_front=1,blockskip_back=0)
    actual(tmp_path,monkeypatch,method,profile,4,extra_options=options)
    assert len(observed)==3 and active
    assert all(conductor.blocks_to_swap==6 and conductor.engine.stats().acquire_misses>0 for conductor in active)
    assert all(conductor.engine.stats().d2h_bytes>0 for conductor in active)
    if method=='lora':
        expected=torch.int8 if format.startswith('int8') else torch.float8_e4m3fn if format=='fp8' else torch.float8_e5m2
        assert all(any(tensor.dtype==expected for index in conductor.swappable
            for _,_,tensor in conductor._owned_tensors(conductor.layers[index])) for conductor in active)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('fp8',['fp8_e4m3fn','fp8_e5m2'])
@pytest.mark.parametrize('folded',[False,True])
def test_actual_runtime_fp8_managed_planes_and_frozen_bytes(tmp_path,monkeypatch,fp8,folded):
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual
    packages(monkeypatch,None)
    active=emulate_cuda_contract(monkeypatch)
    format='fp8' if fp8=='fp8_e4m3fn' else 'fp8_e5m2'
    observed=constructors(monkeypatch,'lora',format,folded)
    options=dict(blocks_to_swap=6,block_swap_h2d_only=False)
    if folded:options.update(blockskip_enable=True,blockskip_front=1,blockskip_back=0)
    actual(tmp_path,monkeypatch,'lora','native',4,fp8=fp8,extra_options=options)
    assert len(observed)==3 and active
    expected=torch.float8_e4m3fn if fp8=='fp8_e4m3fn' else torch.float8_e5m2
    assert all(any(tensor.dtype==expected for index in conductor.swappable
        for _,_,tensor in conductor._owned_tensors(conductor.layers[index])) for conductor in active)
    assert all(conductor.engine.stats().d2h_bytes>0 for conductor in active)

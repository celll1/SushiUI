"""Iris memory settings: actual optimizer construction and bounded CPU wiring."""
from types import SimpleNamespace
import pytest
import torch
import yaml
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_component_contract_test import package


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('kind',['adamw8bit_ringbuffer','lion8bit_ringbuffer'])
@pytest.mark.parametrize('enabled',[False,True])
def test_api_yaml_actual_ringbuffer_constructor_receives_owned_allocator(tmp_path,monkeypatch,method,kind,enabled):
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.optimizers.host_state_allocator import HostOptimizerStateAllocator
    from core.training.optimizers import adamw8bit_ringbuffer,lion8bit_ringbuffer
    first,_,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');first.cleanup()
    # CUDA extension loading/map initialization is mocked; optimizer construction is real.
    monkeypatch.setattr(adamw8bit_ringbuffer,'get_extension',lambda:SimpleNamespace(init_quantization_maps=lambda *a:None))
    monkeypatch.setattr(lion8bit_ringbuffer,'get_extension',lambda:SimpleNamespace(init_quantization_maps=lambda *a:None))
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,total_steps=2,
        optimizer=kind,optimizer_state_host_resident=enabled,use_pinned_memory=enabled)
    config=yaml.safe_load(getattr(TrainingConfigGenerator,'generate_'+method+'_config')(
        request.model_dump(),run_name='memory',base_model_path=str(root),output_dir=str(tmp_path)))
    train=config['config']['process'][0]['train']
    assert train.get('optimizer_state_host_resident',False) is enabled
    assert train['use_pinned_memory'] is enabled
    assert train['optimizer']==kind
    cls=LoRATrainer if method=='lora' else FullParameterTrainer
    owner=cls(model_path=str(root),output_dir=str(tmp_path/'memory'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',use_pinned_memory=train['use_pinned_memory'],
        train_config=dict(seed=17,text_encoding_mode='pre_encoded_cache',optimizer_state_host_resident=enabled))
    try:
        owner.setup_optimizer(optimizer_type=train['optimizer'],total_steps=2)
        expected=adamw8bit_ringbuffer.AdamW8bit_RingBuffer if kind.startswith('adamw') else lion8bit_ringbuffer.Lion8bit_RingBuffer
        assert type(owner.optimizer) is expected
        parameters=[p for group in owner.optimizer.param_groups for p in group['params']]
        selected=[p for p in owner.transformer.parameters() if p.requires_grad]
        assert {id(p) for p in parameters}=={id(p) for p in selected}
        assert owner.use_pinned_memory is enabled
        if enabled:
            allocator=owner.optimizer.get_state_buffer
            assert allocator is owner._host_state_allocator
            assert isinstance(allocator,HostOptimizerStateAllocator) and allocator.pin
            assert owner._ringbuffer_optimizer_kwargs()['get_state_buffer'] is allocator
            # State is lazy; this receipt does not claim physical pinning or CUDA updates.
            assert allocator.bytes==0 and not owner.optimizer.state
        else:
            assert owner.optimizer.get_state_buffer is None and owner._host_state_allocator is None
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_plain_adamw_reports_unapplied_host_flag_and_restores_moments(tmp_path,monkeypatch,capsys,method):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    first,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');first.cleanup()
    cls=LoRATrainer if method=='lora' else FullParameterTrainer
    args=dict(model_path=str(root),output_dir=str(tmp_path/'adam'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',
        train_config=dict(seed=17,text_encoding_mode='pre_encoded_cache',optimizer_state_host_resident=True))
    options=dict(num_epochs=2,batch_size=1,optimizer_type='adamw',save_every_n_steps=2,
        sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],text_encoding_mode='pre_encoded_cache',
        latent_encoding_mode='onthefly_gpu',multi_noise_timesteps=2)
    owner=cls(**args)
    try:
        owner.train([data],total_steps=2,**options)
        assert type(owner.optimizer) is torch.optim.AdamW and owner._host_state_allocator is None
        assert all(float(state['step'])==2 for state in owner.optimizer.state.values())
        lines=capsys.readouterr().out
        assert 'optimizer_state_host_resident' in lines and "not supported by 'adamw'" in lines
        checkpoint=next(owner.output_dir.glob('*step_000002.safetensors'));owner.cleanup()
        resumed=cls(**dict(args,resume_from_checkpoint=str(checkpoint)))
        try:
            restored=[];original=resumed.load_optimizer_state
            def load(*a,**kw):
                result=original(*a,**kw);restored.append(result);return result
            monkeypatch.setattr(resumed,'load_optimizer_state',load)
            resumed.train([data],total_steps=4,**options)
            assert restored==[True] and resumed._host_state_allocator is None
            assert all(float(state['step'])==4 for state in resumed.optimizer.state.values())
            assert list(resumed.output_dir.glob('*step_000004.safetensors'))
        finally:resumed.cleanup()
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('key',['use_pinned_memory','optimizer_state_host_resident'])
@pytest.mark.parametrize('value',['false',1,None])
def test_raw_memory_flags_refuse_before_weights(package,tmp_path,monkeypatch,key,value):
    from core.training.full_parameter_trainer import FullParameterTrainer
    def forbidden(*a,**kw):pytest.fail('invalid memory flag reached Iris weight loading')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',forbidden)
    args={'use_pinned_memory':value} if key=='use_pinned_memory' else {'train_config':{key:value}}
    with pytest.raises(ValueError,match=f'Iris {key} requires a boolean'):
        FullParameterTrainer(model_path=str(package),output_dir=str(tmp_path/'invalid'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,**args)

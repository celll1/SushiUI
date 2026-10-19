"""Mixed frozen-FP8 and floating-owner slots through real Full/ReLoRA runs."""
import pytest
import torch
from core.models.moss_image import fp8_base as fp8
from moss_image_fp8_swap_test import comparisons


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('method',['full','relora'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('partitioned',[False,True])
def test_real_owned_streaming_keeps_fp8_codes_and_pending_resume(tmp_path,monkeypatch,kind,method,packed,partitioned):
    from moss_image_partition_streaming_test import test_pending_qwen_optimizer_merge_and_generation
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.relora_trainer import ReLoRATrainer
    comparisons(monkeypatch)
    cls=FullParameterTrainer if method=='full' else ReLoRATrainer
    original=cls.__init__;owners=[];frozen=[];conductors=[]
    def initialize(self,**kwargs):
        kwargs['train_config']=dict(kwargs['train_config'],fp8_base_dtype=kind,
            blockskip_enable=True,blockskip_front=1,blockskip_back=1,block_swap_ring_size=1 if partitioned else 2)
        original(self,**kwargs)
        owners.append(self);conductors.append(self.layer_offload_conductor)
        frozen.append({path:{name:value.detach().clone() for name,value in fp8.base_at(self.transformer,path).named_buffers()}
            for path in self._moss_fp8_record['targets']})
    monkeypatch.setattr(cls,'__init__',initialize)
    test_pending_qwen_optimizer_merge_and_generation(tmp_path,monkeypatch,method,'parent_hybrid',packed,
        preview=True,depth_kind='folded',partitioned=partitioned)
    assert len(owners)==2 and owners[0]._moss_fp8_record==owners[1]._moss_fp8_record
    for own,initial,conductor in zip(owners,frozen,conductors):
        assert conductor.engine.stats().h2d_bytes>0 and conductor.engine.stats().d2h_bytes==0
        assert any(path.startswith('layers.') for path in initial)
        for path,values in initial.items():
            layer=fp8.base_at(own.transformer,path)
            assert isinstance(layer,fp8.FrozenFP8Linear)
            for name,value in values.items():assert torch.equal(getattr(layer,name),value)
        conductor.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('ring',[1,2])
def test_mixed_fp8_host_gradient_slots_match_resident_all_gradients(monkeypatch,kind,dtype,ring):
    from types import SimpleNamespace
    import moss_image_host_gradient_swap_test as helpers
    original=helpers.model;models=[]
    def model(*args,**kwargs):
        body=original(*args,**kwargs).to(dtype)
        own=SimpleNamespace(transformer=body,weight_dtype=dtype,train_unet=True,
            config=dict(training_method='full',fp8_base_dtype=kind,train_unet=True,train_adapter=True,
                blockskip_enable=True,blockskip_front=1,blockskip_back=1))
        fp8.configure_training(own)
        body.layers[0].requires_grad_(False);body.layers[-1].requires_grad_(False)
        models.append(body)
        return body
    monkeypatch.setattr(helpers,'model',model);comparisons(monkeypatch)
    helpers.test_host_master_gradients_and_updates_match_resident(monkeypatch,'parent_hybrid',dtype,ring,2)
    assert len(models)==2
    for body in models:
        assert isinstance(body.layers[0].proj['q'],fp8.FrozenFP8Linear)
        assert type(body.layers[1].proj['q']) is torch.nn.Linear


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('streamed',[False,True])
def test_refiner_only_fp8_qwen_ema_preview_full_io_and_pending_resume(tmp_path,monkeypatch,kind,streamed):
    from moss_image_partition_refiner_test import test_actual_qwen_ema_preview_generation_and_mode_continuation
    from moss_image_frozen_swap_integration_test import cpu_setup
    from core.training.full_parameter_trainer import FullParameterTrainer
    comparisons(monkeypatch)
    if streamed:cpu_setup(monkeypatch)
    original=FullParameterTrainer.__init__;owners=[];frozen=[]
    def initialize(self,**kwargs):
        config=kwargs['train_config']
        active=config.get('latent_refiner_training_mode')=='refiner_only'
        if active:kwargs['train_config']=dict(config,fp8_base_dtype=kind)
        original(self,**kwargs)
        if active:
            assert not self._moss_fp8_record['float_targets']
            assert set(self._moss_fp8_record['targets'])==set(fp8.native_paths(self.transformer))
            assert all(not parameter.requires_grad for name,parameter in self.transformer.named_parameters() if not name.startswith('latent_detail_refiner.'))
            owners.append(self)
            frozen.append({path:fp8.base_at(self.transformer,path).weight.view(torch.uint8).clone() for path in self._moss_fp8_record['targets']})
    monkeypatch.setattr(FullParameterTrainer,'__init__',initialize)
    extra=dict(blocks_to_swap=3 if streamed else 0,block_swap_h2d_only=False,block_swap_ring_size=1,
        gradient_checkpointing=True,optimizer='adamw')
    test_actual_qwen_ema_preview_generation_and_mode_continuation(tmp_path,False,'refiner_only',extra=extra)
    assert len(owners)==2 and owners[0]._moss_fp8_record==owners[1]._moss_fp8_record
    for own,initial in zip(owners,frozen):
        for path,codes in initial.items():assert torch.equal(fp8.base_at(own.transformer,path).weight.view(torch.uint8),codes)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',fp8.DTYPES)
def test_public_refiner_only_fp8_create_edit_yaml(tmp_path,monkeypatch,kind):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',return_config=True,
        extra_training_options=dict(fp8_base_dtype=kind,train_unet=True,latent_refiner='attach',
            latent_refiner_width=6,latent_refiner_training_mode='refiner_only',bundle_vae=True))
    assert config['fp8_base_dtype']==kind and config['latent_refiner_training_mode']=='refiner_only'
    assert process['train']['fp8_base_dtype']==kind


@pytest.mark.parametrize('mode',['joint','base_only'])
def test_refiner_does_not_admit_fully_owned_fp8_updates(mode):
    from core.models.moss_image.local_refiner import validate_options
    with pytest.raises(ValueError,match='owned update weights stay floating'):
        validate_options(dict(training_method='full_finetune',train_unet=True,train_adapter=True,
            latent_refiner='attach',latent_refiner_training_mode=mode,bundle_vae=True,fp8_base_dtype='fp8_e4m3fn'))


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('streamed',[False,True])
def test_joint_refiner_with_frozen_fp8_caption_trains_and_exports(tmp_path,monkeypatch,kind,streamed):
    from moss_image_partition_refiner_test import test_actual_qwen_ema_preview_generation_and_mode_continuation
    from moss_image_frozen_swap_integration_test import cpu_setup
    from core.training.full_parameter_trainer import FullParameterTrainer
    comparisons(monkeypatch)
    if streamed:cpu_setup(monkeypatch)
    original=FullParameterTrainer.__init__;owners=[]
    def initialize(self,**kwargs):
        kwargs['train_config']=dict(kwargs['train_config'],fp8_base_dtype=kind,train_adapter=False)
        original(self,**kwargs);owners.append(self)
        assert self._moss_fp8_record['targets']
        assert all(path.startswith('text_embedder.') for path in self._moss_fp8_record['targets'])
    monkeypatch.setattr(FullParameterTrainer,'__init__',initialize)
    extra=dict(blocks_to_swap=3 if streamed else 0,block_swap_h2d_only=False,block_swap_ring_size=1,
        gradient_checkpointing=True,optimizer='adamw')
    test_actual_qwen_ema_preview_generation_and_mode_continuation(tmp_path,False,'joint',extra=extra)
    assert len(owners)==3
    assert not torch.cuda.is_initialized()

"""FP8 immutable bases with mutable adapter slots and real fused/grouped updates."""
from copy import deepcopy
from types import SimpleNamespace
import shutil
import pytest
import torch
from core.models.moss_image import fp8_base as fp8
from moss_image_fp8_swap_test import comparisons


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
@pytest.mark.parametrize('profile',['native','parent','parent_hybrid_cpu'])
def test_mutable_fp8_slots_match_resident_sgd_and_preserve_codes(monkeypatch,kind,algorithm,profile,dtype):
    import moss_image_block_offload_test as helpers
    from core.models.moss_image.lora import iter_targets
    from core.adapters.layers import new_adapter_branch
    from core.adapters import MiniMaxH3LoRALinearLayer
    original=helpers.actual_model;models=[]
    def build(profile):
        model=original(profile).to(dtype).requires_grad_(False)
        fp8.configure_training(SimpleNamespace(transformer=model,weight_dtype=dtype,
            config=dict(fp8_base_dtype=kind,training_method='lora')))
        for path,parent,slot,base in list(iter_targets(model)):
            branch=new_adapter_branch(algorithm,base,rank=2,alpha=2,name=path,dtype=torch.float32,lora_cls=MiniMaxH3LoRALinearLayer)
            with torch.no_grad():
                for p in branch.parameters():
                    if p.requires_grad:p.normal_(std=.02)
            if isinstance(parent,torch.nn.ModuleDict):parent[slot]=branch
            else:setattr(parent,slot,branch)
        for name,p in model.named_parameters():
            if name.startswith(('rewiring','parent_token_io.')):p.requires_grad_(True)
        models.append(model)
        return model
    monkeypatch.setattr(helpers,'actual_model',build);comparisons(monkeypatch)
    helpers.test_mutable_native_backward_matches_resident_and_preserves_masters(monkeypatch,profile,0)
    for model in models:
        for path in fp8.native_paths(model):
            base=model.get_submodule(path);base=getattr(base,'original_module',base)
            assert isinstance(base,fp8.FrozenFP8Linear) and not list(base.parameters())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('packed',[False,True])
def test_real_fused_fp8_updates_preview_and_checkpoint_continuation(tmp_path,monkeypatch,kind,method,packed,*,algorithm="lora",decompose=False,dtype="fp32"):
    from moss_image_frozen_swap_integration_test import cpu_setup
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import data
    from moss_image_control_training_test import train
    from core.training.lora_trainer import LoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    cpu_setup(monkeypatch);comparisons(monkeypatch);torch.manual_seed(83)
    source(tmp_path,'hybrid_cpu',packed=packed);items=data(tmp_path)
    config=dict(seed=17,fp8_base_dtype=kind,adapter_algorithm=algorithm,weight_decompose=decompose,optimizer='adafactor',gradient_checkpointing=True,block_swap_h2d_only=False,
        gradient_accumulation_steps=1,use_ema=False,controlnet_type='lllite',block_swap_ring_size=2,
        text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',bucket_strategy='resize')
    def owner(folder,resume=None):
        cls=LoRATrainer if method=='lora' else ControlNetTrainer
        return cls(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',blocks_to_swap=3,
            weight_dtype=dtype,training_dtype=dtype,vae_dtype='fp32',mixed_precision=False,train_text_encoder=True,
            resume_from_checkpoint=resume,train_config=config,
            **(dict(lora_rank=2,lora_alpha=2,lora_dtype='fp32',adapter_algorithm=algorithm) if method=='lora' else dict(controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)))
    baseline=owner(tmp_path/'baseline'/'run')
    frozen={path:{name:value.clone() for name,value in baseline.transformer.get_submodule(path).original_module.named_buffers()}
        if hasattr(baseline.transformer.get_submodule(path),'original_module') else
        {name:value.clone() for name,value in baseline.transformer.get_submodule(path).named_buffers()} for path in fp8.native_paths(baseline.transformer)}
    args=dict(optimizer_type='adafactor',total_steps=4,save_every_n_steps=2,multi_noise_timesteps=1,gradient_accumulation_steps=1,base_resolutions=[64],
        text_encoding_mode='onthefly_gpu',sample_every_n_steps=2,sample_prompts=[dict(positive='a cat')],sample_steps=1,
        sample_width=64,sample_height=64,sample_guidance_scale=1.,sample_image_format='png')
    baseline_conductor=baseline.layer_offload_conductor
    train(baseline,items,**args)
    assert baseline.use_fused_backward and baseline.fused_optimizer_groups is None
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    resumed=owner(folder,'latest');resumed_conductor=resumed.layer_offload_conductor
    train(resumed,items,'latest',**args)
    assert 'step_000002' in resumed._loaded_checkpoint_path
    assert baseline._optimizer_update_step==resumed._optimizer_update_step==4
    for name in ['transformer','text_encoder']+(['controlnet'] if method=='controlnet' else []):
        for key,value in getattr(baseline,name).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    a=baseline.optimizer.state_dict();b=resumed.optimizer.state_dict()
    assert a['param_groups']==b['param_groups'] and a['state'].keys()==b['state'].keys()
    for index,row in a['state'].items():
        for key,value in row.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,b['state'][index][key],atol=1e-6,rtol=1e-6)
            else:assert value==b['state'][index][key]
    for trainer,conductor in ((baseline,baseline_conductor),(resumed,resumed_conductor)):
        assert list(trainer.output_dir.glob('samples/*.png'))
        assert not conductor.engine.active
        assert (conductor.engine.stats().d2h_bytes>0)==(method=='lora')
        for path,values in frozen.items():
            base=trainer.transformer.get_submodule(path);base=getattr(base,'original_module',base)
            for key,value in values.items():torch.testing.assert_close(value,getattr(base,key),atol=0,rtol=0)
        conductor.cleanup()
    assert not torch.cuda.is_initialized()

@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('optimizer',['adamw','adafactor'])
def test_actual_fp8_grouped_updates_and_complete_control_resume(tmp_path,monkeypatch,kind,method,optimizer):
    from moss_image_optimizer_groups_test import test_actual_groups_qwen_continuation
    owners=[];original=fp8.configure_training
    def capture(owner):original(owner);owners.append(owner)
    monkeypatch.setattr(fp8,'configure_training',capture);comparisons(monkeypatch)
    test_actual_groups_qwen_continuation(tmp_path,monkeypatch,method,profile='parent',mnt=2,optimizer=optimizer,count=3,
        packed=True,lr_options=dict(fp8_base_dtype=kind))
    assert len(owners)==2
    for component in ['controlnet'] if method=='controlnet' else []:
        for key,value in getattr(owners[0],component).state_dict().items():
            torch.testing.assert_close(value,getattr(owners[1],component).state_dict()[key],atol=1e-6,rtol=1e-6)
    assert 'step_000002' in owners[1]._loaded_checkpoint_path


@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('kind',[None,*fp8.DTYPES])
@pytest.mark.parametrize('mode',['fused','grouped','h2d'])
def test_public_worker_honors_memory_and_reconstruction_options(tmp_path,monkeypatch,method,kind,mode):
    import core.models.moss_image.block_offload as offload
    from moss_image_frozen_swap_integration_test import cpu_setup
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    cpu_setup(monkeypatch);original=offload.setup_training_block_swap;owners=[];conductors=[]
    def capture(owner):
        original(owner)
        conductor=getattr(owner,'layer_offload_conductor',None)
        if conductor is not None and all(conductor is not c for c in conductors):owners.append(owner);conductors.append(conductor)
    monkeypatch.setattr(offload,'setup_training_block_swap',capture)
    monkeypatch.setattr(offload.LayerOffloadConductor,'_pinned_empty',lambda self,numel,dtype:torch.empty(numel,dtype=dtype,device='cpu'))
    test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,method,True,'priority',extra_options=dict(
        fp8_base_dtype=kind,optimizer='adafactor' if mode=='fused' else 'adamw',num_optimizer_groups=3 if mode=='grouped' else 0,
        blocks_to_swap=1,block_swap_h2d_only=mode=='h2d',block_swap_ring_size=2,use_pinned_memory=True,
        reconstruction_loss_weight=.25,gradient_checkpointing=True,gradient_accumulation_steps=1,use_ema=False))
    assert len(owners)==len(conductors)==1
    owner=owners[0];conductor=conductors[0]
    assert owner.blocks_to_swap==1 and owner.use_pinned_memory and conductor.use_pinned_memory
    assert owner.num_optimizer_groups==(3 if mode=='grouped' else 0) and owner.reconstruction_loss_weight==.25
    assert bool(owner.fused_optimizer_groups)==(mode=='grouped')
    assert owner.use_fused_backward==(mode=='fused')
    assert not conductor.engine.active and conductor._closed
    assert not torch.cuda.is_initialized()

def test_effective_optimizer_override_refuses_before_factory_or_parameter_setup():
    from core.training.base_trainer import BaseTrainer
    def forbidden():raise AssertionError('Invalid effective optimizer reached parameter setup')
    owner=SimpleNamespace(is_moss_image=True,layer_offload_conductor=SimpleNamespace(conventional_backward=False),
        num_optimizer_groups=0,setup_trainable_parameters=forbidden)
    with pytest.raises(ValueError,match='fused-backward optimizer'):BaseTrainer.setup_optimizer(owner,'adamw')


@pytest.mark.parametrize('conventional,host,groups,optimizer,allowed',[
    (True,False,0,'adamw',True),(False,False,3,'adamw',True),(False,False,0,'adafactor',True),
    (True,True,0,'adamw8bit',False),(True,True,0,'adafactor',True)])
def test_optimizer_guard_keeps_existing_streaming_modes(conventional,host,groups,optimizer,allowed):
    from core.models.moss_image.block_offload import validate_optimizer_mode
    owner=SimpleNamespace(layer_offload_conductor=SimpleNamespace(conventional_backward=conventional,cpu_gradient_masters=host),num_optimizer_groups=groups)
    if allowed:validate_optimizer_mode(owner,optimizer)
    else:
        with pytest.raises(ValueError,match='CPU-compatible'):validate_optimizer_mode(owner,optimizer)

def test_non_moss_optimizer_setup_keeps_its_original_parameter_path():
    from core.training.base_trainer import BaseTrainer
    def expected():raise RuntimeError('original parameter setup')
    owner=SimpleNamespace(is_moss_image=False,layer_offload_conductor=SimpleNamespace(conventional_backward=False),
        num_optimizer_groups=0,setup_trainable_parameters=expected)
    with pytest.raises(RuntimeError,match='original parameter setup'):BaseTrainer.setup_optimizer(owner,'adamw')


def test_closed_or_absent_conductor_does_not_refuse_a_resident_optimizer():
    from core.models.moss_image.block_offload import validate_optimizer_mode
    for conductor in (None,SimpleNamespace(_closed=True)):
        validate_optimizer_mode(SimpleNamespace(layer_offload_conductor=conductor),'adamw')

@pytest.mark.parametrize('algorithm',['loha','lokr'])
def test_fused_fp8_additive_algebra_continuation(tmp_path,monkeypatch,algorithm):
    test_real_fused_fp8_updates_preview_and_checkpoint_continuation(tmp_path,monkeypatch,'fp8_e4m3fn','lora',True,algorithm=algorithm)


def test_fused_fp8_control_floating_text_dora_continuation(tmp_path,monkeypatch):
    test_real_fused_fp8_updates_preview_and_checkpoint_continuation(tmp_path,monkeypatch,'fp8_e4m3fn','controlnet',False,decompose=True)


def test_fused_fp8_bf16_material_and_activation_continuation(tmp_path,monkeypatch):
    test_real_fused_fp8_updates_preview_and_checkpoint_continuation(tmp_path,monkeypatch,'fp8_e4m3fn','lora',True,dtype='bf16')
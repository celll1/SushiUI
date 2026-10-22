"""MOSS REPA image-grid, gradient, replay isolation and projector continuation."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from core.models.moss_image.repa import capture,record,metadata,restore
from core.training.repa import RepaProjector,take_repa_tap,apply_repa_loss
from core.training.arch.moss_image import MossImageArchHandler

OPTIONS=dict(repa_enable=True,repa_encoder_source='siglip2',repa_siglip2_repo='test-only-frozen-teacher',
    repa_align_depth=0,repa_weight=.17,repa_proj_lr_factor=.6,repa_encoder_resolution=32)


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.linspace(.1,1.,18).reshape(6,3,1,1),requires_grad=False)
    def forward(self,pixel_values):
        value=torch.nn.functional.interpolate(pixel_values,size=(4,4),mode='bilinear',align_corners=False)
        return SimpleNamespace(last_hidden_state=torch.nn.functional.conv2d(value,self.weight).flatten(2).transpose(1,2))


def configure(owner):
    model=owner.transformer
    owner.arch=MossImageArchHandler()
    owner.repa_enable=True;owner.repa_align_depth=0;owner.repa_weight=.17;owner.repa_proj_lr_factor=.6;owner.repa_size=32
    owner.repa_encoder=Teacher().to(owner.device)
    owner.repa_projector=RepaProjector(model.config.dim,6,hidden=16).to(owner.device)
    owner._repa_tap_module=model;model._repa_tap_depth=0
    owner._ensure_repa_on_device=lambda:None


@pytest.mark.parametrize('checkpointing',[False,True])
def test_native_loss_and_all_gradients_match_independent_image_token_oracle(tmp_path,checkpointing,device='cpu',refiner=False,refiner_mode='joint'):
    from moss_image_crop_decode_test import fixture
    owner,ctx,noise=fixture(tmp_path,device);owner.crop_decode_loss_enable=False;configure(owner)
    if refiner:
        from moss_image_local_refiner_grid_test import equip
        from core.models.moss_image.codec_artifact import native_metadata
        from core.models.common.vae_source import read_vae_declaration
        branch=equip(owner.transformer,read_vae_declaration(native_metadata(owner.vae)))
        owner.transformer.local_refiner_training_mode=refiner_mode
        with torch.no_grad():branch.out.weight.normal_(std=.01)
        from core.models.moss_image.local_refiner import prepare_training
        prepare_training(owner.transformer)
    ctx.repa_pixels=torch.linspace(-1,1,3*3*16*24,device=device).reshape(3,3,16,24)
    ctx.attention_mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1],[1,1,1,0,0]],device=device,dtype=torch.bool)
    reference=deepcopy(owner.transformer);projector=deepcopy(owner.repa_projector)
    captured=[]
    hook=reference.layers[0].register_forward_hook(lambda module,args,out:captured.append(out[:,:4]))
    if checkpointing:owner.transformer.enable_gradient_checkpointing()
    from core.training.ops.moss_image_ops import train_step
    actual,primary,_=train_step(owner,ctx)
    sigma=ctx.timesteps[:,None,None,None];noisy=(1-sigma)*ctx.latents+sigma*noise
    output=reference(noisy,ctx.timesteps*1000,ctx.text_embeddings,ctx.attention_mask).sample.float();hook.remove()
    main=(output-(noise-ctx.latents)).square().mean()
    pixels=torch.nn.functional.interpolate(ctx.repa_pixels,(32,32),mode='bilinear',align_corners=False)
    with torch.no_grad():
        target=owner.repa_encoder(pixel_values=pixels).last_hidden_state.reshape(3,4,4,6).permute(0,3,1,2)
        target=torch.nn.functional.interpolate(target,(2,2),mode='bilinear',align_corners=False).permute(0,2,3,1).reshape(3,4,6)
    projected=projector(torch.cat(captured));term=1-(torch.nn.functional.normalize(projected,dim=-1)*torch.nn.functional.normalize(target,dim=-1)).sum(-1).mean()
    expected=main+owner.repa_weight*term
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-6);torch.testing.assert_close(primary,main.detach())
    actual.backward();expected.backward()
    for left,right in list(zip(owner.transformer.parameters(),reference.parameters()))+list(zip(owner.repa_projector.parameters(),projector.parameters())):
        if right.grad is None:assert left.grad is None
        else:torch.testing.assert_close(left.grad,right.grad,atol=4e-6,rtol=4e-5)
    assert all(value.grad is None for value in owner.repa_encoder.parameters())
    assert owner.transformer._repa_tap_out is None


@pytest.mark.parametrize('profile',['native','packed','gated','parent','hybrid','parent_hybrid'])
def test_checkpointed_real_profile_tap_preserves_grid_gradients_and_clears_replay(tmp_path,profile,device='cpu'):
    from moss_image_generation_offload_test import install
    owner=install(tmp_path,profile);model=owner.moss_image_components['transformer'].to(device).requires_grad_(True).train()
    model._repa_tap_depth=1
    reference=install(tmp_path/'reference',profile).moss_image_components['transformer'].to(device).requires_grad_(True).train()
    reference.load_state_dict(model.state_dict());reference._repa_tap_depth=1;model.enable_gradient_checkpointing()
    channels=model.config.latent_channels;text_dim=model.config.text_dim
    latent=torch.randn(2,channels,4,8,device=device);text=torch.randn(2,5,text_dim,device=device);time=torch.tensor([200.,600.],device=device)
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool,device=device)
    def run(current):
        with capture(current,2,True) as state:output=current(latent,time,text,mask).sample
        tapped=take_repa_tap(SimpleNamespace(_repa_tap_module=current))
        assert tapped.shape==(2,state.grid[0]*state.grid[1],current.config.dim)
        return output,tapped,state.grid
    actual,tap,grid=run(model);expected,truth,expected_grid=run(reference)
    assert grid==expected_grid
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5);torch.testing.assert_close(tap,truth,atol=2e-6,rtol=2e-5)
    tap.square().mean().backward();truth.square().mean().backward()
    for left,right in zip(model.parameters(),reference.parameters()):
        if right.grad is None:assert left.grad is None
        else:torch.testing.assert_close(left.grad,right.grad,atol=4e-6,rtol=4e-5)
    assert any(value.grad is not None and value.grad.abs().sum()>0 for value in model.layers[0].parameters())
    assert all(value.grad is None for value in model.layers[-1].parameters())
    assert model._repa_tap_out is None


def test_first_invocation_uses_only_row_major_image_prefix():
    model=nn.Module();model._repa_tap_depth=3
    image=torch.arange(12.).reshape(1,6,2).requires_grad_();joint=torch.cat((image,torch.full((1,4,2),-99.)),1)
    with capture(model,1,True) as state:
        record(model,0,3,joint,2,3)
        record(model,0,3,torch.zeros(1,28,2),4,6)
    assert state.grid==(2,3)
    assert torch.equal(take_repa_tap(SimpleNamespace(_repa_tap_module=model)),image)
    assert not state.items


def test_missing_tap_failure_clears_context_and_next_capture():
    model=nn.Module();model._repa_tap_depth=0
    with pytest.raises(RuntimeError,match='every training item'):
        with capture(model,2,True):record(model,0,0,torch.ones(1,4,2),2,2)
    with capture(model,1,True):record(model,0,0,torch.ones(1,4,2),2,2)
    assert take_repa_tap(SimpleNamespace(_repa_tap_module=model)).shape==(1,4,2)


@pytest.mark.parametrize('change',[dict(repa_target_source='latent_stem'),dict(repa_encoder_source='unknown'),dict(repa_align_depth=-2),dict(repa_weight=float('nan')),dict(repa_proj_lr_factor=-1),dict(repa_encoder_resolution=-1)])
def test_repa_invalid_active_options_refused_before_model_load(change):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(dict(OPTIONS,**change),method='lora')


def stub_teacher(monkeypatch):
    from core.training import repa
    monkeypatch.setattr(repa,'assert_repa_teacher_fixed_resolution',lambda *a,**k:32)
    monkeypatch.setattr(repa,'load_repa_encoder',lambda *a,**k:(Teacher().to(device=k.get('device','cpu'),dtype=k.get('dtype',torch.float32)),6,32))


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_repa_create_edit_and_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=OPTIONS)


@pytest.mark.parametrize('method',['lora','full'])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,3,1),(2,4,8,2)])
def test_shared_projector_and_optimizer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,step):
    stub_teacher(monkeypatch)
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,step,regularization_options=OPTIONS)
    from safetensors.torch import load_file
    baseline=next((tmp_path/'baseline/run').glob(f'*step_{total:06d}.repa.safetensors'))
    resumed=next((tmp_path/'resumed/run').glob(f'*step_{total:06d}.repa.safetensors'))
    expected=load_file(str(baseline));actual=load_file(str(resumed))
    for key,value in expected.items():torch.testing.assert_close(actual[key],value,atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('parent',[False,True])
def test_control_projector_and_optimizer_continuation(tmp_path,monkeypatch,parent):
    stub_teacher(monkeypatch)
    from moss_image_control_training_test import test_control_shared_dataset_and_continuation
    test_control_shared_dataset_and_continuation(tmp_path,monkeypatch,2,4,8,2,unet=parent,parent=parent,regularization_options=OPTIONS)
    from safetensors.torch import load_file
    baseline=next((tmp_path/'baseline/run').glob('*step_000008.repa.safetensors'))
    resumed=next((tmp_path/'resumed/run').glob('*step_000008.repa.safetensors'))
    for key,value in load_file(str(baseline)).items():torch.testing.assert_close(load_file(str(resumed))[key],value,atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('rejection',[None,'missing','teacher','depth','nonfinite','entry','disabled'])
def test_strict_projector_sidecar_roundtrip_and_refusals(tmp_path,rejection):
    from moss_image_crop_decode_test import fixture
    from core.training.repa import save_projector_sidecar,repa_sidecar_path
    from safetensors.torch import load_file,save_file
    owner,_,_=fixture(tmp_path);configure(owner)
    path=tmp_path/'run_step_000001.safetensors';path.touch()
    save_projector_sidecar(owner,path,label='test')
    expected=deepcopy(owner.repa_projector.state_dict())
    with torch.no_grad():
        for value in owner.repa_projector.parameters():value.zero_()
    sidecar=Path(repa_sidecar_path(path))
    if rejection=='missing':sidecar.unlink()
    if rejection=='depth':owner.repa_align_depth=1
    if rejection=='teacher':owner._moss_repa_teacher_identity='wrong'
    if rejection=='disabled':owner.repa_enable=False
    if rejection=='nonfinite':
        values=load_file(str(sidecar));values[next(iter(values))].fill_(float('nan'));save_file(values,str(sidecar),metadata=metadata(owner,path))
    if rejection=='entry':
        import shutil
        other=tmp_path/'run_step_000002.safetensors';shutil.copyfile(sidecar,repa_sidecar_path(other));path=other
    if rejection is not None:
        with pytest.raises(ValueError):restore(owner,path)
    else:
        restore(owner,path)
        for key,value in expected.items():assert torch.equal(owner.repa_projector.state_dict()[key],value)



def test_shared_checkpoint_entry_and_members_keep_repa_attached(tmp_path):
    import json
    from core.training.base_trainer import _list_checkpoint_entries,_checkpoint_member_files
    base=tmp_path/'run_step_000001.safetensors';base.touch()
    projection=tmp_path/'run_step_000001.repa.safetensors';projection.touch()
    (tmp_path/'run_step_999999.repa.safetensors').touch()
    assert _list_checkpoint_entries(tmp_path)==[base]
    assert set(_checkpoint_member_files(base))=={base,projection}
    index=tmp_path/'run_step_000002.safetensors.index.json'
    shard=tmp_path/'run_step_000002-00001-of-00001.safetensors';shard.touch()
    projection2=tmp_path/'run_step_000002.repa.safetensors';projection2.touch()
    index.write_text(json.dumps({'weight_map':{'x':shard.name}}))
    assert set(_list_checkpoint_entries(tmp_path))=={base,index}
    assert set(_checkpoint_member_files(index))=={index,shard,projection2}


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual CUDA REPA half precision')
@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_cuda_half_precision_keeps_projector_master_gradients(tmp_path,dtype,device="cuda"):
    from moss_image_crop_decode_test import fixture
    from core.training.ops.moss_image_ops import train_step
    owner,ctx,_=fixture(tmp_path,device);owner.crop_decode_loss_enable=False;configure(owner)
    owner.transformer.to(dtype=dtype).enable_gradient_checkpointing()
    owner.training_dtype=dtype;owner.mixed_precision=True
    ctx.repa_pixels=torch.rand(3,3,16,24,device=device)*2-1
    loss,_,_=train_step(owner,ctx);assert torch.isfinite(loss);loss.backward()
    assert all(p.dtype==torch.float32 and p.grad is not None and p.grad.dtype==torch.float32 and torch.isfinite(p.grad).all() for p in owner.repa_projector.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in owner.transformer.layers[0].parameters())


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual CUDA mutable REPA continuation')
@pytest.mark.parametrize('method,profile',[('full','native'),('lora','packed'),('controlnet','native'),('relora','parent'),
    ('full','parent_hybrid'),('lora','parent_hybrid'),('controlnet','parent_hybrid'),('full','swap')])
def test_cuda_repa_mutable_preview_resume(tmp_path,monkeypatch,method,profile):
    stub_teacher(monkeypatch)
    from moss_image_block_offload_test import test_cuda_shared_training_preview_save_and_resume
    test_cuda_shared_training_preview_save_and_resume(tmp_path,method,profile,regularization_options=dict(OPTIONS,repa_profile_steps=1))
    from safetensors.torch import load_file
    paths=list(tmp_path.rglob('*step_000002.repa.safetensors'))
    assert len(paths)==2
    for key,value in load_file(str(paths[0])).items():torch.testing.assert_close(load_file(str(paths[1]))[key],value,atol=2e-6,rtol=2e-5)


def test_guidance_null_does_not_replace_conditional_repa_features(tmp_path):
    from moss_image_crop_decode_test import fixture
    from core.training.ops.moss_image_ops import train_step
    owner,ctx,_=fixture(tmp_path);owner.crop_decode_loss_enable=False;configure(owner)
    ctx.repa_pixels=torch.rand(3,3,16,24)*2-1
    train_step(owner,ctx);expected=owner.metrics['repa_loss']
    owner.config.update(guidance_loss_weight=.4,guidance_loss_mix_mode='blend')
    owner._guidance_null_encoding=(torch.zeros(5,owner.transformer.config.text_dim),torch.ones(5,dtype=torch.bool))
    ctx.cfg_drop_mask=torch.zeros(3,dtype=torch.bool)
    loss,_,_=train_step(owner,ctx)
    assert torch.isfinite(loss) and owner.metrics['repa_loss']==pytest.approx(expected,abs=1e-7)
    assert owner.transformer._repa_tap_out is None


def test_injected_step_without_pixels_remains_native_and_never_runs_teacher(tmp_path,monkeypatch):
    from moss_image_crop_decode_test import fixture
    from core.training.ops.moss_image_ops import train_step
    owner,ctx,_=fixture(tmp_path);owner.crop_decode_loss_enable=False
    expected=train_step(owner,ctx)[0];configure(owner)
    def forbidden(*a,**k):raise AssertionError('No pixels must skip teacher')
    monkeypatch.setattr(owner.repa_encoder,'forward',forbidden)
    assert torch.equal(train_step(owner,ctx)[0],expected)


def test_repa_api_defaults_and_schema_match_ssot():
    import yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from api.routes import TrainingRunCreateRequest
    spec=yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    for key,value in TRAINING_DEFAULTS.items():
        if key.startswith('repa_'):
            assert spec['components']['schemas']['TrainingRunCreateRequest']['properties'][key]['default']==value
            assert TrainingRunCreateRequest.model_fields[key].default==value


def test_required_projector_save_failure_is_fatal(tmp_path,monkeypatch):
    from moss_image_crop_decode_test import fixture
    from core.training.repa import save_projector_sidecar
    import safetensors.torch
    owner,_,_=fixture(tmp_path);configure(owner)
    def failed(*a,**k):raise OSError('injected projector failure')
    monkeypatch.setattr(safetensors.torch,'save_file',failed)
    with pytest.raises(RuntimeError,match='Required REPA'):
        save_projector_sidecar(owner,tmp_path/'run_step_000001.safetensors',label='test')


@pytest.mark.parametrize('method',['full','lora'])
def test_parent_shared_projector_and_optimizer_continuation(tmp_path,monkeypatch,method):
    stub_teacher(monkeypatch)
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,2,4,8,2,parent=True,resolution=64,regularization_options=OPTIONS)
    from safetensors.torch import load_file
    baseline=next((tmp_path/'baseline/run').glob('*step_000008.repa.safetensors'))
    resumed=next((tmp_path/'resumed/run').glob('*step_000008.repa.safetensors'))
    actual=load_file(str(resumed))
    for key,value in load_file(str(baseline)).items():torch.testing.assert_close(actual[key],value,atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('parent',[False,True])
def test_postmerge_relora_projector_and_optimizer_continuation(tmp_path,monkeypatch,parent):
    stub_teacher(monkeypatch)
    from moss_image_training_public_test import test_relora_postmerge_continuation
    test_relora_postmerge_continuation(tmp_path,monkeypatch,None,parent=parent,repa_options=OPTIONS)
    from safetensors.torch import load_file
    baseline=next((tmp_path/'baseline/run').glob('*step_000005.repa.safetensors'))
    resumed=next((tmp_path/'resumed/run').glob('*step_000005.repa.safetensors'))
    actual=load_file(str(resumed))
    for key,value in load_file(str(baseline)).items():torch.testing.assert_close(actual[key],value,atol=1e-6,rtol=1e-6)


def test_control_checkpoint_rotation_owns_projector_siblings(tmp_path):
    from core.training.controlnet_trainer import ControlNetTrainer
    for step in (1,2):
        for suffix in ('.safetensors','.repa.safetensors'):(tmp_path/f'run_lllite_step_{step:06d}{suffix}').touch()
    owner=SimpleNamespace(controlnet_type='lllite',output_dir=tmp_path,run_name='run',log_prefix='[test]',
        _safe_unlink=lambda path:path.unlink(),_delete_checkpoint_db_row=lambda step:None)
    ControlNetTrainer._cleanup_old_checkpoints(owner,1)
    assert not (tmp_path/'run_lllite_step_000001.safetensors').exists()
    assert not (tmp_path/'run_lllite_step_000001.repa.safetensors').exists()
    assert (tmp_path/'run_lllite_step_000002.safetensors').is_file()
    assert (tmp_path/'run_lllite_step_000002.repa.safetensors').is_file()


@pytest.mark.parametrize('rejection',[None,'missing','recipe'])
def test_real_lora_constructor_restores_or_refuses_projector(tmp_path,monkeypatch,rejection):
    stub_teacher(monkeypatch)
    from moss_image_loader_test import saved_components
    from core.training.lora_trainer import LoRATrainer
    from core.training.repa import repa_sidecar_path
    saved_components(tmp_path)
    def owner(resume=None,config=None):
        return LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,lora_rank=2,lora_alpha=2,
            resume_from_checkpoint=resume,train_config=dict(seed=17,**(config or OPTIONS)))
    baseline=owner()
    with torch.no_grad():
        for value in baseline.repa_projector.parameters():value.add_(.05)
    baseline.save_checkpoint(1,0)
    expected=deepcopy(baseline.repa_projector.state_dict())
    if rejection=='missing':Path(repa_sidecar_path(tmp_path/'run/run_step_000001.safetensors')).unlink()
    if rejection:
        with pytest.raises(ValueError,match='REPA'):
            owner('latest',dict(OPTIONS,repa_weight=.3) if rejection=='recipe' else None)
    else:
        resumed=owner('latest')
        for key,value in expected.items():assert torch.equal(resumed.repa_projector.state_dict()[key],value)


def test_failed_projector_replacement_keeps_prior_sidecar_bytes(tmp_path,monkeypatch):
    from moss_image_crop_decode_test import fixture
    from core.training.repa import save_projector_sidecar,repa_sidecar_path
    import safetensors.torch
    owner,_,_=fixture(tmp_path);configure(owner)
    entry=tmp_path/'run_step_000001.safetensors'
    save_projector_sidecar(owner,entry,label='test')
    path=Path(repa_sidecar_path(entry));expected=path.read_bytes()
    def partial_then_fail(values,target,**kwargs):
        Path(target).write_bytes(b'injected partial write')
        raise OSError('injected write failure')
    monkeypatch.setattr(safetensors.torch,'save_file',partial_then_fail)
    with pytest.raises(RuntimeError,match='Required REPA'):
        save_projector_sidecar(owner,entry,label='test')
    assert path.read_bytes()==expected and not Path(str(path)+'.tmp').exists()


@pytest.mark.parametrize('algorithm,decompose',[('loha',False),('lokr',False),('lora',True)])
def test_additive_and_dense_dora_projector_continuation(tmp_path,monkeypatch,algorithm,decompose):
    stub_teacher(monkeypatch)
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'lora',1,1,3,1,
        algorithm=algorithm,decompose=decompose,regularization_options=OPTIONS)
    from safetensors.torch import load_file
    expected=load_file(str(next((tmp_path/'baseline/run').glob('*step_000003.repa.safetensors'))))
    actual=load_file(str(next((tmp_path/'resumed/run').glob('*step_000003.repa.safetensors'))))
    for key,value in expected.items():torch.testing.assert_close(actual[key],value,atol=1e-6,rtol=1e-6)


def test_projector_resume_binds_teacher_configuration_without_local_paths(tmp_path):
    from moss_image_crop_decode_test import fixture
    from core.training.repa import save_projector_sidecar
    owner,_,_=fixture(tmp_path);configure(owner)
    owner.repa_encoder.config=SimpleNamespace(hidden_act='silu',_name_or_path='local/teacher-a')
    path=tmp_path/'run_step_000001.safetensors'
    save_projector_sidecar(owner,path,label='test')
    owner.repa_encoder.config._name_or_path='relocated/teacher-a'
    restore(owner,path)
    owner.repa_encoder.config.hidden_act='gelu'
    with pytest.raises(ValueError,match='recipe'):restore(owner,path)



def test_cpu_bfloat16_training_keeps_fp32_projector_master_gradients(tmp_path):
    test_cuda_half_precision_keeps_projector_master_gradients(tmp_path,torch.bfloat16,device='cpu')

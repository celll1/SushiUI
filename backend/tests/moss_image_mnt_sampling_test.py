"""Actual MOSS MNT laws and exact pending-gradient continuation on CPU."""
from hashlib import sha256
import shutil
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.mnt_training import configure,recipe,validate


@pytest.mark.parametrize('invalid',[None,0,1,'false',[],{}])
def test_stratification_requires_boolean(invalid):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='stratified_timesteps'):
        preflight_training(dict(stratified_timesteps=invalid),method='lora')


def test_recipe_uses_effective_arguments_and_ignores_inactive_controls():
    owner=SimpleNamespace(config={})
    configure(owner,1,'trajectory',.3);assert recipe(owner) is None
    configure(owner,4,'shared',.3)
    value=recipe(owner);assert value['stratified_timesteps'] is True
    assert 'trajectory_blend_alpha' not in value
    value['iterations']=99;assert recipe(owner)['iterations']==4
    configure(owner,4,'trajectory',.3);assert recipe(owner)['trajectory_blend_alpha']==.3


def trace_steps(monkeypatch):
    from core.training.ops import moss_image_ops as ops
    traces={};original=ops.train_step;noise=ops.training_noise_like
    def record_noise(owner,reference):
        result=noise(owner,reference)
        traces[id(owner)][-1].append(result.detach().clone())
        return result
    def record(owner,ctx):
        traces.setdefault(id(owner),[]).append([ctx.timesteps.detach().clone()])
        return original(owner,ctx)
    monkeypatch.setattr(ops,'train_step',record)
    monkeypatch.setattr(ops,'training_noise_like',record_noise)
    return traces


def run_case(tmp_path,monkeypatch,method,mode,stratified,*,alpha=.4,rejection=None,profile="native",packed=False):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import dataset,train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    source(tmp_path,profile,packed=packed);data=dataset(tmp_path);traces=trace_steps(monkeypatch)
    extra=dict(stratified_timesteps=stratified,full_finetune_dequantize_int8_base=packed and method in ("full","relora"))
    def owner(folder,resume=None,changes=None):
        return make_owner(tmp_path,folder,method,resume=resume,extra={**extra,**(changes or {})})
    options=dict(num_epochs=12,total_steps=16,multi_noise_timesteps=4,gradient_accumulation_steps=3,
        multi_noise_mode=mode,trajectory_blend_alpha=alpha,save_every_n_steps=4,
        max_step_saves_to_keep=8,max_optimizer_saves_to_keep=8,text_encoding_mode='onthefly_gpu',
        timestep_sampling_config=dict(method='uniform',min_timestep=0.,max_timestep=1.))
    baseline=owner(tmp_path/'baseline'/'run');train(baseline,data,**options)
    rows=traces[id(baseline)];assert len(rows)==16
    for start in range(0,len(rows),4):
        block=rows[start:start+4]
        if stratified:
            bins=torch.cat([row[0] for row in block]).mul(4).floor().sort().values
            assert torch.equal(bins,torch.arange(4,dtype=bins.dtype))
        if mode=='shared' or mode=='trajectory' and alpha==1:
            assert all(torch.equal(block[0][1],row[1]) for row in block)
        elif mode=='antithetic':
            assert torch.equal(block[0][1],-block[1][1])
            assert torch.equal(block[2][1],-block[3][1])
        else:assert not torch.equal(block[0][1],block[1][1])
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000004*'):shutil.copy2(file,destination/file.name)
    optimizer_path=next(destination.glob('*step_000004_optimizer.pt'))
    payload=torch.load(optimizer_path,map_location='cpu',weights_only=False)
    runtime=payload[RUNTIME_KEY]
    assert runtime['gradients'] and runtime['recipe']['mnt_sampling']==recipe(baseline)
    if rejection=='missing':
        del runtime['recipe']['mnt_sampling'];torch.save(payload,optimizer_path)
    change=dict(options);config={}
    if rejection=='stratified':config['stratified_timesteps']=not stratified
    elif rejection=='mode':change['multi_noise_mode']='antithetic'
    elif rejection=='iterations':change['multi_noise_timesteps']=2
    elif rejection=='alpha':change['trajectory_blend_alpha']=.9
    fingerprint=lambda:{p.name:sha256(p.read_bytes()).hexdigest() for p in destination.iterdir() if p.is_file()}
    before=fingerprint()
    resumed=owner(destination,'latest',config)
    if rejection:
        with pytest.raises(ValueError,match='MOSS MNT sampling contract'):
            train(resumed,data,'latest',**change)
        assert not traces.get(id(resumed)) and fingerprint()==before
        return
    train(resumed,data,'latest',**options)
    replay=traces[id(resumed)];assert len(replay)==12
    for expected,actual in zip(rows[4:],replay):
        assert len(actual)==2
        assert all(torch.equal(a,b) for a,b in zip(expected,actual))
    for name in ('transformer','text_encoder','controlnet'):
        module=getattr(baseline,name,None);restored=getattr(resumed,name,None)
        if module is None:continue
        for key,value in module.state_dict().items():
            torch.testing.assert_close(value,restored.state_dict()[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected and expected.keys()==actual.keys()
    for key,state in expected.items():
        for name,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[key][name],atol=1e-6,rtol=1e-6)
            else:assert value==actual[key][name]
    assert resumed._optimizer_update_step==baseline._optimizer_update_step==5
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('mode',['independent','shared','trajectory','antithetic'])
@pytest.mark.parametrize('stratified',[False,True])
def test_actual_mnt_pending_continuation(tmp_path,monkeypatch,method,mode,stratified):
    run_case(tmp_path,monkeypatch,method,mode,stratified)


@pytest.mark.parametrize('alpha',[0.,1.])
def test_trajectory_limits(tmp_path,monkeypatch,alpha):
    run_case(tmp_path,monkeypatch,'lora','trajectory',True,alpha=alpha)


@pytest.mark.parametrize('rejection',['stratified','mode','iterations','alpha','missing'])
def test_resume_refuses_changed_sampling_before_training(tmp_path,monkeypatch,rejection):
    run_case(tmp_path,monkeypatch,'lora','trajectory',True,rejection=rejection)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_packed_parent_hybrid_pending_continuation(tmp_path,monkeypatch,method):
    run_case(tmp_path,monkeypatch,method,'antithetic',True,profile='parent_hybrid',packed=True)


@pytest.mark.parametrize('dtype',['fp8_e4m3fn','fp8_e5m2'])
def test_fp8_mutable_request_refuses_before_component_loading(dtype):
    from core.models.moss_image.training_options import preflight_training
    preflight_training(dict(fp8_base_dtype=dtype),method='lora')
    with pytest.raises(ValueError,match='FP8.*LoRA'):
        preflight_training(dict(fp8_base_dtype=dtype),method='full')


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_api_yaml_worker_preserves_mnt_policy(tmp_path,monkeypatch,method):
    from core.models.moss_image import mnt_training
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    captured=[];original=mnt_training.configure
    def record(owner,*args):
        original(owner,*args);captured.append(recipe(owner))
    monkeypatch.setattr(mnt_training,'configure',record)
    test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,method,True,'priority',
        extra_options=dict(multi_noise_timesteps=2,multi_noise_mode='shared',stratified_timesteps=False))
    assert captured==[dict(format='moss-mnt-sampling-v1',iterations=2,noise_mode='shared',stratified_timesteps=False)]

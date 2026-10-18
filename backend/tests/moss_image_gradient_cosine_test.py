"""MOSS fresh-gradient cosines, private RNG, scale handling and CPU continuation."""
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.gradient_cosine import configure,close,MossGradientCosine
from core.training.probes.grad_timestep_cosine import GradTimestepCosineProbe
from core.training.timestep_sampler import UniformTimestepSampler,BetaTimestepSampler


def owner():
    p=torch.nn.Parameter(torch.zeros(2,2));q=torch.nn.Parameter(torch.zeros(2,2));b=torch.nn.Parameter(torch.zeros(2))
    optimizer=torch.optim.AdamW([dict(params=[p,b],component='controlnet'),dict(params=[q],component='text_encoder')])
    return SimpleNamespace(config=dict(grad_timestep_cosine_probe=True,grad_timestep_cosine_sketch_dim=2),
        optimizer=optimizer,use_grad_scaler=False,log_prefix='test',_grad_t_cos_probe=None),p,q,b


def test_incoming_gradients_exclude_old_accumulation_and_normalize_changing_scales():
    trainer,p,q,b=owner();trainer.use_grad_scaler=True;scaler=SimpleNamespace(value=1.)
    trainer.grad_scaler=SimpleNamespace(get_scale=lambda:scaler.value)
    configure(trainer,UniformTimestepSampler(0.,1.),4,1);probe=trainer._grad_t_cos_probe
    assert probe is not None and len(probe.handles)==2 and probe.components[id(q)]=='te1'
    probe._projection=lambda size,device,dtype,**kwargs:torch.eye(size,device=device,dtype=dtype)
    p.grad=torch.full_like(p,7.);q.grad=torch.full_like(q,-3.)
    p_total=p.grad.clone();q_total=q.grad.clone();low=[torch.zeros_like(p),torch.zeros_like(q)];high=[torch.zeros_like(p),torch.zeros_like(q)]
    probe.begin_window()
    for index,(t,scale) in enumerate(zip([.1,.2,.7,.9],[16.,64.,32.,128.])):
        a=torch.tensor([[1.,2.],[3.,4.]])+index
        c=torch.tensor([[2.,-1.],[1.,3.]])-index
        scaler.value=scale;probe.begin_pass(t)
        ((p*a*scale).sum()+(q*c*scale).sum()+b.sum()).backward()
        p_total+=a*scale;q_total+=c*scale
        target=low if t<=.5 else high;target[0]+=a;target[1]+=c
    assert torch.equal(p.grad,p_total) and torch.equal(q.grad,q_total)
    expected=lambda a,b:float(torch.dot(a.flatten().double(),b.flatten().double())/(a.double().norm()*b.double().norm()))
    result=probe.finish_window()
    assert result['grad_cos_t_unet']==pytest.approx(expected(low[0],high[0]),abs=1e-6)
    assert result['grad_cos_t_te1']==pytest.approx(expected(low[1],high[1]),abs=1e-6)
    assert result['grad_cos_t_all']==pytest.approx(expected(torch.cat(low),torch.cat(high)),abs=1e-6)
    assert result['grad_cos_t_npass_low']==result['grad_cos_t_npass_high']==2.
    handles=[h.id for h in probe.handles];close(trainer);close(trainer)
    assert not probe.handles and not probe._proj and trainer._grad_t_cos_probe is None
    assert not any(key in (p._backward_hooks or {}) for key in handles)


def test_square_matrix_sketch_has_independent_sides_and_correct_expected_energy():
    energies=[];g=torch.eye(12)
    for seed in range(700):
        probe=GradTimestepCosineProbe(.5,sketch_dim=6,seed=seed)
        left=probe._projection(12,'cpu',torch.float32);right=probe._projection(12,'cpu',torch.float32,side=1)
        assert not torch.equal(left,right)
        energies.append(float((left.t()@g@right).square().sum()))
    assert sum(energies)/len(energies)==pytest.approx(float(g.square().sum()),rel=.15)


def test_beta_median_preserves_cpu_rng_and_never_seeds_cuda(monkeypatch):
    trainer,p,q,b=owner();before=torch.get_rng_state().clone()
    def forbidden(*args,**kwargs):raise AssertionError('CUDA RNG must remain untouched')
    monkeypatch.setattr(torch.cuda,'manual_seed_all',forbidden)
    law=SimpleNamespace(current=BetaTimestepSampler(0.,1.,2.,5.))
    configure(trainer,law,4,1);probe=trainer._grad_t_cos_probe
    assert probe is not None and .2<probe.t_split<.35
    assert torch.equal(torch.get_rng_state(),before)
    law.current=UniformTimestepSampler(.4,.8);probe.begin_window();probe.begin_pass(.5)
    assert probe.t_split==pytest.approx(.6,abs=1e-6)
    close(trainer)


@pytest.mark.parametrize('mnt,batch',[(1,1),(4,2)])
def test_ineligible_window_is_explicitly_disabled(mnt,batch,capsys):
    trainer,*_=owner();configure(trainer,UniformTimestepSampler(0.,1.),mnt,batch)
    assert trainer._grad_t_cos_probe is None and 'disabled' in capsys.readouterr().out


def test_partial_install_and_bad_scale_are_harmless(monkeypatch):
    trainer,p,q,b=owner()
    monkeypatch.setattr(q,'register_hook',lambda *args:(_ for _ in ()).throw(RuntimeError('fixture')))
    configure(trainer,UniformTimestepSampler(0.,1.),4,1)
    assert trainer._grad_t_cos_probe is None and not p._backward_hooks
    monkeypatch.undo();trainer.use_grad_scaler=True;trainer.grad_scaler=SimpleNamespace(get_scale=lambda:float('nan'))
    configure(trainer,UniformTimestepSampler(0.,1.),4,1);probe=trainer._grad_t_cos_probe
    probe.begin_window();probe.begin_pass(.1);p.sum().backward()
    assert probe.finish_window()=={} and torch.equal(p.grad,torch.ones_like(p))
    close(trainer)


@pytest.mark.parametrize('key,value',[("grad_timestep_cosine_probe",v) for v in (None,0,1,'false')]+[("grad_timestep_cosine_sketch_dim",v) for v in (None,0,-1,True,1.5)])
def test_preload_options_are_strict(key,value):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match=key):preflight_training({key:value},method='lora')


def instrument(monkeypatch,*,toggle=False,compiled=False):
    from core.models.moss_image import gradient_cosine
    import moss_image_learning_rates_test as helpers
    original=helpers.make_owner;build=gradient_cosine.configure;finish=MossGradientCosine.finish_window
    from core.training.base_trainer import BaseTrainer
    original_train=BaseTrainer.train
    owners=[];probes=[];metrics=[]
    def make(*args,**kwargs):
        extra=dict(kwargs.get('extra') or {});extra.update(grad_timestep_cosine_probe=not toggle or kwargs.get('resume') is not None,grad_timestep_cosine_sketch_dim=4)
        if compiled:extra.update(torch_compile='default',torch_compile_dynamic=False)
        kwargs['extra']=extra;result=original(*args,**kwargs);owners.append(result);return result
    def configure_probe(trainer,*args):
        build(trainer,*args)
        if trainer._grad_t_cos_probe is not None:probes.append(trainer._grad_t_cos_probe)
    def report(probe):
        result=finish(probe);metrics.append((probe,result));return result
    def train(owner,*args,**kwargs):
        owner.config.setdefault('grad_timestep_cosine_probe',True)
        owner.config.setdefault('grad_timestep_cosine_sketch_dim',4)
        if not any(item is owner for item in owners):owners.append(owner)
        return original_train(owner,*args,**kwargs)
    monkeypatch.setattr(BaseTrainer,'train',train)
    monkeypatch.setattr(helpers,'make_owner',make)
    monkeypatch.setattr(gradient_cosine,'configure',configure_probe)
    monkeypatch.setattr(MossGradientCosine,'finish_window',report)
    return owners,probes,metrics


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('packed',[False,True])
def test_actual_all_method_cpu_diagnostics_and_pending_resume(tmp_path,monkeypatch,method,packed):
    from moss_image_mnt_sampling_test import run_case
    owners,probes,metrics=instrument(monkeypatch)
    run_case(tmp_path,monkeypatch,method,'independent',True,profile='parent_hybrid' if packed else 'native',packed=packed)
    assert len(probes)==2 and len(metrics)==7
    for _,result in metrics:
        assert 'grad_cos_t_all' in result and 'grad_cos_t_unet' in result and 'grad_cos_t_te1' in result
        assert result['grad_cos_t_npass_low']==result['grad_cos_t_npass_high']==2.
    assert all(not probe.handles and not probe._proj for probe in probes)
    assert all(owner._grad_t_cos_probe is None for owner in owners)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_enable_probe_on_resume_does_not_change_training(tmp_path,monkeypatch,method):
    from moss_image_mnt_sampling_test import run_case
    owners,probes,metrics=instrument(monkeypatch,toggle=True)
    run_case(tmp_path,monkeypatch,method,'shared',True)
    assert len(probes)==1 and len(metrics)==3 and not probes[0].handles


@pytest.mark.parametrize('method',['full','controlnet'])
def test_grouped_optimizer_diagnostics_cover_qwen(tmp_path,monkeypatch,method):
    from moss_image_optimizer_groups_test import test_actual_groups_qwen_continuation
    owners,probes,metrics=instrument(monkeypatch)
    test_actual_groups_qwen_continuation(tmp_path,monkeypatch,method)
    assert len(probes)==2 and metrics and all('grad_cos_t_te1' in result for _,result in metrics)
    assert all(not probe.handles for probe in probes)


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_api_yaml_worker_starts_probe(tmp_path,monkeypatch,method):
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    owners,probes,metrics=instrument(monkeypatch)
    test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,method,True,'priority',
        extra_options=dict(grad_timestep_cosine_probe=True,grad_timestep_cosine_sketch_dim=4,multi_noise_timesteps=2))
    assert len(probes)==1 and probes[0].k==4 and not probes[0].handles
    assert len(metrics)==1 and 'grad_cos_t_unet' in metrics[0][1]


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_forward_failure_removes_probe_hooks(tmp_path,monkeypatch,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import dataset,train
    from core.training.ops import moss_image_ops
    owners,probes,metrics=instrument(monkeypatch);source(tmp_path,'native')
    import moss_image_learning_rates_test as helpers
    trainer=helpers.make_owner(tmp_path,tmp_path/'run',method)
    def fail(*args):raise RuntimeError('fixture forward cancellation')
    monkeypatch.setattr(moss_image_ops,'train_step',fail)
    with pytest.raises(RuntimeError):train(trainer,dataset(tmp_path),multi_noise_timesteps=2,total_steps=4)
    assert len(probes)==1 and not probes[0].handles and trainer._grad_t_cos_probe is None


def test_actual_control_repa_cosines_include_projector(tmp_path,monkeypatch):
    from moss_image_control_repa_pixels_test import test_actual_control_repa_pixels_and_pending_resume
    owners,probes,metrics=instrument(monkeypatch)
    test_actual_control_repa_pixels_and_pending_resume(tmp_path,monkeypatch,'random_crop','swap_onthefly','outpaint')
    assert len(probes)==2 and metrics and all(not probe.handles for probe in probes)
    for owner,probe in zip(owners,probes):
        assert all(probe.components[id(p)]=='unet' for p in owner.repa_projector.parameters() if p.requires_grad)
    assert any('grad_cos_t_unet' in result for _,result in metrics)


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_cpu_aot_backward_retains_diagnostics_and_continuation(tmp_path,monkeypatch,method):
    from moss_image_compile_test import backend
    from moss_image_mnt_sampling_test import run_case
    graphs,calls=backend(monkeypatch)
    owners,probes,metrics=instrument(monkeypatch,compiled=True)
    run_case(tmp_path,monkeypatch,method,'independent',True)
    assert graphs and calls and len(probes)==2 and metrics
    assert all(not probe.handles for probe in probes)
    for owner in owners:
        assert all(entry['status']=='executed' for entry in owner.transformer._moss_compile_report['blocks'].values())

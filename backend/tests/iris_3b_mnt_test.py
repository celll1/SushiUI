"""Iris noise coupling and unshifted-density transport through shared training."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch

from iris_3b_rewiring_test import cpu_only, cpu_threads
from iris_3b_training_test import fixture
from core.training.arch.iris_3b import Iris3BArchHandler
from core.training.base_trainer import BaseTrainer
from core.training.mnt import MNTNoiseWindow
from core.training.timestep_sampler import TimestepSampler


LAWS = [
    dict(distribution="uniform", min_timestep=.15, max_timestep=.85),
    dict(distribution="normal", mean=.4, std=.2, min_timestep=.15, max_timestep=.85),
    dict(distribution="logit_normal", mean=0., std=1., min_timestep=.15, max_timestep=.85),
    dict(distribution="beta", alpha=2., beta=3., min_timestep=.15, max_timestep=.85),
    dict(distribution="custom", custom_weights=[1.,2.,4.,3.], min_timestep=.15, max_timestep=.85),
]


def native_inputs(owner, clean, noise, times):
    cfg = owner.iris_3b_config.flow
    index = (times * cfg.num_train_timesteps).long().clamp(max=cfg.num_train_timesteps-1)
    base = 1-torch.linspace(1., .001, cfg.num_train_timesteps, dtype=torch.float64)
    sigma64 = cfg.shift*base/(1+(cfg.shift-1)*base)
    sigma = sigma64.float()[index].reshape(-1,1,1,1)
    return (1-sigma)*clean+sigma*noise, (sigma64*cfg.num_train_timesteps).long()[index].float()


@pytest.mark.parametrize("law", LAWS)
def test_sampler_density_reaches_native_grid_and_gradient_oracle(law):
    owner,ctx,_,_ = fixture()
    sampler = TimestepSampler.from_config(law)
    torch.manual_seed(39)
    ctx.timesteps = sampler.sample(2, torch.device("cpu"))
    assert torch.all((ctx.timesteps >= .15) & (ctx.timesteps <= .85))
    owner.timestep_sampler = sampler
    reference = deepcopy(owner.transformer)
    noisy,time = native_inputs(owner,ctx.latents,owner._active_mnt_noise,ctx.timesteps)
    prediction = reference(noisy,time,ctx.text_embeddings,y_mask=ctx.attention_mask).x
    expected = (prediction-(owner._active_mnt_noise-ctx.latents)).square().mean()
    expected.backward()
    result = Iris3BArchHandler().train_step(owner,ctx)[0]
    torch.testing.assert_close(result,expected,rtol=0,atol=0)
    result.backward()
    for (name,left),(_,right) in zip(owner.transformer.named_parameters(),reference.named_parameters()):
        if left.grad is not None:
            torch.testing.assert_close(left.grad,right.grad,rtol=1e-6,atol=1e-8,msg=name)


@pytest.mark.parametrize("law", LAWS)
def test_shared_stratification_preserves_sampler_quantiles_or_beta_fallback(law):
    sampler = TimestepSampler.from_config(law)
    owner = SimpleNamespace(config={"stratified_timesteps":True},device=torch.device("cpu"),log_prefix="[Iris]")
    torch.manual_seed(57)
    if law["distribution"] == "beta":
        assert BaseTrainer._stratified_mnt_timesteps(owner,sampler,3,2) is None
        assert owner._stratified_timesteps_warned
        return
    edges = torch.arange(3).unsqueeze(1)
    uniforms = (edges+torch.rand(3,2))/3
    expected = sampler.icdf(uniforms)
    expected = expected[torch.randperm(3)]
    torch.manual_seed(57)
    actual = BaseTrainer._stratified_mnt_timesteps(owner,sampler,3,2)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    owner.config["stratified_timesteps"] = False
    assert BaseTrainer._stratified_mnt_timesteps(owner,sampler,3,2) is None
    owner.config["stratified_timesteps"] = True
    assert BaseTrainer._stratified_mnt_timesteps(owner,sampler,1,2) is None


@pytest.mark.parametrize("method", ["full","lora"])
@pytest.mark.parametrize("mode,alpha", [("independent",.7),("shared",.7),("antithetic",.7),
                                         ("trajectory",0.),("trajectory",.7),("trajectory",1.)])
def test_real_mnt_window_noisy_inputs_and_optimizer_updates(tmp_path,monkeypatch,method,mode,alpha):
    from iris_3b_full_trainer_test import setup
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.ops import iris_3b_ops
    original,data,root = setup(tmp_path,monkeypatch,"pre_encoded_cache")
    original.cleanup()
    kind = FullParameterTrainer if method == "full" else LoRATrainer
    owner = kind(model_path=str(root),output_dir=str(tmp_path/"mnt"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",train_config={"seed":17,"text_encoding_mode":"pre_encoded_cache",
                                                 "stratified_timesteps":True,"lr_warmup_steps":0})
    passes=[]
    draws=[]
    original_noise = iris_3b_ops.training_noise_like
    def noise(trainer,clean):
        value = original_noise(trainer,clean)
        draws.append((clean.detach().clone(),value.detach().clone()))
        return value
    monkeypatch.setattr(iris_3b_ops,"training_noise_like",noise)
    original_step = owner.arch.train_step
    def step(trainer,ctx):
        inputs=[]
        handle=trainer.transformer.register_forward_pre_hook(lambda module,args:inputs.append(args[:2]))
        try:
            result = original_step(trainer,ctx)
        finally:
            handle.remove()
        clean,epsilon = draws[-1]
        expected = native_inputs(trainer,clean,epsilon,ctx.timesteps)
        assert len(inputs)==1
        for actual,wanted in zip(inputs[0],expected):
            torch.testing.assert_close(actual,wanted,rtol=0,atol=0)
        passes.append(ctx.timesteps.detach().clone())
        return result
    monkeypatch.setattr(owner.arch,"train_step",step)
    try:
        owner.train([data],num_epochs=1,total_steps=3,batch_size=1,multi_noise_timesteps=3,
            multi_noise_mode=mode,trajectory_blend_alpha=alpha,timestep_sampling_config=LAWS[0],
            optimizer_type="adamw",lr_scheduler_type="constant",save_every_n_steps=3,
            sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
        assert len(passes)==len(draws)==3
        quantiles = torch.cat(passes).sub(.15).div(.7)
        assert torch.equal((quantiles*3).long().sort().values,torch.arange(3))
        noise_values = [value for _,value in draws]
        if mode == "shared" or (mode == "trajectory" and alpha == 1.):
            assert all(torch.equal(value,noise_values[0]) for value in noise_values)
        elif mode == "antithetic":
            torch.testing.assert_close(noise_values[1],-noise_values[0],rtol=0,atol=0)
            assert not torch.equal(noise_values[2],noise_values[0])
        else:
            assert all(not torch.equal(a,b) for i,a in enumerate(noise_values) for b in noise_values[i+1:])
        assert owner._optimizer_update_step == 3
        assert (owner.output_dir/"mnt_step_000003.safetensors").is_file()
    finally:
        owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("alpha", [0.,.7,1.])
def test_trajectory_noise_matches_independent_anchor_innovation_formula(monkeypatch,alpha):
    clean = torch.zeros(2,3,8,12)
    raw = [torch.full_like(clean,value) for value in (.2,-.5,.8,1.1)]
    draws = iter(raw)
    monkeypatch.setattr(MNTNoiseWindow,"_draw",staticmethod(lambda reference:next(draws)))
    window = MNTNoiseWindow("trajectory",3,alpha)
    actual = [window.noise_for(index,clean) for index in range(3)]
    if alpha == 0.:
        expected = raw[:3]
    elif alpha == 1.:
        expected = [raw[0]]*3
    else:
        expected = [raw[0]*alpha+value*(1-alpha*alpha)**.5 for value in raw[1:]]
    for left,right in zip(actual,expected):
        torch.testing.assert_close(left,right,rtol=0,atol=1e-7)


@pytest.mark.parametrize("times", [[0.,1.],[.0001,.9999]])
def test_density_endpoints_use_native_discrete_clamp(monkeypatch,times):
    owner,ctx,_,_ = fixture()
    ctx.timesteps = torch.tensor(times)
    inputs=[]
    handle=owner.transformer.register_forward_pre_hook(lambda module,args:inputs.append(args[:2]))
    try:
        Iris3BArchHandler().train_step(owner,ctx)
    finally:
        handle.remove()
    expected = native_inputs(owner,ctx.latents,owner._active_mnt_noise,ctx.timesteps)
    for actual,wanted in zip(inputs[0],expected):
        torch.testing.assert_close(actual,wanted,rtol=0,atol=0)


@pytest.mark.parametrize("method", ["full","lora"])
def test_actual_resume_morph_advances_by_applied_mnt_updates(tmp_path,monkeypatch,method):
    from iris_3b_full_trainer_test import setup
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.timestep_sampler import LogitNormalTimestepSampler
    original,data,root = setup(tmp_path,monkeypatch,"pre_encoded_cache")
    original.cleanup()
    kind = FullParameterTrainer if method == "full" else LoRATrainer
    options = dict(model_path=str(root),output_dir=str(tmp_path/"morph"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",train_config={"seed":17,"text_encoding_mode":"pre_encoded_cache",
                                                 "stratified_timesteps":True,"lr_warmup_steps":0})
    train_options = dict(batch_size=1,multi_noise_timesteps=3,multi_noise_mode="trajectory",
        trajectory_blend_alpha=.7,optimizer_type="adamw",lr_scheduler_type="constant",
        save_every_n_steps=3,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
    owner = kind(**options)
    try:
        owner.train([data],num_epochs=1,total_steps=3,timestep_sampling_config=LAWS[0],**train_options)
        assert owner._optimizer_update_step == 3
        checkpoint = owner.output_dir/"morph_step_000003.safetensors"
        resumed = kind(**options,resume_from_checkpoint=str(checkpoint))
        original_load = resumed.load_optimizer_state
        loaded=[]
        def load(*args,**kwargs):
            result=original_load(*args,**kwargs)
            loaded.append(result)
            return result
        monkeypatch.setattr(resumed,"load_optimizer_state",load)
        observations=[]
        original_step = resumed.arch.train_step
        def step(trainer,ctx):
            morph=trainer._timestep_morph
            assert morph is not None
            state=morph.state()
            observations.append(trainer._optimizer_update_step)
            assert state["start_update"] == 3 and state["steps"] == 3
            inputs=[]
            handle=trainer.transformer.register_forward_pre_hook(lambda module,args:inputs.append(args[:2]))
            try:
                result=original_step(trainer,ctx)
            finally:
                handle.remove()
            expected=native_inputs(trainer,ctx.latents,trainer._active_mnt_noise,ctx.timesteps)
            for actual,wanted in zip(inputs[0],expected):
                torch.testing.assert_close(actual,wanted,rtol=0,atol=0)
            return result
        monkeypatch.setattr(resumed.arch,"train_step",step)
        target = dict(LAWS[2],morph=dict(enabled=True,steps=3,curve="linear",interpolation="quantile"))
        try:
            resumed.train([data],num_epochs=2,total_steps=6,resume_from_checkpoint=str(checkpoint),
                          timestep_sampling_config=target,**train_options)
            assert loaded == [True]
            assert observations == [3,4,5]
            assert resumed._optimizer_update_step == 6
            assert resumed._timestep_morph is None
            assert isinstance(resumed.timestep_sampler,LogitNormalTimestepSampler)
            assert resumed._timestep_morph_state() is None
            assert (resumed.output_dir/"morph_step_000006.safetensors").is_file()
        finally:
            resumed.cleanup()
    finally:
        owner.cleanup()
    assert not torch.cuda.is_initialized()

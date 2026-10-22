"""Public Iris scheduler curves, accumulation clocks and optimizer continuation."""
import math

import pytest
import torch

from iris_3b_full_trainer_test import setup, cpu_threads
from core.training.lr_schedules import LR_SCHEDULER_NAMES


def oracle(name, step, interval):
    total, warmup = 8 // interval, 2 // interval
    if step < warmup:
        return step / warmup
    q = min(1., max(0., (step-warmup)/(total-warmup)))
    if name in {"constant", "constant_with_warmup"}:
        shape = 1.
    elif name in {"linear", "polynomial"}:
        shape = 1-q
    elif name == "cosine":
        shape = (1+math.cos(math.pi*q))/2
    elif name == "cosine_with_restarts":
        elapsed, cycle = step-warmup, 4 // interval
        index, phase = divmod(elapsed, cycle)
        shape = .7**index * (1+math.cos(math.pi*phase/cycle))/2
    else:
        start = round(.5*total) if name == "plateau_cosine_floor" else 4 // interval
        if name == "rex":
            start = warmup
        length = total-start if name != "wsd" else 4 // interval
        q = min(1., max(0., (step-start)/length))
        shape = ((1-q)/(1-q/2) if name == "rex" else
                 (1+math.cos(math.pi*q))/2 if name == "plateau_cosine_floor" else 1-q)
    return .2 + .8*shape


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("method", ["full", "lora"])
@pytest.mark.parametrize("interval", [1, 2])
@pytest.mark.parametrize("schedule", LR_SCHEDULER_NAMES)
def test_actual_optimizer_curves_and_midrun_checkpoint_resume(tmp_path, monkeypatch, method, interval, schedule, grouped):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    original, data, root = setup(tmp_path, monkeypatch, "pre_encoded_cache")
    original.cleanup()
    kind = FullParameterTrainer if method == "full" else LoRATrainer
    options = dict(model_path=str(root), output_dir=str(tmp_path/"schedule"), device="cpu",
        weight_dtype="fp32", training_dtype="fp32", vae_dtype="fp32", mixed_precision=False,
        attention_backend="native", learning_rate=.003, optimizer_warmup_steps=2, optimizer_beta1=.8,
        optimizer_beta2=.95, optimizer_epsilon=1e-6, optimizer_weight_decay=.04,
        train_config=dict(seed=17, text_encoding_mode="pre_encoded_cache",
            lr_warmup_steps=2, lr_floor_ratio=.2, lr_decay_start_ratio=.5,
            lr_decay_start_step=4, lr_decay_steps=4, lr_decay_shape="linear",
            lr_cycle_steps=4, lr_cycle_peak_decay=.7,
            lr_layer_decay=.5 if grouped else 1.,
            lr_group_schedules={"unet":schedule} if grouped else None))
    def observe(owner):
        records=[]
        original_setup=owner.setup_optimizer
        def build(*args, **kwargs):
            result=original_setup(*args, **kwargs)
            for group in owner.optimizer.param_groups:
                assert group["betas"] == (.8,.95)
                assert group["eps"] == 1e-6 and group["weight_decay"] == .04
            original_step=owner.lr_scheduler.step
            def step(*a, **kw):
                result=original_step(*a, **kw)
                records.append((owner.lr_scheduler.last_epoch, tuple(group["lr"] for group in owner.optimizer.param_groups)))
                return result
            monkeypatch.setattr(owner.lr_scheduler,"step",step)
            return result
        monkeypatch.setattr(owner,"setup_optimizer",build)
        return records
    def train(owner):
        owner.train([data],num_epochs=8,total_steps=8,batch_size=1,
            resume_from_checkpoint=owner.resume_from_checkpoint,optimizer_type="adamw",
            lr_scheduler_type="constant" if grouped else schedule,gradient_accumulation_steps=interval,max_grad_norm=.07,
            save_every_n_steps=4,max_optimizer_saves_to_keep=3,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
    def check(records, trainer):
        base=[group["initial_lr"] for group in trainer.optimizer.param_groups]
        assert len(base) == (3 if grouped else 1)
        for step,rates in records:
            assert rates == pytest.approx([rate*oracle(schedule,step,interval) for rate in base],rel=1e-12,abs=1e-15)
    clipped=[]
    original_clip=torch.nn.utils.clip_grad_norm_
    def clip(parameters, max_norm, *args, **kwargs):
        parameters=list(parameters)
        gradients=[p.grad for p in parameters if p.grad is not None]
        before=[g.detach().clone() for g in gradients]
        norm=torch.linalg.vector_norm(torch.cat([g.flatten().double() for g in before]))
        result=original_clip(parameters,max_norm,*args,**kwargs)
        scale=min(1., float(max_norm)/(float(norm)+1e-6))
        for actual, saved in zip(gradients,before):
            torch.testing.assert_close(actual,saved*scale,rtol=2e-6,atol=1e-9)
        assert float(result) == pytest.approx(float(norm),rel=2e-6)
        clipped.append(float(max_norm))
        return result
    monkeypatch.setattr(torch.nn.utils,"clip_grad_norm_",clip)
    owner=kind(**options)
    records=observe(owner)
    try:
        train(owner)
        check(records, owner)
        assert [step for step,_ in records] == list(range(1,8//interval+1))
        path=owner.output_dir/"schedule_step_000004.safetensors"
        assert path.is_file()
        resumed=kind(**options,resume_from_checkpoint=str(path))
        again=observe(resumed)
        loaded=[]
        original_load=resumed.load_optimizer_state
        def load(*a,**kw):
            result=original_load(*a,**kw);loaded.append(result);return result
        monkeypatch.setattr(resumed,"load_optimizer_state",load)
        try:
            train(resumed)
            assert loaded == [True]
            check(again, resumed)
            assert again[-1] == records[-1]
            assert [step for step,_ in again if step>4//interval] == list(range(4//interval+1,8//interval+1))
        finally:
            resumed.cleanup()
    finally:
        owner.cleanup()
    assert clipped and set(clipped) == {.07}
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("method", ["lora", "full_finetune"])
@pytest.mark.parametrize("schedule", LR_SCHEDULER_NAMES)
def test_iris_request_yaml_edit_roundtrip_preserves_scheduler_and_optimizer_settings(tmp_path, monkeypatch, method, schedule):
    import yaml
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    original, _, root = setup(tmp_path,monkeypatch,"pre_encoded_cache")
    original.cleanup()
    values=dict(lr_scheduler=schedule, lr_warmup_steps=2, lr_floor_ratio=.2,
        lr_decay_start_ratio=.5, lr_decay_start_step=4, lr_decay_steps=4,
        lr_decay_shape="linear", lr_cycle_steps=4, lr_cycle_peak_decay=.7,
        optimizer_beta1=.8, optimizer_beta2=.95, optimizer_epsilon=1e-6,
        optimizer_weight_decay=.04, max_grad_norm=.07, max_optimizer_saves_to_keep=3,
        lr_group_schedules={"unet":"plateau_cosine_floor"})
    request=TrainingRunCreateRequest(training_method=method,base_model_path=str(root),total_steps=8,**values)
    generate=(TrainingConfigGenerator().generate_lora_config if method=="lora" else
              TrainingConfigGenerator().generate_full_finetune_config)
    config=yaml.safe_load(generate(request.model_dump(),run_name="schedule",
        base_model_path=str(root),output_dir=str(tmp_path/"schedule"),
        dataset_configs=[{"dataset_id":1,"path":str(tmp_path)}],sample_prompts=[]))
    process=config["config"]["process"][0]
    assert process["train"]["optimizer_warmup_steps"] == 2
    back=_extract_request_params_from_yaml(process,job=method)
    for key,value in values.items():
        assert back[key] == value, key

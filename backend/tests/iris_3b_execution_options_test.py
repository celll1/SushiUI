"""Iris execution settings survive API, YAML and actual trainer restoration."""
from copy import deepcopy
from dataclasses import replace
import asyncio
from types import SimpleNamespace
from pathlib import Path
import pytest
import torch
import yaml
from iris_3b_component_contract_test import package
from iris_3b_full_trainer_test import setup,cpu_threads
from api.param_defaults import TRAINING_DEFAULTS


@pytest.mark.parametrize("method",["lora","full_finetune"])
@pytest.mark.parametrize("legacy",[True,False,"true","false"])
@pytest.mark.parametrize("backend",["omitted",None,"native","flash"])
def test_public_legacy_attention_and_string_priority(package,tmp_path,method,legacy,backend):
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    args=dict(base_model_path=str(package),training_method=method,total_steps=4,use_flash_attention=legacy)
    if backend!="omitted":args["attention_backend"]=backend
    expected=("flash" if legacy in (True,"true") else TRAINING_DEFAULTS["attention_backend"]) if backend in ("omitted",None) else backend
    request=TrainingRunCreateRequest(**args)
    assert request.attention_backend==expected and request.use_flash_attention==(expected!="native")
    generate=getattr(TrainingConfigGenerator,"generate_"+method+"_config")
    section=yaml.safe_load(generate(request.model_dump(),run_name="execution",base_model_path=str(package),output_dir=str(tmp_path)))["config"]["process"][0]["train"]
    assert section["attention_backend"]==expected and section["use_flash_attention"]==(expected!="native")


@pytest.mark.parametrize("method",["full","lora"])
@pytest.mark.parametrize("source",["argument","config","explicit_string","config_string"])
def test_actual_legacy_resolution_persistence_dispatch_and_optimizer_resume(tmp_path,monkeypatch,method,source):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.attention.registry import BACKENDS
    first,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");first.cleanup()
    config=dict(seed=17,text_encoding_mode="pre_encoded_cache")
    opts={}
    if source=="argument":opts["use_flash_attention"]=True
    if source in ("config","explicit_string","config_string"):config["use_flash_attention"]=True
    if source=="explicit_string":opts["attention_backend"]="native"
    if source=="config_string":config["attention_backend"]="sdpa"
    expected="native" if source in ("explicit_string","config_string") else "flash"
    # Preserve real dispatch and native math; external CUDA execution is unmeasured.
    calls=[];kernel=BACKENDS["native"].fn
    def flash(q,k,v,**kw):
        calls.append(q.shape);return kernel(q,k,v,**kw)
    monkeypatch.setitem(BACKENDS,"flash",replace(BACKENDS["flash"],fn=flash,needs_half_dtype=False))
    cls=FullParameterTrainer if method=="full" else LoRATrainer
    output=tmp_path/"execution";output.mkdir()
    record=output/"execution_config.yaml"
    def reset():record.write_text(yaml.safe_dump({"config":{"process":[{"train":dict(config)}]}}),encoding="utf-8")
    reset()
    args=dict(model_path=str(root),output_dir=str(output),device="cpu",weight_dtype="fp32",
        training_dtype="fp32",mixed_precision=False,train_config=config,**opts)
    if method=="lora":args.update(lora_rank=4,lora_alpha=6)
    def check(trainer):
        assert trainer.attention_backend==trainer.config["attention_backend"]==expected
        assert trainer.use_flash_attention==trainer.config["use_flash_attention"]==(expected!="native")
        section=yaml.safe_load(record.read_text(encoding="utf-8"))["config"]["process"][0]["train"]
        assert section["attention_backend"]==expected and section["use_flash_attention"]==(expected!="native")
    def run(trainer,steps):
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,optimizer_type="adamw",
            save_every_n_steps=2,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu",
            gradient_accumulation_steps=2,multi_noise_timesteps=2)
    owner=cls(**args)
    try:
        check(owner);before=deepcopy(owner.transformer.state_dict());run(owner,2)
        assert any(not torch.equal(value,owner.transformer.state_dict()[name]) for name,value in before.items())
        assert bool(calls)==(expected=="flash")
        checkpoint=next(output.glob("*step_000002.safetensors"));owner.cleanup()
        persisted=yaml.safe_load(record.read_text(encoding="utf-8"))["config"]["process"][0]["train"]
        resumed=cls(**dict(args,train_config=persisted,resume_from_checkpoint=str(checkpoint)))
        try:
            check(resumed);restored=[];original=resumed.load_optimizer_state
            def load(*a,**kw):
                value=original(*a,**kw);restored.append(value);return value
            monkeypatch.setattr(resumed,"load_optimizer_state",load)
            run(resumed,4);assert restored==[True]
            assert list(output.glob("*step_000004.safetensors"))
        finally:resumed.cleanup()
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("flag",["false",1,None])
def test_raw_bad_legacy_flag_before_weights(package,tmp_path,monkeypatch,flag):
    from core.training.full_parameter_trainer import FullParameterTrainer
    def forbidden(*a,**kw):pytest.fail("bad legacy flag reached Iris weights")
    monkeypatch.setattr("core.models.iris_3b.loader.load_components",forbidden)
    with pytest.raises(ValueError,match="Iris use_flash_attention requires"):
        FullParameterTrainer(model_path=str(package),output_dir=str(tmp_path/"invalid"),device="cpu",
            weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,train_config=dict(use_flash_attention=flag))


@pytest.mark.parametrize("method",["lora","full_finetune"])
@pytest.mark.parametrize("legacy",[None,"lora","loha","full_finetune"])
def test_deprecated_network_type_does_not_dispatch(package,tmp_path,method,legacy):
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    request=TrainingRunCreateRequest(base_model_path=str(package),training_method=method,total_steps=4,network_type=legacy)
    assert TrainingRunCreateRequest.model_fields["network_type"].deprecated
    generate=getattr(TrainingConfigGenerator,"generate_"+method+"_config")
    section=yaml.safe_load(generate(request.model_dump(),run_name="network",base_model_path=str(package),output_dir=str(tmp_path)))["config"]["process"][0]
    assert section["network"]["type"]==method
    assert "network_type" not in section["train"]


@pytest.mark.parametrize("method",["lora","full_finetune"])
@pytest.mark.parametrize("index",[None,0,2])
def test_gpu_index_api_yaml_and_fake_child_environment(package,tmp_path,monkeypatch,method,index):
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator,preserve_unmodelled_train_keys
    from core.training.training_process import TrainingProcessManager,TrainingProcess
    request=TrainingRunCreateRequest(base_model_path=str(package),training_method=method,total_steps=4,gpu_index=index)
    generate=getattr(TrainingConfigGenerator,"generate_"+method+"_config")
    kwargs=dict(run_name="pinned",base_model_path=str(package),output_dir=str(tmp_path))
    source=generate(request.model_dump(),**kwargs)
    cleared=generate(dict(request.model_dump(),gpu_index=None),**kwargs)
    result,preserved=preserve_unmodelled_train_keys(source,cleared)
    assert yaml.safe_load(source)["config"]["process"][0]["train"]["gpu_index"]==index
    assert yaml.safe_load(result)["config"]["process"][0]["train"]["gpu_index"] is None
    assert not preserved
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","GPU-A,GPU-B,GPU-C")
    seen=[]
    async def spawn(*args,**kw):seen.append((args,kw));return SimpleNamespace(pid=99999)
    async def monitor(*args,**kw):pass
    monkeypatch.setattr(asyncio,"create_subprocess_exec",spawn)
    monkeypatch.setattr(TrainingProcess,"_monitor_logs",monitor)
    manager=TrainingProcessManager()
    process=manager.create_process(run_id=1,config_path=str(tmp_path/"fake.yaml"),output_dir=str(tmp_path),gpu_index=index)
    asyncio.run(process.start())
    assert len(seen)==1
    child=seen[0][1]["env"]
    assert child["CUDA_VISIBLE_DEVICES"]==("GPU-A,GPU-B,GPU-C" if index is None else ["GPU-A","GPU-B","GPU-C"][index])
    assert __import__("os").environ["CUDA_VISIBLE_DEVICES"]=="GPU-A,GPU-B,GPU-C"
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("value",[False,0,"unknown"])
def test_bad_raw_backend_cannot_hide_in_legacy_config(package,tmp_path,monkeypatch,value):
    from core.training.full_parameter_trainer import FullParameterTrainer
    def forbidden(*a,**kw):pytest.fail("bad backend reached weights")
    monkeypatch.setattr("core.models.iris_3b.loader.load_components",forbidden)
    with pytest.raises(ValueError,match="attention backend"):
        FullParameterTrainer(model_path=str(package),output_dir=str(tmp_path/"bad_backend"),device="cpu",
            weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,
            train_config=dict(attention_backend=value,use_flash_attention=True))

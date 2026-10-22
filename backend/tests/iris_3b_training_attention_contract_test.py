"""Iris resolves and persists the registry it actually executes on resume."""
from pathlib import Path
import pytest
import torch
import yaml
from iris_3b_full_trainer_test import setup, cpu_threads
from iris_3b_component_contract_test import package
from core.models.iris_3b.training_contract import resolve_training_attention_impl


@pytest.mark.parametrize("value",["diffusers","unknown","",False,True,0])
def test_raw_registry_refusal(value):
    with pytest.raises(ValueError,match="attention_impl"):
        resolve_training_attention_impl({"attention_impl":value})


@pytest.mark.parametrize("method",["lora","full_finetune"])
@pytest.mark.parametrize("strict",[False,True])
@pytest.mark.parametrize("value",["diffusers","unknown"])
def test_api_rejects_unused_registry_before_weights(package,method,strict,value):
    from api.routes import TrainingRunCreateRequest
    with pytest.raises(ValueError,match="Iris attention_impl requires conduit"):
        TrainingRunCreateRequest(base_model_path=str(package),training_method=method,
            strict_validation=strict,attention_impl=value)
    assert TrainingRunCreateRequest(base_model_path=str(package),training_method=method,
        attention_impl=None).attention_impl is None


@pytest.mark.parametrize("method",["lora","full_finetune"])
@pytest.mark.parametrize("source",["argument","config","masked_config"])
@pytest.mark.parametrize("value",["diffusers","unknown"])
def test_direct_constructor_refuses_before_loading_and_does_not_rewrite(package,tmp_path,monkeypatch,method,source,value):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    def forbidden(*args,**kwargs):pytest.fail("non-conduit request reached weight loading")
    monkeypatch.setattr("core.models.iris_3b.loader.load_components",forbidden)
    output=tmp_path/"invalid";output.mkdir()
    path=output/"invalid_config.yaml"
    original=yaml.safe_dump({"config":{"process":[{"train":{"marker":"unchanged"}}]}})
    path.write_text(original,encoding="utf-8")
    options={"attention_impl":value} if source=="argument" else {}
    config={} if source=="argument" else {"attention_impl":value}
    if source=="masked_config":options["attention_impl"]="conduit"
    cls=FullParameterTrainer if method=="full_finetune" else LoRATrainer
    with pytest.raises(ValueError,match="Iris attention_impl requires conduit"):
        cls(model_path=str(package),output_dir=str(output),device="cpu",weight_dtype="fp32",
            training_dtype="fp32",mixed_precision=False,attention_backend="native",
            train_config=config,**options)
    assert path.read_text(encoding="utf-8")==original


@pytest.mark.parametrize("method",["full","lora"])
@pytest.mark.parametrize("source",["omitted","null","config","argument"])
def test_actual_fresh_and_resume_execute_and_persist_conduit(tmp_path,monkeypatch,method,source):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    seed_owner,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache")
    seed_owner.cleanup()
    cls=FullParameterTrainer if method=="full" else LoRATrainer
    output=tmp_path/"actual";output.mkdir()
    record=output/"actual_config.yaml"
    config={"seed":17,"text_encoding_mode":"pre_encoded_cache"}
    if source=="null":config["attention_impl"]=None
    if source=="config":config["attention_impl"]="conduit"
    arguments={"attention_impl":"conduit"} if source=="argument" else {}
    options=dict(model_path=str(root),output_dir=str(output),device="cpu",weight_dtype="fp32",
        training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,attention_backend="native",
        train_config=config,**arguments)
    if method=="lora":options.update(lora_rank=4,lora_alpha=6)
    def run(owner,steps):
        owner.train([data],num_epochs=steps,total_steps=steps,batch_size=1,
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
            base_resolutions=[32],text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
    def assert_registry(owner):
        assert owner.attention_impl==owner.config["attention_impl"]=="conduit"
        assert yaml.safe_load(record.read_text(encoding="utf-8"))["config"]["process"][0]["train"]["attention_impl"]=="conduit"
    def reset_record():
        record.write_text(yaml.safe_dump({"config":{"process":[{"train":dict(config)}]}}),encoding="utf-8")
    reset_record();owner=cls(**options)
    try:
        assert_registry(owner)
        run(owner,1)
        checkpoint=output/"actual_step_000001.safetensors";assert checkpoint.is_file()
        expected={name:value.detach().clone() for name,value in owner.transformer.state_dict().items()}
    finally:owner.cleanup()
    reset_record();resumed=cls(**dict(options,resume_from_checkpoint=str(checkpoint)))
    try:
        assert_registry(resumed)
        for name,value in resumed.transformer.state_dict().items():
            torch.testing.assert_close(value,expected[name],rtol=0,atol=0)
        run(resumed,2)
        assert (output/"actual_step_000002.safetensors").is_file()
        assert any(not torch.equal(value,expected[name]) for name,value in resumed.transformer.state_dict().items())
    finally:resumed.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("resuming",[False,True])
@pytest.mark.parametrize("requested",[None,"conduit","diffusers"])
def test_shared_noniris_resolution_and_successful_persistence(tmp_path,monkeypatch,resuming,requested):
    from core.training.base_trainer import BaseTrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    owner=FullParameterTrainer.__new__(FullParameterTrainer)
    expected=requested if requested is not None else ("diffusers" if resuming else "conduit")
    record=tmp_path/(tmp_path.name+"_config.yaml")
    record.write_text(yaml.safe_dump({"config":{"process":[{"train":{}}]}}),encoding="utf-8")
    observed=[]
    def load(self):
        observed.append(self.attention_impl)
        assert "attention_impl" not in yaml.safe_load(record.read_text(encoding="utf-8"))["config"]["process"][0]["train"]
        for name in ("sdxl","zimage","flux2","anima","lens","ideogram4","minit2i","iris_3b",
            "krea2","qwen_image_21","ming_image_01","ltx2","minimax_h3","acestep","sensenova",
            "sensenova_sdxl_chimera","yue2"):
            setattr(self,"is_"+name,False)
    monkeypatch.setattr(BaseTrainer,"_load_model_components",load)
    monkeypatch.setattr(BaseTrainer,"_setup_repa",lambda self:None)
    try:
        BaseTrainer.__init__(owner,model_path="unused.safetensors",output_dir=str(tmp_path),device="cpu",
            weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,attention_backend="native",
            attention_impl=requested,resume_from_checkpoint="latest" if resuming else None)
        assert observed==[expected] and owner.attention_impl==expected
        assert yaml.safe_load(record.read_text(encoding="utf-8"))["config"]["process"][0]["train"]["attention_impl"]==expected
    finally:
        if hasattr(owner,"writer"):owner.writer.close()
    assert not torch.cuda.is_initialized()

"""Iris structural adapter ownership, strict resume and request restoration."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from iris_3b_initialization_test import prepared, fit, cpu_threads, cpu_only
from core.models.iris_3b.residual_unet import restore_topology
from core.models.iris_3b.lora import generation_adapters, iter_lora_slots
from core.training.adapters.iris_3b_adapter import Iris3BLoRAAdapter
from core.training.lora_trainer import LoRATrainer
from core.rewiring.training_adapters import prepare_hybrid_resume


def owner(model, cfg, algorithm, decompose):
    trainer=SimpleNamespace(transformer=model, iris_3b_config=cfg,
        arch=SimpleNamespace(name="iris_3b"), is_iris_3b=True,
        train_unet=True, train_text_encoder=False, text_encoder=torch.nn.Linear(32,32),
        config={"training_method":"lora"}, lora_layers={},
        adapter_algorithm=algorithm, weight_decompose=decompose, adapter_config={},
        lora_rank=4, lora_alpha=6, lora_dropout=0., output_dtype=torch.float32,
        learning_rate=.001, unet_lr=.001, log_prefix="[IrisHybridTest]")
    trainer.adapter=Iris3BLoRAAdapter(trainer,4,6,torch.float32)
    return trainer


@pytest.mark.parametrize("native_resume",[False,True])
@pytest.mark.parametrize("algorithm,decompose",[("lora",False),("loha",False),("lokr",False),("lora",True),("loha",True),("lokr",True)])
def test_fitted_hybrid_adapter_update_resume_and_generation(tmp_path,algorithm,decompose,native_resume):
    model,cfg,native,phases,kwargs=prepared(tmp_path)
    fit(model,phases,kwargs)
    base=deepcopy(model)
    trainer=owner(model,cfg,algorithm,decompose)
    LoRATrainer._apply_lora(trainer)
    assert not any(path.startswith("rewiring_modules") for _,_,path in iter_lora_slots(model))
    groups=trainer.adapter.arch_param_groups(trainer.lora_layers)
    params=[p for group in groups for p in group["params"]]
    assert len(params)==len(set(map(id,params)))
    structural=list(model.rewiring_modules.parameters())
    assert set(map(id,structural)) <= set(map(id,params))
    frozen={key:p.detach().clone() for key,p in model.named_parameters() if not p.requires_grad}
    before=deepcopy(model.rewiring_modules.state_dict())
    example=phases[0].examples[0]
    def forward(candidate):return candidate(*example.args,**example.kwargs).x
    optimizer=torch.optim.AdamW(groups)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        forward(model).square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in structural)
        optimizer.step()
    assert any(not torch.equal(value,model.rewiring_modules.state_dict()[key]) for key,value in before.items())
    assert all(torch.equal(value,dict(model.named_parameters())[key]) for key,value in frozen.items())
    path=tmp_path/"hybrid.safetensors"
    trainer.adapter.save_checkpoint(trainer.lora_layers,2,1,path)
    with safe_open(str(path),framework="pt",device="cpu") as handle:
        metadata=handle.metadata()
        assert metadata["sushi.rewiring.full_module"]=="1"
        assert "rewiring_modules.alpha" not in handle.keys()
    resumed_model=deepcopy(native if native_resume else base)
    resumed=owner(resumed_model,cfg,algorithm,decompose)
    prepare_hybrid_resume(resumed,path)
    LoRATrainer._apply_lora(resumed)
    ids=list(map(id,resumed_model.rewiring_modules.parameters()))
    assert LoRATrainer.load_checkpoint(resumed,str(path))==2
    assert ids==list(map(id,resumed_model.rewiring_modules.parameters()))
    torch.testing.assert_close(forward(resumed_model),forward(model),rtol=0,atol=0)
    for inference in (deepcopy(native),deepcopy(base)):
        original=getattr(inference,"rewiring_modules",None)
        previous=deepcopy(inference.state_dict())
        for cancelled in (False,True):
            try:
                with generation_adapters(inference,[{"path":str(path),"strength":1.}],resolve_path=str):
                    torch.testing.assert_close(forward(inference),forward(model),rtol=1e-5,atol=1e-6)
                    if cancelled:raise RuntimeError("cancelled")
            except RuntimeError as error:assert str(error)=="cancelled"
            assert getattr(inference,"rewiring_modules",None) is original
            assert set(previous)==set(inference.state_dict())
            assert all(torch.equal(value,inference.state_dict()[key]) for key,value in previous.items())
    tensors=load_file(str(path))
    tensors[next(key for key in tensors if key.startswith("rewiring_modules."))].fill_(float("nan"))
    broken=tmp_path/"broken.safetensors";save_file(tensors,str(broken),metadata=metadata)
    previous=deepcopy(resumed_model.state_dict())
    with pytest.raises(ValueError):LoRATrainer.load_checkpoint(resumed,str(broken))
    assert all(torch.equal(value,resumed_model.state_dict()[key]) for key,value in previous.items())
    for config in ({"strength":.5},{"strength":1.,"step_range":[500,1000]}):
        with pytest.raises(ValueError,match="strength one"):
            with generation_adapters(native,[{"path":str(path),**config}],resolve_path=str):pass
        assert not hasattr(native,"rewiring_modules")
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("resume",["explicit","latest"])
def test_shared_dataset_hybrid_lora_optimizer_continuation(tmp_path,monkeypatch,resume):
    from iris_3b_full_trainer_test import setup
    from core.models.iris_3b.loader import save_model
    original,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache")
    original.cleanup()
    (tmp_path/"fit").mkdir()
    model,cfg,_,phases,kwargs=prepared(tmp_path/"fit")
    fit(model,phases,kwargs)
    root=save_model(model,cfg,tmp_path/"base.safetensors")
    options=dict(model_path=str(root),output_dir=str(tmp_path/"hybrid_run"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",lora_rank=4,lora_alpha=6,
        train_config={"seed":17,"text_encoding_mode":"pre_encoded_cache"})
    trainer=LoRATrainer(**options)
    def run(candidate,steps):
        candidate.train([data],num_epochs=steps,total_steps=steps,batch_size=1,
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
            base_resolutions=[32],text_encoding_mode="pre_encoded_cache",
            latent_encoding_mode="onthefly_gpu")
    try:
        before=deepcopy(trainer.transformer.rewiring_modules.state_dict())
        run(trainer,1)
        path=trainer.output_dir/"hybrid_run_step_000001.safetensors"
        assert path.is_file()
        assert any(not torch.equal(value,trainer.transformer.rewiring_modules.state_dict()[key]) for key,value in before.items())
        resumed=LoRATrainer(**(options|{"resume_from_checkpoint":str(path) if resume=="explicit" else "latest"}))
        try:
            for name,layer in trainer.lora_layers.items():
                for key,value in layer.branch_tensors().items():
                    assert torch.equal(value,resumed.lora_layers[name].branch_tensors()[key])
            run(resumed,2)
            assert (resumed.output_dir/"hybrid_run_step_000002.safetensors").is_file()
            assert any("rewiring_modules" in name for name in resumed._build_ema_param_name_map().values())
        finally:resumed.cleanup()
    finally:trainer.cleanup()


@pytest.mark.parametrize("algorithm",["lora","loha","lokr"])
@pytest.mark.parametrize("decompose",[False,True])
def test_api_yaml_and_frontend_allow_validated_hybrid_lora(monkeypatch,algorithm,decompose):
    import yaml
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _prepare_training_process_config
    from core.model_loader import ModelLoader
    from core.models.iris_3b.residual_unet import stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from iris_3b_rewiring_test import fixture
    _,cfg,residual=fixture()
    spec=default_hybrid_spec(residual,stream_widths(cfg.model))
    monkeypatch.setattr(ModelLoader,"detect_model_type",staticmethod(lambda _:"iris_3b"))
    request=TrainingRunCreateRequest(training_method="lora",base_model_path="native",
        total_steps=2,dit_rewiring_mode="configure",dit_rewiring_spec=spec,
        train_unet=True,train_text_encoder=False,adapter_algorithm=algorithm,weight_decompose=decompose)
    payload=request.model_dump();payload["_explicit_fields"]=sorted(request.model_fields_set)
    document=TrainingConfigGenerator.generate_lora_config(payload,run_name="probe",
        base_model_path="native",output_dir="probe")
    _,config,network,method=_prepare_training_process_config(yaml.safe_load(document),"native")
    assert method=="lora" and config["dit_rewiring_spec"]==spec
    assert config["dit_rewiring_mode"]=="configure"
    assert network["adapter_algorithm"]==algorithm and network["weight_decompose"]==decompose
    from api.arch_capabilities import adapter_families_payload
    payload=adapter_families_payload()["iris_3b"]
    assert set(payload["supported"])==set(payload["trainable"])=={"lora","loha","lokr","dora","doha","dokr"}

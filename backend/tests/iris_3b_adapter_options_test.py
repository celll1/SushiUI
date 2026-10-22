"""Nondefault fresh LoKr geometry through actual Iris training and loading."""
import json
import pytest
from safetensors import safe_open
from iris_3b_full_trainer_test import cpu_threads


@pytest.mark.parametrize("decompose",[False,True])
@pytest.mark.parametrize("options",[{"factor":1,"decompose_both":False},{"factor":4,"decompose_both":True}])
def test_actual_nondefault_lokr_training_save_resume(tmp_path,monkeypatch,decompose,options):
    import core.training.lora_trainer as module
    from iris_3b_lora_test import test_shared_lora_trainer_dataset_and_checkpoint_resume
    original=module.LoRATrainer
    def configured(*args,**kwargs):
        kwargs["adapter_config"]=dict(options)
        return original(*args,**kwargs)
    monkeypatch.setattr(module,"LoRATrainer",configured)
    test_shared_lora_trainer_dataset_and_checkpoint_resume(tmp_path,monkeypatch,"lokr",decompose)
    paths=list(tmp_path.rglob("lora_run_step_*.safetensors"));assert len(paths)==2
    for path in paths:
        with safe_open(str(path),framework="pt") as reader:
            assert json.loads(reader.metadata()["sushi.adapter.options"])==options
            keys=list(reader.keys())
            if options["decompose_both"]:
                assert any("lokr_w1_a" in key for key in keys)
            else:assert any(key.endswith("lokr_w1") for key in keys)


@pytest.mark.parametrize("algorithm",["lora","loha"])
def test_incompatible_options_refused_before_model_load(algorithm):
    from core.training.train_runner import _assert_adapter_algebra_contract
    with pytest.raises(ValueError,match="adapter_config"):
        _assert_adapter_algebra_contract("lora",dict(adapter_algorithm=algorithm,adapter_config={"factor":4}),
            "missing.safetensors",{})


@pytest.mark.parametrize("decompose",[False,True])
@pytest.mark.parametrize("options",[{"factor":1,"decompose_both":False},{"factor":4,"decompose_both":True}])
def test_nondefault_geometry_generation_roundtrip(tmp_path,monkeypatch,decompose,options):
    import iris_3b_lora_test as module
    original=module.fixture
    def configured():
        trainer,*rest=original()
        trainer.adapter_config=dict(options)
        return (trainer,*rest)
    monkeypatch.setattr(module,"fixture",configured)
    module.test_train_save_generation_stack_and_cleanup(tmp_path,"lokr",decompose)

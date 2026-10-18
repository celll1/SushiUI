"""Physical CPU Inductor with CPU-stored non-reentrant checkpoint inputs."""
import os
import pytest
from moss_image_checkpoint_offload_test import configure,observe

pytestmark=pytest.mark.skipif(os.environ.get('SUSHIUI_MOSS_CPU_INDUCTOR')!='1',reason='requires CPU C++ toolchain; opt in explicitly')


@pytest.mark.parametrize('mode',['cpu','pinned'])
def test_physical_inductor_full_refiner_inputs(monkeypatch,mode):
    import moss_image_local_refiner_grid_test as existing
    from moss_image_compile_refiner_inductor_test import test_actual_cpu_inductor_refiner_gradients
    original=existing.equip;events=observe(monkeypatch)
    def equip(model,*args,**kwargs):
        result=original(model,*args,**kwargs);configure(model,mode);return result
    monkeypatch.setattr(existing,'equip',equip)
    test_actual_cpu_inductor_refiner_gradients(monkeypatch,'joint')
    assert any(kind=='unpack' and size>0 for kind,pinned,size in events)


@pytest.mark.parametrize('mode',['cpu','pinned'])
def test_physical_inductor_lora_inputs(tmp_path,monkeypatch,mode):
    import moss_image_compile_adapters_inductor_test as existing
    original=existing.adapted;events=observe(monkeypatch)
    def adapted(*args,**kwargs):
        value=original(*args,**kwargs);configure(value,mode);return value
    monkeypatch.setattr(existing,'adapted',adapted)
    existing.test_actual_inductor_adapter_gradients(tmp_path,monkeypatch,'lora',False,False)
    assert any(kind=='unpack' and size>0 for kind,pinned,size in events)

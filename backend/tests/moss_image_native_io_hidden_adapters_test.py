"""Converted preserve-N/D artifacts retain adapter/Control continuation ports."""
import pytest
from core.models.moss_image.native_io_conversion import export_checkpoint
from moss_image_native_io_hidden_grid_test import legacy


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
@pytest.mark.parametrize('scale',[2,16])
def test_hidden_grid_converted_inherited_method_full_path(tmp_path,monkeypatch,method,scale):
    import moss_image_native_io_training_test as acceptance
    saved,_=legacy(tmp_path/'legacy',scale,'hybrid')
    artifact,_=export_checkpoint(saved,tmp_path/'converted')
    monkeypatch.setattr(acceptance,'source',lambda *args,**kwargs:artifact)
    acceptance.test_actual_adapter_pending_continuation_and_generation(tmp_path,method,scale,1 if scale==2 else 3,'hybrid')


@pytest.mark.parametrize('scale',[2,16])
@pytest.mark.parametrize('algorithm,dora',[('loha',False),('lokr',False),('lora',True)])
def test_hidden_grid_converted_lycoris_continuation_and_generation(tmp_path,monkeypatch,scale,algorithm,dora):
    import moss_image_native_io_training_test as acceptance
    saved,_=legacy(tmp_path/'legacy',scale,'hybrid')
    artifact,_=export_checkpoint(saved,tmp_path/'converted')
    monkeypatch.setattr(acceptance,'source',lambda *args,**kwargs:artifact)
    acceptance.test_actual_adapter_pending_continuation_and_generation(tmp_path,'lora',scale,1 if scale==2 else 3,'hybrid',algorithm=algorithm,dora=dora)

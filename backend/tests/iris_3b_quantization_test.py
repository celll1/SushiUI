"""Packed Iris artifacts preserve native core aliases and the executed weight basis."""
from copy import deepcopy
import pytest
import torch
from core.models.iris_3b.quantization import convert_model
from core.models.iris_3b.loader import save_model,load_model
from core.models.iris_3b.vendor.models import IrisDiT
from iris_3b_native_test import tiny_config
from iris_3b_full_trainer_test import cpu_threads


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)


def fixture():
    torch.manual_seed(42)
    cfg=tiny_config()
    cfg.model.hidden_size=256;cfg.model.num_heads=8;cfg.model.num_kv_heads=2
    cfg.model.adaln_zero_init=False
    model=IrisDiT(cfg.model).eval().requires_grad_(False)
    torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
    return model,cfg


def assert_aliases(model):
    cores=model.modulation_cores
    assert model.blocks[0].adaln_img.core is cores['adaln_img']
    assert model.blocks[0].adaln_txt.core is cores['adaln_txt']
    assert model.blocks[1].adaln.core is cores['adaln_img']


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
def test_packed_save_reload_output_gradients_and_core_aliases(tmp_path,format):
    model,cfg=fixture();report=convert_model(model,format)
    assert report['converted']>0 and all(row['relative_weight_rms_error']<.08 for row in report['layers'])
    assert_aliases(model)
    path=save_model(model,cfg,tmp_path/'packed.safetensors',max_shard_bytes=1000000)
    loaded,_=load_model(path,dtype=torch.float32)
    loaded.requires_grad_(False).eval();assert_aliases(loaded)
    for key,value in model.state_dict().items():
        assert torch.equal(value.view(torch.uint8),loaded.state_dict()[key].view(torch.uint8)),key
    x=torch.randn(2,3,8,12,requires_grad=True)
    text=torch.randn(2,8,2,32);mask=torch.ones(2,8,dtype=torch.long)
    time=torch.tensor([150.,700.])
    expected=model(x,time,text,y_mask=mask).x
    actual=loaded(x,time,text,y_mask=mask).x
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    with torch.no_grad():
        frozen_original=model(x,time,text,y_mask=mask).x
        frozen_loaded=loaded(x,time,text,y_mask=mask).x
    assert torch.isfinite(frozen_loaded).all()
    torch.testing.assert_close(frozen_loaded,frozen_original,rtol=1e-6,atol=1e-7)
    actual.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    with pytest.raises(ValueError,match='preserve stored dtypes'):
        save_model(model,cfg,tmp_path/'wrong.safetensors',dtype=torch.bfloat16)


@pytest.mark.parametrize('damage',['missing_scale','zero_scale','nonfinite_scale','column_plain_scale',
    'wrong_marker','marker_dtype','unexpected_tensor','wrong_weight_shape','nonfinite_float'])
def test_malformed_packed_contract_refused_before_text_encoder(tmp_path,monkeypatch,damage):
    from safetensors.torch import load_file,save_file
    from core.models.iris_3b.loader import load_components
    from core.models.common.quantized_checkpoint_guard import encode_comfy_quant_marker
    model,cfg=fixture();convert_model(model,'int8_convrot')
    path=save_model(model,cfg,tmp_path/'damaged.safetensors')
    state=load_file(str(path))
    stem='transformer.modulation_cores.adaln_img'
    if damage=='missing_scale':del state[stem+'.weight_scale']
    elif damage=='zero_scale':state[stem+'.weight_scale'].zero_()
    elif damage=='nonfinite_scale':state[stem+'.weight_scale'][0]=float('inf')
    elif damage=='column_plain_scale':
        del state[stem+'.comfy_quant'];state[stem+'.weight_scale']=state[stem+'.weight_scale'].reshape(-1,1)
    elif damage=='wrong_marker':state[stem+'.comfy_quant']=encode_comfy_quant_marker({'format':'unknown'})
    elif damage=='marker_dtype':state[stem+'.comfy_quant']=state[stem+'.comfy_quant'].float()
    elif damage=='unexpected_tensor':state['transformer.foreign']=torch.zeros(1)
    elif damage=='wrong_weight_shape':state[stem+'.weight']=state[stem+'.weight'][:1]
    else:state['transformer.final_layer.linear.bias'][0]=float('nan')
    from core.models.common.single_file_format import read_metadata
    metadata=read_metadata(path);save_file(state,str(path),metadata=metadata)
    def forbidden(*a,**k):raise AssertionError('Malformed packed weights reached text encoder')
    monkeypatch.setattr('core.models.iris_3b.loader.load_text_encoder',forbidden)
    with pytest.raises(ValueError):load_components(path,dtype=torch.float32)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8'])
def test_packed_public_generation_pipeline(tmp_path,format):
    from iris_3b_generation_test import manager,request
    from PIL import Image
    model,cfg=fixture();convert_model(model,format)
    output=save_model(model,cfg,tmp_path/'pipeline.safetensors')
    loaded,loaded_cfg=load_model(output,dtype=torch.float32)
    pipeline=manager()
    pipeline.iris_3b_components.update(transformer=loaded,config=loaded_cfg)
    progress=[]
    image,seed,_=pipeline._generate_txt2img_iris_3b(request(),progress_callback=lambda *args:progress.append(args))
    assert isinstance(image,Image.Image) and image.size==(8,12) and seed==14
    assert len(progress)==3 and all(torch.isfinite(row[2]).all() for row in progress)
    assert next(loaded.parameters()).device.type=='cpu' and not torch.cuda.is_initialized()

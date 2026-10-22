"""Native control plus real Qwen decoder artifacts and continuation."""
from copy import deepcopy
import json
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_control_info_api_test import app,validator
from iris_3b_text_artifacts_test import fixture
from core.models.iris_3b.control_artifacts import save_control,load_control,restore_control,inspect_control
from core.models.iris_3b.control_network import IrisLLLiteControl
from core.models.iris_3b.standard_control import IrisStandardControl
from core.models.iris_3b.text_artifacts import decoder_artifact,restore_component,CONFIG_KEY,PREFIX
from core.models.iris_3b.loader import load_text_encoder
from core.models.iris_3b.vendor.flow.transport import RectifiedFlow
from core.models.iris_3b.runtime import sample


def network(model,kind):
    control=(IrisLLLiteControl(model,input_channels=3,conditioning_channels=5,rank=3) if kind=='lllite'
             else IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True))
    if kind=='standard':control.branch.final_layer.requires_grad_(False)
    return control


def update(model,cfg,encoder,control,optimizer):
    optimizer.zero_grad()
    encoded=encoder.encode_training(['red fox','blue dog'])
    pixels=torch.linspace(-1,1,2*3*8*12).reshape(2,3,8,12)
    condition=(pixels+1)/2
    flow=RectifiedFlow(cfg.flow,tokens=6)
    result=flow.training_loss(model,pixels,encoded.embeddings,timestep_idx=torch.tensor([250,750]),
        noise=torch.ones_like(pixels),model_kwargs={'y_mask':encoded.mask,'control_context':control.context(condition,strength=.7)})
    result.loss.backward()
    for module in (control,encoder.decoder):
        gradients=[p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert any(g.abs().sum()>0 for g in gradients)
    assert all(p.grad is None for p in model.parameters())
    optimizer.step()
    return result.loss.detach()


def parameters(control,encoder):
    return [p for p in control.parameters() if p.requires_grad]+list(encoder.decoder.parameters())


def equal_state(actual,expected):
    assert actual.keys()==expected.keys()
    for key,value in expected.items():torch.testing.assert_close(actual[key],value,rtol=0,atol=0)


@pytest.mark.parametrize('kind',['lllite','standard'])
def test_real_control_decoder_updates_artifact_generation_and_next_step(tmp_path,kind):
    model,cfg,encoder=fixture(tmp_path);model.requires_grad_(False)
    encoder.decoder.requires_grad_(True).train()
    control=network(model,kind)
    optimizer=torch.optim.AdamW(parameters(control,encoder),lr=.001)
    baseline=deepcopy(encoder.decoder.state_dict());base=deepcopy(model.state_dict())
    for _ in range(3):update(model,cfg,encoder,control,optimizer)
    assert any(not torch.equal(value,encoder.decoder.state_dict()[key]) for key,value in baseline.items())
    equal_state(model.state_dict(),base)
    path=tmp_path/'control.safetensors'
    save_control(control,model,path,step=3,epoch=1,text_decoder=decoder_artifact(encoder.decoder))
    assert inspect_control(path)['step']==3
    restored,spec=load_control(path,model,device='cpu',dtype=torch.float32)
    reloaded=load_text_encoder(cfg,tmp_path)
    restore_component(reloaded,restored._iris_text_decoder_artifact)
    reloaded.decoder.requires_grad_(True).train()
    if kind=='standard':restored.branch.final_layer.requires_grad_(False)
    equal_state(restored.state_dict(),control.state_dict())
    equal_state(reloaded.decoder.state_dict(),encoder.decoder.state_dict())
    positive=encoder.encode(['red fox']);negative=encoder.null()
    restored_positive=reloaded.encode(['red fox']);restored_negative=reloaded.null()
    torch.testing.assert_close(restored_positive.embeddings,positive.embeddings,rtol=0,atol=0)
    condition=torch.full((1,3,8,12),.4)
    options=dict(height=8,width=12,steps=2,cfg_scale=3.,seed=19,device='cpu',sampler='euler')
    expected=sample(model,cfg,positive,negative,control_context=control.context(condition,strength=.7),**options)
    actual=sample(model,cfg,restored_positive,restored_negative,control_context=restored.context(condition,strength=.7),**options)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    resumed=torch.optim.AdamW(parameters(restored,reloaded),lr=.001)
    resumed.load_state_dict(deepcopy(optimizer.state_dict()))
    torch.testing.assert_close(update(model,cfg,reloaded,restored,resumed),update(model,cfg,encoder,control,optimizer),rtol=0,atol=0)
    equal_state(restored.state_dict(),control.state_dict())
    equal_state(reloaded.decoder.state_dict(),encoder.decoder.state_dict())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',['lllite','standard'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
def test_decoder_dtype_roundtrip_and_legacy_control_compatibility(tmp_path,kind,dtype):
    model,cfg,encoder=fixture(tmp_path)
    control=network(model,kind)
    state,config=decoder_artifact(encoder.decoder)
    artifact=({key:value.to(dtype) for key,value in state.items()},config)
    path=tmp_path/'combined.safetensors'
    save_control(control,model,path,step=1,epoch=0,text_decoder=artifact)
    loaded,_=load_control(path,model,device='cpu',dtype=torch.float32)
    equal_state(loaded._iris_text_decoder_artifact[0],artifact[0])
    legacy=tmp_path/'legacy.safetensors'
    save_control(control,model,legacy,step=2,epoch=0)
    restore_control(loaded,model,legacy)
    assert not hasattr(loaded,'_iris_text_decoder_artifact')
    assert loaded._iris_text_decoder_config is None
    assert inspect_control(legacy)['step']==2


@pytest.mark.parametrize('fault',['missing_config','undeclared','bad_config','missing_tensor','extra_tensor','shape','dtype','nonfinite'])
def test_invalid_decoder_rejected_before_control_mutation(tmp_path,fault):
    model,cfg,encoder=fixture(tmp_path)
    source=network(model,'lllite');target=network(model,'lllite')
    path=tmp_path/'combined.safetensors'
    save_control(source,model,path,step=1,epoch=0,text_decoder=decoder_artifact(encoder.decoder))
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        metadata=dict(handle.metadata());state={key:handle.get_tensor(key) for key in handle.keys()}
    key=next(key for key in state if key.startswith(PREFIX))
    if fault=='missing_config':metadata.pop(CONFIG_KEY)
    elif fault=='undeclared':metadata['has_text_encoder']='false'
    elif fault=='bad_config':metadata[CONFIG_KEY]=json.dumps({'model_type':'unknown'})
    elif fault=='missing_tensor':state.pop(key)
    elif fault=='extra_tensor':state[PREFIX+'unknown']=torch.ones(1)
    elif fault=='shape':state[key]=state[key].flatten()[:1]
    elif fault=='dtype':state[key]=state[key].to(torch.int32)
    else:state[key].flatten()[0]=float('nan')
    save_file(state,str(path),metadata=metadata)
    before=deepcopy(target.state_dict())
    sentinel=object();target._iris_text_decoder_artifact=sentinel
    with pytest.raises(ValueError):restore_control(target,model,path)
    equal_state(target.state_dict(),before)
    assert target._iris_text_decoder_artifact is sentinel
    if fault!='nonfinite':
        with pytest.raises(ValueError):inspect_control(path)


def test_invalid_export_does_not_replace_existing_control(tmp_path):
    model,cfg,encoder=fixture(tmp_path);control=network(model,'lllite')
    path=tmp_path/'control.safetensors';save_control(control,model,path,step=1,epoch=0)
    before=path.read_bytes();state,config=decoder_artifact(encoder.decoder)
    state={key:value.clone() for key,value in state.items()};next(iter(state.values())).flatten()[0]=float('inf')
    with pytest.raises(ValueError):save_control(control,model,path,step=2,epoch=0,text_decoder=(state,config))
    assert path.read_bytes()==before
    assert not list(tmp_path.glob('.*.tmp'))


@pytest.mark.parametrize('kind',['lllite','standard'])
@pytest.mark.parametrize('failure',[None,'cancel','model_error'])
def test_public_pipeline_applies_decoder_and_restores_after_requests(tmp_path,monkeypatch,kind,failure):
    import numpy as np
    from PIL import Image
    from iris_3b_generation_test import manager,request
    from core.extensions.controlnet_manager import ControlNetManager
    from core.models.iris_3b.runtime import IrisCancelled
    model,cfg,encoder=fixture(tmp_path);model.requires_grad_(False)
    control=network(model,kind);encoder.decoder.requires_grad_(True).train()
    optimizer=torch.optim.AdamW(parameters(control,encoder),lr=.001)
    for _ in range(2):update(model,cfg,encoder,control,optimizer)
    artifact=decoder_artifact(encoder.decoder)
    trained=deepcopy(encoder.decoder.state_dict())
    full=tmp_path/'trained.safetensors';legacy=tmp_path/'plain.safetensors'
    save_control(control,model,full,step=2,epoch=0,text_decoder=artifact)
    save_control(control,model,legacy,step=2,epoch=0)
    encoder=load_text_encoder(cfg,tmp_path)
    before=deepcopy(encoder.decoder.state_dict())
    encoder._iris_decoder_checkpoint_identity='original'
    encoder.decoder._iris_relora_base_sha256='original-base'
    instance=manager();instance.iris_3b_components={'transformer':model,'config':cfg,'text_encoder':encoder}
    cn_manager=ControlNetManager(str(tmp_path))
    monkeypatch.setattr('core.extensions.controlnet_manager.controlnet_manager',cn_manager)
    configs=[dict(model_path=full.name,image=Image.new('RGB',(8,12),(20,110,230)),
                  strength=.7,start_step=0,end_step=1000)]
    opts=request()|dict(steps=2,controlnets=configs)
    observed=[];native_encode=encoder.encode
    def encode(prompts):
        equal_state(encoder.decoder.state_dict(),trained)
        observed.append(prompts)
        return native_encode(prompts)
    monkeypatch.setattr(encoder,'encode',encode)
    def callback(*args):
        if failure=='cancel':instance.cancel_requested=True
        elif failure=='model_error':raise RuntimeError('injected generation failure')
    if failure:
        with pytest.raises(IrisCancelled if failure=='cancel' else RuntimeError):
            instance._generate_txt2img_iris_3b(opts,step_callback=callback)
    else:
        actual,_,_=instance._generate_txt2img_iris_3b(opts)
        reference=manager();learned=load_text_encoder(cfg,tmp_path);restore_component(learned,artifact)
        reference.iris_3b_components={'transformer':deepcopy(model),'config':cfg,'text_encoder':learned}
        expected,_,_=reference._generate_txt2img_iris_3b(opts|dict(controlnets=[configs[0]|dict(model_path=legacy.name)]))
        assert np.array_equal(np.asarray(actual),np.asarray(expected))
    assert observed
    equal_state(encoder.decoder.state_dict(),before)
    assert encoder._iris_decoder_checkpoint_identity=='original'
    assert encoder.decoder._iris_relora_base_sha256=='original-base'
    assert all(not entry['module'].training for entry in cn_manager.loaded_iris_controls.values())
    assert not torch.cuda.is_initialized()


def test_conflicting_control_decoders_refused_without_encoder_mutation(tmp_path):
    from core.models.iris_3b.control_generation import control_decoder
    model,cfg,encoder=fixture(tmp_path)
    first=network(model,'lllite');second=network(model,'lllite')
    state,config=decoder_artifact(encoder.decoder)
    first._iris_text_decoder_artifact=(state,config)
    other={key:value.clone() for key,value in state.items()}
    next(iter(other.values())).add_(.1)
    second._iris_text_decoder_artifact=(other,config)
    before=deepcopy(encoder.decoder.state_dict())
    with pytest.raises(ValueError,match='different trained text decoders'):
        with control_decoder(encoder,[first,second]):raise AssertionError('must refuse before generation')
    equal_state(encoder.decoder.state_dict(),before)
    with pytest.raises(ValueError,match='matching encoder'):
        with control_decoder(None,[first]):raise AssertionError('must not silently ignore decoder')


@pytest.mark.parametrize('kind',['lllite','standard'])
def test_combined_decoder_info_api_matches_openapi(tmp_path,monkeypatch,app,validator,kind):
    from iris_3b_control_info_api_test import get,install
    model,cfg,encoder=fixture(tmp_path);control=network(model,kind)
    install(tmp_path,monkeypatch)
    path=tmp_path/'combined.safetensors'
    save_control(control,model,path,step=1,epoch=0,text_decoder=decoder_artifact(encoder.decoder))
    response=get(app,'/api/v1/controlnets/combined.safetensors/info')
    assert response.status_code==200
    body=response.json();validator.validate(body)
    assert body['exists'] and body['has_text_encoder'] and body['architecture']=='iris_3b'
    assert body['is_lllite']==(kind=='lllite')
    save_control(control,model,path,step=2,epoch=0)
    body=get(app,'/api/v1/controlnets/combined.safetensors/info').json();validator.validate(body)
    assert body['exists'] and not body['has_text_encoder']


@pytest.mark.parametrize('algorithm',['lora','loha'])
@pytest.mark.parametrize('failure',[False,True])
def test_control_decoder_installed_before_text_adapters_and_restored(tmp_path,monkeypatch,algorithm,failure):
    import numpy as np
    from PIL import Image
    from iris_3b_text_adapter_test import trained_adapter
    from iris_3b_generation_test import manager,request
    from core.extensions.controlnet_manager import ControlNetManager
    root=tmp_path/'adapter';root.mkdir()
    _,cfg,_,model,encoder,path,_,_=trained_adapter(root,algorithm)
    model.requires_grad_(False);encoder.decoder.requires_grad_(True).train()
    control=network(model,'lllite')
    optimizer=torch.optim.AdamW(parameters(control,encoder),lr=.001)
    for _ in range(2):update(model,cfg,encoder,control,optimizer)
    artifact=decoder_artifact(encoder.decoder)
    full=tmp_path/'combined.safetensors';legacy=tmp_path/'plain.safetensors'
    save_control(control,model,full,step=2,epoch=0,text_decoder=artifact)
    save_control(control,model,legacy,step=2,epoch=0)
    live=load_text_encoder(cfg,root)
    before=deepcopy(live.decoder.state_dict());modules=dict(live.decoder.named_modules())
    instance=manager();instance.iris_3b_components={'transformer':model,'config':cfg,'text_encoder':live}
    cn_manager=ControlNetManager(str(tmp_path))
    monkeypatch.setattr('core.extensions.controlnet_manager.controlnet_manager',cn_manager)
    configs=[dict(model_path=full.name,image=Image.new('RGB',(8,12),(20,110,230)),strength=.7,start_step=0,end_step=1000)]
    opts=request()|dict(steps=2,controlnets=configs,loras=[dict(path=str(path),strength=.8,apply_to_text_encoder=True)])
    if failure:
        def callback(*args):raise RuntimeError('injected adapter generation failure')
        with pytest.raises(RuntimeError,match='injected'):
            instance._generate_txt2img_iris_3b(opts,step_callback=callback)
    else:
        actual,_,_=instance._generate_txt2img_iris_3b(opts)
        learned=load_text_encoder(cfg,root);restore_component(learned,artifact)
        reference=manager();reference.iris_3b_components={'transformer':deepcopy(model),'config':cfg,'text_encoder':learned}
        expected,_,_=reference._generate_txt2img_iris_3b(opts|dict(controlnets=[configs[0]|dict(model_path=legacy.name)]))
        assert np.array_equal(np.asarray(actual),np.asarray(expected))
    equal_state(live.decoder.state_dict(),before)
    assert all(dict(live.decoder.named_modules())[name] is module for name,module in modules.items())
    assert not torch.cuda.is_initialized()


def test_decoder_header_validation_never_materializes_weights(tmp_path):
    from core.models.iris_3b.text_artifacts import validate_component_headers,decoder_config
    model,cfg,encoder=fixture(tmp_path);control=network(model,'lllite')
    path=tmp_path/'combined.safetensors'
    save_control(control,model,path,step=1,epoch=0,text_decoder=decoder_artifact(encoder.decoder))
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        class HeadersOnly:
            metadata=handle.metadata
            keys=handle.keys
            get_slice=handle.get_slice
            def get_tensor(self,*args):raise AssertionError('header inspection must not read weights')
        assert validate_component_headers(HeadersOnly())==decoder_config(encoder.decoder.config)

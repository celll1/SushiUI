"""Control FP8 source contracts, real continuation and reversible generation."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
import torch
from core.models.moss_image import fp8_base as fp8
from core.models.moss_image import fp8_control
from core.models.moss_image.control import MossImageControl,MossControlStack
from core.models.moss_image.lora import make_session,component
from core.models.moss_image.topology_adapter import load_session
from core.adapters.composite import CompositeAdapterLayer
from moss_image_fp8_base_test import trainer_and_source,fp8_comparisons
from moss_image_native_test import inputs


def control(trainer,path=None):
    module=MossImageControl(trainer.transformer.config,rank=2,conditioning_channels=4)
    module._moss_fp8_record=getattr(trainer,'_moss_fp8_record',None)
    with torch.no_grad():
        for p in module.parameters():p.normal_(std=.02)
    if path is not None:module.save(path)
    return module


def stack(module,*,strength=1.,start=200,end=800):
    return MossControlStack([dict(control=module,strength=strength,start=start,end=end,weights={},global_weight=1.)])


def session_for(model):
    session=make_session(lambda path:path,lambda *args:None)
    files=load_session(session,[],model,component(model))
    return session,files


@pytest.mark.parametrize('kind',fp8.DTYPES)
def test_control_artifact_replays_fp8_only_in_its_active_window_and_restores(tmp_path,kind):
    trainer,model=trainer_and_source(kind);path=tmp_path/'control.safetensors'
    module=control(trainer,path);loaded=MossImageControl.load(path,model.config)
    assert loaded._moss_fp8_record==trainer._moss_fp8_record
    selected=stack(loaded);args=inputs();pixels=torch.rand(1,3,32,48)
    native=model(*args).sample
    selected.set_step(4,10)
    expected=trainer.transformer(*args,control=selected,control_images=[pixels]).sample
    with pytest.raises(ValueError,match='registered'):model(*args,control=selected,control_images=[pixels])
    session,files=session_for(model)
    restore=fp8_control.install_generation(session,files,model,selected,component(model))
    actual=model(*args,control=selected,control_images=[pixels]).sample
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert fp8.describe(model)['adapters'][0]['kind']=='control'
    for index in (0,8,9):
        selected.set_step(index,10)
        torch.testing.assert_close(model(*args,control=selected,control_images=[pixels]).sample,native,rtol=0,atol=0)
    selected.set_step(4,10);selected.entries[0]['strength']=0.
    torch.testing.assert_close(model(*args,control=selected,control_images=[pixels]).sample,native,rtol=0,atol=0)
    restore();session.release()
    assert not any(isinstance(m,CompositeAdapterLayer) for m in model.modules())
    torch.testing.assert_close(model(*args).sample,native,rtol=0,atol=0)


def test_fp8_control_detects_native_adapter_conflict_and_releases_only_its_policies():
    trainer,model=trainer_and_source();selected=stack(control(trainer));selected.set_step(4,10)
    session,files=session_for(model);active=True
    native=SimpleNamespace(metadata={},name='native',branch_name='native',step_range=None)
    session.file_active=lambda file:active
    restore=fp8_control.install_generation(session,[native],model,selected,component(model))
    pixels=torch.rand(1,3,32,48)
    with pytest.raises(ValueError,match='conflicting'):model(*inputs(),control=selected,control_images=[pixels])
    active=False;model(*inputs(),control=selected,control_images=[pixels])
    restore();session.release();assert not any(isinstance(m,CompositeAdapterLayer) for m in model.modules())


def test_native_control_conflicts_with_fp8_lora_and_matching_control_shares_executors():
    trainer,model=trainer_and_source();session,files=session_for(model)
    file=SimpleNamespace(metadata=fp8.metadata(trainer),name='lora',branch_name='lora',step_range=None)
    session.file_active=lambda item:True
    prepared=fp8.prepare_generation([file],model);restore_lora=fp8.install_generation(session,[file],model,prepared)
    selected=stack(control(trainer));selected.set_step(4,10)
    restore_control=fp8_control.install_generation(session,[file],model,selected,component(model))
    assert all(len(model.get_submodule(path)._base_execution_modules)==1 for path in fp8.native_paths(model))
    restore_control()
    ordinary=control(SimpleNamespace(transformer=trainer.transformer));native=stack(ordinary);native.set_step(4,10)
    restore_native=fp8_control.install_generation(session,[file],model,native,component(model))
    with pytest.raises(ValueError,match='conflicting'):model(*inputs(),control=native,control_images=[torch.rand(1,3,32,48)])
    restore_native();restore_lora();session.release()


def test_control_install_failure_rolls_back_base_and_binding(monkeypatch):
    trainer,model=trainer_and_source();selected=stack(control(trainer));session,files=session_for(model)
    baseline=model(*inputs()).sample
    def fail(*args):raise RuntimeError('cleanup registration failed')
    monkeypatch.setattr(session,'own_cleanup',fail)
    with pytest.raises(RuntimeError,match='registration failed'):
        fp8_control.install_generation(session,files,model,selected,component(model))
    assert not hasattr(selected.controls[0],'_moss_fp8_bound')
    assert not any(isinstance(m,CompositeAdapterLayer) for m in model.modules())
    torch.testing.assert_close(model(*inputs()).sample,baseline,rtol=0,atol=0)


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('packed',[False,True])
def test_actual_control_fp8_pending_training_resume_and_artifact_generation(tmp_path,monkeypatch,kind,packed):
    run_actual(tmp_path,monkeypatch,kind,packed,'lora',False)


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_control_fp8_keeps_floating_text_adapter_algorithms(tmp_path,monkeypatch,algorithm,decompose):
    run_actual(tmp_path,monkeypatch,'fp8_e4m3fn',False,algorithm,True,decompose=decompose)


def run_actual(tmp_path,monkeypatch,kind,packed,algorithm,text,*,decompose=False):
    from moss_image_mnt_sampling_test import run_case
    import moss_image_learning_rates_test as helpers
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.control_text import KEY as TEXT
    from core.models.moss_image.text_adapters import component as text_component
    from safetensors import safe_open
    original=helpers.make_owner;owners=[]
    def make(*args,**kwargs):
        kwargs['extra']=dict(kwargs.get('extra') or {},fp8_base_dtype=kind,adapter_algorithm=algorithm,weight_decompose=decompose)
        kwargs['constructor_options']=dict(train_text_encoder=text)
        owner=original(*args,**kwargs);owners.append(owner);return owner
    monkeypatch.setattr(helpers,'make_owner',make);fp8_comparisons(monkeypatch)
    run_case(tmp_path,monkeypatch,'controlnet','independent',True,profile='parent_hybrid' if packed else 'native',packed=packed)
    owner=owners[0];path=next(owner.output_dir.glob('*lllite_step_000016.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as file:
        metadata=file.metadata();assert fp8.read_record(metadata)==owner._moss_fp8_record
        assert (TEXT in metadata)==text
        assert all(file.get_tensor(key).dtype not in fp8.DTYPES.values() for key in file.keys())
    values=load_components(str(tmp_path/'base'),torch_dtype=torch.float32);model=values['transformer']
    from core.models.moss_image.vae_alignment import codec_contract
    loaded=MossImageControl.load(path,model.config,topology=getattr(model,'_residual_unet_spec',None),codec_geometry=codec_contract(model)).eval()
    session=make_session(lambda path:path,lambda *args:None)
    files=load_session(session,[dict(path=str(path),apply_to_unet=False)] if text else [],model,component(model),[text_component(values['text_encoder'])])
    selected=stack(loaded,start=0,end=1000);selected.set_step(4,10)
    fp8_control.install_generation(session,files,model,selected,component(model))
    generator=torch.Generator().manual_seed(99)
    image=torch.randn(1,model.config.latent_channels,8,8,generator=generator);time=torch.tensor([400.]);pixels=torch.rand(1,3,128,128,generator=generator)
    owner.transformer.eval();owner.text_encoder.eval();owner.controlnet.eval()
    with torch.no_grad():
        expected_text,expected_mask=encode_prompts(owner.text_encoder,owner.tokenizer,['a cat'],device='cpu',max_sequence_length=512)
        expected=owner.transformer(image,time,expected_text,expected_mask,control=owner.controlnet,control_images=pixels).sample
        condition,mask=encode_prompts(values['text_encoder'],values['tokenizer'],['a cat'],device='cpu',max_sequence_length=512)
        torch.testing.assert_close(condition,expected_text,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(model(image,time,condition,mask,control=selected,control_images=[pixels]).sample,expected,atol=2e-6,rtol=2e-6)
    session.release()
    assert not any(isinstance(m,CompositeAdapterLayer) for m in model.modules())
    assert not torch.cuda.is_initialized()



def test_shared_control_bindings_revoke_correctly_when_contexts_close_out_of_order():
    trainer,first=trainer_and_source();second=deepcopy(first);selected=stack(control(trainer))
    a,fa=session_for(first);b,fb=session_for(second)
    fp8_control.install_generation(a,fa,first,selected,component(first))
    fp8_control.install_generation(b,fb,second,selected,component(second))
    a.release();b.release()
    assert not hasattr(selected.controls[0],'_moss_fp8_bound')
    with pytest.raises(ValueError,match='registered'):fp8_control.validate_base(first,selected)
    assert not any(isinstance(m,CompositeAdapterLayer) for m in first.modules())
    assert not any(isinstance(m,CompositeAdapterLayer) for m in second.modules())


def test_non_fp8_requests_do_not_inspect_native_linear_geometry(monkeypatch):
    def forbidden(*args):raise AssertionError('No FP8 request inspected geometry')
    monkeypatch.setattr(fp8,'native_paths',forbidden)
    assert fp8.prepare_generation([SimpleNamespace(metadata={})],object())=={}


@pytest.mark.parametrize('kind',fp8.DTYPES)
def test_public_api_yaml_worker_trains_control_fp8(tmp_path,monkeypatch,kind):
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    owners=[];original=fp8.configure_training
    def capture(owner):original(owner);owners.append(owner)
    monkeypatch.setattr(fp8,'configure_training',capture)
    test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,'controlnet',True,'priority',extra_options=dict(fp8_base_dtype=kind))
    assert len(owners)==1 and owners[0].controlnet._moss_fp8_record==owners[0]._moss_fp8_record
    assert not torch.cuda.is_initialized()


def test_public_control_text_dora_quantizes_only_the_dit(tmp_path,monkeypatch):
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    owners=[];original=fp8.configure_training
    def capture(owner):original(owner);owners.append(owner)
    monkeypatch.setattr(fp8,'configure_training',capture)
    test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,'controlnet',True,'priority',
        extra_options=dict(fp8_base_dtype='fp8_e4m3fn',train_text_encoder=True,weight_decompose=True,adapter_algorithm='lora'))
    assert owners[0].controlnet._moss_fp8_record==owners[0]._moss_fp8_record
    assert not any(isinstance(module,fp8.FrozenFP8Linear) for module in owners[0].text_encoder.modules())


def test_invalid_control_fp8_declaration_refuses_before_weight_loading(tmp_path,monkeypatch):
    from safetensors import safe_open
    from safetensors.torch import save_file
    import safetensors.torch
    trainer,model=trainer_and_source();module=control(trainer);path=tmp_path/'broken.safetensors'
    module.save(path)
    with safe_open(str(path),framework='pt',device='cpu') as file:metadata=file.metadata()
    record=json.loads(metadata[fp8.KEY]);record['function_sha256']='0'*64;metadata[fp8.KEY]=json.dumps(record)
    save_file(module.state_dict(),str(path),metadata=metadata)
    def forbidden(*args,**kwargs):raise AssertionError('Bad declaration loaded weights')
    monkeypatch.setattr(safetensors.torch,'load_file',forbidden)
    with pytest.raises(ValueError,match='Invalid MOSS FP8'):MossImageControl.load(path,model.config)


def test_corrupt_module_fp8_record_cannot_replace_a_valid_control_artifact(tmp_path):
    from hashlib import sha256
    trainer,_=trainer_and_source();module=control(trainer);path=tmp_path/'valid.safetensors';module.save(path)
    before=sha256(path.read_bytes()).hexdigest()
    module._moss_fp8_record=dict(module._moss_fp8_record,function_sha256='0'*64)
    with pytest.raises(ValueError,match='Invalid MOSS FP8'):module.save(path)
    assert sha256(path.read_bytes()).hexdigest()==before


@pytest.mark.parametrize('kind',fp8.DTYPES)
def test_production_pipeline_fp8_control_png_cancel_and_full_restore(tmp_path,monkeypatch,kind):
    import numpy as np
    from PIL import Image
    from moss_image_generation_backend_test import manager as manager_fixture,params
    from utils import image_utils
    owner=manager_fixture.__wrapped__(tmp_path)
    model=owner.moss_image_components['transformer']
    source={key:value.clone() for key,value in model.state_dict().items()}
    trained=SimpleNamespace(transformer=deepcopy(model),weight_dtype=torch.float32,
        config=dict(fp8_base_dtype=kind,training_method='controlnet'))
    fp8.configure_training(trained)
    path=tmp_path/'fp8-control.safetensors';control(trained,path)
    image=Image.new('RGB',(48,32),(40,180,90))
    def values(**changes):
        row=dict(model_path=str(path),strength=.7,start_step=250,end_step=1000)
        row.update(changes)
        return params(steps=4,cfg_scale=1.,controlnets=[{}],controlnet_images=[dict(row,image=image)])
    baseline,_,_=owner.generate_txt2img(params(steps=4,cfg_scale=1.))
    off,_,_=owner.generate_txt2img(values(strength=0.))
    assert np.array_equal(np.asarray(off[0]),np.asarray(baseline[0]))
    request=values();images,_,_=owner.generate_txt2img(request)
    actual=request['moss_image_actual']
    assert actual['controls'][0]['fp8_base']['dtype']==kind
    assert actual['sampling']['fp8_base']['adapters'][0]['kind']=='control'
    assert actual['sampling']['fp8_base']['adapters'][0]['step_range']==(250,1000)
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    name=image_utils.save_image_with_metadata(images[0],request,model_info=owner.current_model_info,output_filename='fp8.png')
    with Image.open(tmp_path/name) as saved:
        assert json.loads(saved.info['moss_image_actual'])['controls'][0]['fp8_base']==actual['controls'][0]['fp8_base']
    def progress(*args):owner.cancel_requested=True
    with pytest.raises(RuntimeError,match='cancelled'):owner.generate_txt2img(values(),progress_callback=progress)
    assert not any(isinstance(module,CompositeAdapterLayer) for module in model.modules())
    assert not getattr(model,'_moss_fp8_generation',[])
    for key,value in model.state_dict().items():torch.testing.assert_close(value,source[key],rtol=0,atol=0)
    assert not torch.cuda.is_initialized()


def test_multiple_control_fp8_policies_follow_windows_and_reject_overlap():
    first,model=trainer_and_source('fp8_e4m3fn')
    second,_=trainer_and_source('fp8_e5m2')
    a=control(first);b=control(second)
    selected=MossControlStack([dict(control=a,strength=1.,start=0,end=500,weights={},global_weight=1.),
        dict(control=b,strength=1.,start=500,end=1000,weights={},global_weight=1.)])
    session,files=session_for(model)
    fp8_control.install_generation(session,files,model,selected,component(model))
    pixels=[torch.rand(1,3,32,48),torch.rand(1,3,32,48)]
    for step,trainer,module,pixel in ((0,first,a,pixels[0]),(5,second,b,pixels[1])):
        selected.set_step(step,10)
        expected=trainer.transformer(*inputs(),control=module,control_images=pixel).sample
        actual=model(*inputs(),control=selected,control_images=pixels).sample
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    selected.entries[1]['start']=0;selected.set_step(0,10)
    with pytest.raises(ValueError,match='conflicting'):model(*inputs(),control=selected,control_images=pixels)
    session.release()
    assert not any(isinstance(module,CompositeAdapterLayer) for module in model.modules())

@pytest.mark.parametrize('packed',[False,True])
def test_swapped_codec_global_summary_control_fp8_continuation(tmp_path,monkeypatch,packed):
    import moss_image_codec_partition_test as helpers
    original=helpers.training_owner
    def make(*args,**kwargs):
        kwargs['extra']=dict(kwargs.get('extra') or {},fp8_base_dtype='fp8_e4m3fn')
        return original(*args,**kwargs)
    monkeypatch.setattr(helpers,'training_owner',make);fp8_comparisons(monkeypatch)
    helpers.test_actual_codec_summary_continuation_and_generation(tmp_path,'controlnet',True,packed,layout='hybrid')
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('change',['disabled','dtype','source','missing'])
def test_control_resume_rejects_changed_fp8_before_tensor_loading(tmp_path,monkeypatch,change):
    from core.training.adapters.moss_image_control_adapter import MossImageControlAdapter
    from safetensors.torch import save_file
    import safetensors.torch
    trained,model=trainer_and_source();path=tmp_path/'control_step_000002.safetensors'
    selected=control(trained);selected.save(path)
    owner=SimpleNamespace(transformer=trained.transformer,config={},_moss_fp8_record=deepcopy(trained._moss_fp8_record))
    if change=='disabled':owner._moss_fp8_record=None
    elif change=='dtype':owner=trainer_and_source('fp8_e5m2')[0]
    elif change=='source':
        with torch.no_grad():model.layers[0].proj['q'].weight.add_(.01)
        owner=SimpleNamespace(transformer=model,weight_dtype=torch.float32,config=dict(training_method='controlnet',fp8_base_dtype='fp8_e4m3fn'))
        fp8.configure_training(owner)
    else:save_file(selected.state_dict(),str(path),metadata={'step':'2'})
    adapter=object.__new__(MossImageControlAdapter);adapter.trainer=owner
    before={key:value.clone() for key,value in selected.state_dict().items()}
    def forbidden(*args,**kwargs):raise AssertionError('Mismatching FP8 resume loaded tensors')
    monkeypatch.setattr(safetensors.torch,'load_file',forbidden)
    with pytest.raises(ValueError,match='FP8 base contract'):adapter._load(selected,path,resuming=True)
    for key,value in selected.state_dict().items():torch.testing.assert_close(value,before[key],rtol=0,atol=0)
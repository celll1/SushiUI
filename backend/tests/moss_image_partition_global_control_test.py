"""Native Control global summaries share training ownership and portable artifacts."""
from copy import deepcopy
import json
import shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.models.moss_image.partition_global import NAME,KEY,residual,identity
from core.models.moss_image.control_global import KEY as CONTROL_KEY
from core.models.moss_image.control import MossImageControl
from moss_image_partition_global_test import OPTIONS
from moss_image_partition_global_relora_test import source
from moss_image_control_training_test import owner as control_owner,dataset,train


def owner(root,folder,resume=None,*,text=False,**changes):
    config=dict(OPTIONS,train_text_encoder=text,lora_rank=2,lora_alpha=2,lora_dtype='fp32',text_encoding_mode='onthefly_gpu' if text else 'swap_onthefly')
    config.update(changes)
    return control_owner(root,folder,resume,train_config=config)


def saved(tmp_path,*,packed=False,existing=False,text=False,algorithm="lora",decompose=False):
    source(tmp_path,packed=packed,existing=existing)
    trainer=owner(tmp_path,tmp_path/'run',text=text,adapter_algorithm=algorithm,weight_decompose=decompose)
    train(trainer,dataset(tmp_path),total_steps=3,text_encoding_mode=trainer.config['text_encoding_mode'])
    path=next(trainer.output_dir.glob('*lllite_step_000003.safetensors'))
    return trainer,path


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('existing',[False,True])
@pytest.mark.parametrize('text',[False,True])
def test_control_summary_train_reload_and_generation_matches(tmp_path,packed,existing,text,*,algorithm="lora",decompose=False):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    trainer,path=saved(tmp_path,packed=packed,existing=existing,text=text,algorithm=algorithm,decompose=decompose)
    module=getattr(trainer.transformer,NAME)
    assert module is getattr(trainer.controlnet,NAME) and module.out.weight.count_nonzero()>0
    assert all(p.requires_grad and p.dtype==torch.float32 for p in module.parameters())
    owned={id(p) for group in trainer.setup_trainable_parameters() for p in group['params']}
    assert all(id(p) in owned for p in module.parameters())
    assert not any(p.requires_grad for name,p in trainer.transformer.named_parameters() if not name.startswith(NAME+'.'))
    restored=MossImageControl.load(path,trainer.transformer.config)
    for key,value in trainer.controlnet.state_dict().items():assert torch.equal(value,restored.state_dict()[key])
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    model=parts['transformer'].eval();trainer.transformer.eval();trainer.text_encoder.eval();restored.eval()
    before=deepcopy(model.state_dict());image=torch.randn(1,8,2,3);time=torch.tensor([400.]);pixels=torch.rand(1,3,32,48)
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    session=make_session(lambda value:value,lambda *args:None)
    components=[component(model),text_component(parts['text_encoder'])]
    if text:load_session(session,[dict(path=str(path),apply_to_unet=False)],model,components[0],[components[1]])
    with torch.no_grad():
        wanted,mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
        actual,actual_mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
        torch.testing.assert_close(actual,wanted,atol=1e-6,rtol=1e-6)
        expected=trainer.transformer(image,time,wanted,mask,control=trainer.controlnet,control_images=pixels).sample
        result=model(image,time,actual,actual_mask,control=restored,control_images=pixels).sample
        torch.testing.assert_close(result,expected,atol=3e-4 if packed else 1e-5,rtol=1e-3 if packed else 1e-5)
        if packed:
            from core.models.common.convrot_int8_linear import ConvRotInt8Linear
            layers=[layer for root in (model,trainer.transformer) for layer in root.modules() if isinstance(layer,ConvRotInt8Linear)]
            flags=[(layer,'_force_dequant' in layer.__dict__,layer._force_dequant) for layer in layers]
            try:
                for layer in layers:layer._force_dequant=True
                reference=trainer.transformer(image,time,wanted,mask,control=trainer.controlnet,control_images=pixels).sample
                actual_reference=model(image,time,actual,actual_mask,control=restored,control_images=pixels).sample
                torch.testing.assert_close(actual_reference,reference,atol=1e-5,rtol=1e-5)
            finally:
                for layer,present,flag in flags:
                    if present:layer._force_dequant=flag
                    else:del layer._force_dequant
    session.unload(components)
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])
    assert not hasattr(model,'_moss_global_generation')


@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,4,1),(2,3,9,4)])
@pytest.mark.parametrize('text',[False,True])
def test_control_summary_and_optimizer_continue(tmp_path,mnt,gas,total,step,text):
    source(tmp_path,packed=True,existing=True);data=dataset(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',text=text)
    options=dict(total_steps=total,num_epochs=6,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,save_every_n_steps=step,text_encoding_mode=baseline.config['text_encoding_mode'])
    train(baseline,data,**options)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'*step_{step:06d}*'):shutil.copy2(file,folder/file.name)
    restored=owner(tmp_path,folder,'latest',text=text);train(restored,data,'latest',**options)
    for name in ('transformer','controlnet','text_encoder'):
        for key,value in getattr(baseline,name).state_dict().items():torch.testing.assert_close(value,getattr(restored,name).state_dict()[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=restored.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for slot,state in expected.items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,actual[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[slot][key]


def test_public_control_summary_create_edit_yaml(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'controlnet',extra_training_options=OPTIONS)


@pytest.mark.parametrize('existing',[False,True])
def test_multiple_control_summary_strength_windows_gates_and_input_gradient(tmp_path,existing):
    from PIL import Image
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.control_generation import prepare
    trainer,path=saved(tmp_path,existing=existing)
    second=path.with_name('second.safetensors');control=MossImageControl.load(path,trainer.transformer.config)
    with torch.no_grad():getattr(control,NAME).out.weight.add_(.01)
    control.save(second)
    model=load_transformer(tmp_path/'base',dtype=torch.float32).eval();before=deepcopy(model.state_dict())
    gate=torch.zeros(64,96);gate[:32,:48]=1
    records=[dict(model_path=str(path),image=Image.new('RGB',(96,64)),strength=.4,start_step=300,end_step=600,layer_weights={'GLOBAL':.5},spatial_gate=gate),
        dict(model_path=str(second),image=Image.new('RGB',(96,64)),strength=.7,start_step=500,end_step=1000)]
    stack,_,_=prepare(model,records,[{},{}],height=64,width=96,batch=1)
    for index in range(5):
        stack.set_step(index,4);image=torch.randn(1,8,4,6,requires_grad=True)
        result=residual(model,image,control=stack)
        base=None if not existing else getattr(model,NAME)(image)
        expected=base
        for row,scale in zip(stack.entries,[.2,.7]):
            if not row['start']<=stack.position<row['end']:continue
            current=getattr(row['control'],NAME)(image)
            value=(current if base is None else current-base)*scale
            if row is stack.entries[0]:value=value*torch.nn.functional.interpolate(gate[None,None],size=(4,6),mode='area').flatten(2).transpose(1,2)
            expected=value if expected is None else expected+value
        if expected is None:assert result is None
        else:
            torch.testing.assert_close(result,expected,atol=2e-6,rtol=1e-5)
            actual_grad=torch.autograd.grad(result.square().mean(),image,retain_graph=True)[0]
            wanted_grad=torch.autograd.grad(expected.square().mean(),image)[0]
            torch.testing.assert_close(actual_grad,wanted_grad,atol=2e-6,rtol=1e-5)
    from core.models.moss_image.partition import Coordinates
    from core.training.partition import PartitionBox
    stack.set_step(2,4);canvas=torch.randn(1,8,4,6);box=PartitionBox(1,1,4,5)
    whole=residual(model,canvas,control=stack).reshape(1,4,6,-1)
    tiled=residual(model,canvas[...,1:4,1:5],Coordinates(4,6,box),canvas,control=stack)
    torch.testing.assert_close(tiled,whole[:,1:4,1:5].flatten(1,2),atol=2e-6,rtol=1e-5)
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])


@pytest.mark.parametrize('damage',['declaration','source','missing','extra','dtype','nan'])
def test_bad_control_summary_load_and_resume_are_nonmutating(tmp_path,damage):
    from core.models.moss_image.control_generation import prepare
    from core.models.moss_image.model import load_transformer
    from PIL import Image
    trainer,path=saved(tmp_path,existing=True,text=True)
    values=load_file(str(path))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=dict(handle.metadata())
    if damage=='declaration':metadata.pop(CONTROL_KEY)
    elif damage=='source':metadata[CONTROL_KEY]=json.dumps(dict(format='moss-global-payload-v1',source='0'*64))
    elif damage=='missing':values.pop(NAME+'.out.weight')
    elif damage=='extra':values[NAME+'.extra']=torch.ones(1)
    elif damage=='dtype':values[NAME+'.out.weight']=values[NAME+'.out.weight'].bfloat16()
    else:values[NAME+'.out.weight'][0,0]=float('nan')
    save_file(values,str(path),metadata=metadata)
    before={name:deepcopy(getattr(trainer,name).state_dict()) for name in ('controlnet','transformer','text_encoder')}
    with pytest.raises(ValueError):trainer.adapter.load_checkpoint(trainer.controlnet,path)
    for name,state in before.items():
        for key,value in state.items():assert torch.equal(value,getattr(trainer,name).state_dict()[key])
    model=load_transformer(tmp_path/'base',dtype=torch.float32)
    with pytest.raises(ValueError):prepare(model,[dict(model_path=str(path),image=Image.new('RGB',(48,32)))],[{}],height=32,width=48,batch=1)
    assert not hasattr(model,'_moss_global_generation')
    from core.pipeline import DiffusionPipelineManager
    from core.models.moss_image.loader import load_components
    from moss_image_generation_backend_test import params
    from api.error_handlers import ValidationError
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    original={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    with pytest.raises(ValidationError):manager.generate_txt2img(params(controlnet_images=[dict(model_path=str(path),image=Image.new('RGB',(48,32)))],controlnets=[{}]))
    for name,state in original.items():
        for key,value in state.items():assert torch.equal(value,parts[name].state_dict()[key])


@pytest.mark.parametrize('nag',[False,True])
def test_manager_control_summary_receipts_cancel_and_layer_discovery(tmp_path,nag):
    from PIL import Image
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from core.extensions.controlnet_manager import controlnet_manager
    trainer,path=saved(tmp_path,text=True)
    assert controlnet_manager.get_controlnet_layers(str(path))[-1]=='GLOBAL'
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    before={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    def values():return params(steps=4,cfg_scale=1.,nag_enable=nag,nag_scale=5.,nag_tau=3.5,nag_alpha=.25,
        controlnet_images=[dict(model_path=str(path),image=Image.new('RGB',(48,32)),strength=.7,start_step=500,end_step=1000,layer_weights={'GLOBAL':.4})],controlnets=[{}])
    request=values();manager.generate_txt2img(request)
    record=request['moss_image_actual']['sampling']['global_summary']['adapters'][0]
    assert record['applied'] and record['step_range']==(500,1000) and abs(record['strength']-.28)<1e-6
    def cancel(*args):raise RuntimeError('summary cancel')
    with pytest.raises(RuntimeError,match='summary cancel'):manager.generate_txt2img(values(),progress_callback=cancel)
    assert not hasattr(parts['transformer'],'_moss_global_generation')
    for name,state in before.items():
        for key,value in state.items():assert torch.equal(value,parts[name].state_dict()[key])


@pytest.mark.parametrize('mixed',[False,True])
def test_bf16_packed_control_keeps_fp32_summary_masters(tmp_path,mixed):
    from core.training.controlnet_trainer import ControlNetTrainer
    source(tmp_path,packed=True)
    config=dict(OPTIONS,seed=17,controlnet_type='lllite',bucket_strategy='resize',gradient_checkpointing=True)
    trainer=ControlNetTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,weight_dtype='bf16',training_dtype='bf16',vae_dtype='fp32',mixed_precision=mixed,train_config=config)
    train(trainer,dataset(tmp_path),total_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=2)
    module=getattr(trainer.controlnet,NAME)
    assert all(p.dtype==torch.float32 for p in module.parameters()) and module.out.weight.count_nonzero()>0


@pytest.mark.parametrize('mask',[False,True])
def test_outpaint_control_summary_training_preview_and_reload(tmp_path,mask):
    source(tmp_path)
    trainer=control_owner(tmp_path,tmp_path/'run',train_config=dict(OPTIONS,gradient_checkpointing=True),conditioning_mode='outpaint',outpaint_mask_channel=mask)
    train(trainer,dataset(tmp_path),total_steps=2,multi_noise_timesteps=2)
    path=next(trainer.output_dir.glob('*lllite_step_000002.safetensors'))
    restored=MossImageControl.load(path,trainer.transformer.config)
    assert restored.conditioning_mode=='outpaint' and hasattr(restored,NAME)
    modes=[(module,module.training) for module in trainer.transformer.modules()]
    image=trainer.generate_sample(prompt='a cat',width=48,height=32,num_inference_steps=2,guidance_scale=1,seed=17)
    assert image.size==(48,32) and all(module.training==mode for module,mode in modes)


@pytest.mark.parametrize('text_trainable',[False,True])
def test_summary_warmstart_retains_embedded_qwen_and_resumes_without_original(tmp_path,text_trainable):
    trainer,path=saved(tmp_path,text=True)
    config=dict(OPTIONS,train_text_encoder=text_trainable,lora_rank=2,lora_alpha=2,lora_dtype='fp32',text_encoding_mode='onthefly_gpu' if text_trainable else 'swap_onthefly')
    warm=control_owner(tmp_path,tmp_path/'warm',train_config=config,controlnet_pretrained_path=str(path))
    for key,value in trainer.controlnet.state_dict().items():assert torch.equal(value,warm.controlnet.state_dict()[key])
    train(warm,dataset(tmp_path),total_steps=2,text_encoding_mode=config['text_encoding_mode'])
    path.rename(path.with_suffix('.original'))
    restored=control_owner(tmp_path,tmp_path/'warm','latest',train_config=config)
    for name in ('controlnet','text_encoder'):
        for key,value in getattr(warm,name).state_dict().items():assert torch.equal(value,getattr(restored,name).state_dict()[key])
    assert all(p.requires_grad for p in getattr(restored.controlnet,NAME).parameters())
    if not text_trainable:assert not any(p.requires_grad for p in restored.text_encoder.parameters())


def test_legacy_control_warmstart_can_add_new_zero_summary(tmp_path):
    parts=source(tmp_path)
    from core.models.moss_image.model import load_transformer
    model=load_transformer(tmp_path/'base',dtype=torch.float32)
    control=MossImageControl(model.config,rank=2,conditioning_channels=4)
    path=tmp_path/'legacy.safetensors';control.save(path)
    trainer=control_owner(tmp_path,tmp_path/'run',train_config=OPTIONS,controlnet_pretrained_path=str(path))
    for key,value in control.state_dict().items():assert torch.equal(value,trainer.controlnet.state_dict()[key])
    assert getattr(trainer.controlnet,NAME).out.weight.count_nonzero()==0
    train(trainer,dataset(tmp_path),total_steps=1)
    assert getattr(trainer.controlnet,NAME).out.weight.count_nonzero()>0


@pytest.mark.parametrize('algorithm,decompose',[('loha',False),('lokr',False),('lora',True)])
def test_control_summary_with_other_text_adapter_algorithms(tmp_path,algorithm,decompose):
    test_control_summary_train_reload_and_generation_matches(tmp_path,False,True,True,algorithm=algorithm,decompose=decompose)


@pytest.mark.parametrize('existing',[False,True])
def test_control_and_lora_summary_owners_compose_independently(tmp_path,existing):
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    from moss_image_partition_global_lora_test import owner as lora_owner
    control_trainer,control_path=saved(tmp_path,existing=existing)
    lora=lora_owner(tmp_path,tmp_path/'lora')
    train(lora,dataset(tmp_path),total_steps=2)
    lora_path=next(lora.output_dir.glob('*step_000002.safetensors'))
    model=load_transformer(tmp_path/'base',dtype=torch.float32).eval()
    before=deepcopy(model.state_dict());control=MossImageControl.load(control_path,model.config).eval()
    session=make_session(lambda value:value,lambda *args:None)
    session_component=component(model)
    load_session(session,[dict(path=str(lora_path),strength=1.)],model,session_component)
    image=torch.randn(1,8,2,3)
    with torch.no_grad():
        original=None if not existing else getattr(model,NAME)(image)
        first=getattr(control,NAME)(image);second=getattr(lora.transformer,NAME)(image)
        expected=first+second if original is None else original+(first-original)+(second-original)
        torch.testing.assert_close(residual(model,image,control=control),expected,atol=2e-6,rtol=1e-5)
        session.unload([session_component])
        torch.testing.assert_close(residual(model,image,control=control),first,atol=2e-6,rtol=1e-5)
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])

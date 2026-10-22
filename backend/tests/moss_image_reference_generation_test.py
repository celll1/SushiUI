"""Local processor installation and native MOSS reference generation."""
import json
from copy import deepcopy
import pytest
import torch
from PIL import Image
from core.models.moss_image.reference_processor import install,load,bundle_path,RECORD
from moss_image_vision_conditioning_test import setup,images
from moss_image_generation_backend_test import params


def equipped(root):
    parts,processor=setup(root)
    parts['tokenizer'].save_pretrained(parts['component_paths']['tokenizer'])
    source=root/'processor-source';source.mkdir()
    processor.image_processor.save_pretrained(source)
    parts['text_encoder'].config.to_json_file(source/'config.json')
    folder,record=install(root/'base',source,source_info=dict(repo='test',revision='0'*40))
    return parts,source,folder,record


def manager_for(parts,root):
    from core.pipeline import DiffusionPipelineManager
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(root/'base'))
    return manager


def test_local_processor_install_is_idempotent_and_hash_bound(tmp_path):
    parts,source,folder,record=equipped(tmp_path)
    again,receipt=install(tmp_path/'base',source,source_info=dict(repo='test',revision='0'*40))
    assert again==folder and receipt==record
    processor,receipt=load(parts)
    assert processor.tokenizer is parts['tokenizer'] and len(receipt['effective_sha256'])==64
    assert set(path.name for path in folder.iterdir())=={'preprocessor_config.json',RECORD}
    assert not list(folder.parent.glob('.moss-reference-*'))
    data=json.loads((folder/'preprocessor_config.json').read_text());data['patch_size']=4
    (folder/'preprocessor_config.json').write_text(json.dumps(data))
    with pytest.raises(ValueError,match='identity'):load(parts)


@pytest.mark.parametrize('damage',['source','geometry','tokenizer','existing'])
def test_incompatible_processor_refuses_without_publication(tmp_path,damage):
    parts,processor=setup(tmp_path);parts['tokenizer'].save_pretrained(parts['component_paths']['tokenizer'])
    source=tmp_path/'source';source.mkdir();processor.image_processor.save_pretrained(source)
    config=parts['text_encoder'].config.to_dict()
    if damage=='source':config['vision_config']['out_hidden_size']=128
    if damage=='geometry':processor.image_processor.patch_size=4;processor.image_processor.save_pretrained(source)
    if damage=='tokenizer':
        target=tmp_path/'shared'/'text_encoder'/'config.json'
        changed=json.loads(target.read_text());changed['image_token_id']=57
        target.write_text(json.dumps(changed))
    (source/'config.json').write_text(json.dumps(config))
    if damage=='existing':
        install(tmp_path/'base',source,source_info=dict(repo='first'))
    with pytest.raises(ValueError):install(tmp_path/'base',source,source_info=dict(repo='second'))
    folder=bundle_path(parts['component_paths'])
    if damage!='existing':assert not folder.exists()
    assert not list(folder.parent.glob('.moss-reference-*'))


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('cfg,nag',[(1.,False),(3.,False),(3.,True)])
def test_native_reference_generation_branches_metadata_and_cleanup(tmp_path,monkeypatch,operation,cfg,nag):
    parts,_,_,record=equipped(tmp_path);manager=manager_for(parts,tmp_path)
    from api.param_defaults import IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
    from core.models.moss_image.conditioning import encode_prompts
    import core.models.moss_image.conditioning_timeline as module
    original=module.encode_prompts;calls=[]
    def observe(*args,**kwargs):
        result=original(*args,**kwargs);calls.append((bool(kwargs.get('reference_images')),result[0].detach().clone(),result[1].clone()));return result
    monkeypatch.setattr(module,'encode_prompts',observe)
    before={key:deepcopy(parts[key].state_dict()) for key in ('transformer','text_encoder','vae')}
    ref=images();values=params(ref_images=ref,cfg_scale=cfg,nag_enable=nag,nag_scale=2.,nag_alpha=.2,batch_size=2,
        moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=64))
    image=Image.new('RGB',(48,32),(50,80,100))
    if operation=='txt2img':result=manager.generate_txt2img(values)
    elif operation=='img2img':values={**IMG2IMG_DEFAULTS,**values,'denoising_strength':.6};result=manager.generate_img2img(values,image)
    elif operation=='inpaint':values={**INPAINT_DEFAULTS,**values,'denoising_strength':.6};result=manager.generate_inpaint(values,image,Image.new('L',image.size,255))
    else:values={**OUTPAINT_DEFAULTS,**values,'expand_left':16};result=manager.generate_outpaint(values,image)
    assert result[0] and all(isinstance(value,Image.Image) for value in result[0])
    assert calls[0][0] and all(not reference for reference,*_ in calls[1:])
    processor,_=load(parts)
    expected,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],[values['prompt']]*2,
        device='cpu',max_sequence_length=64,reference_images=[ref,ref],processor=processor)
    torch.testing.assert_close(calls[0][1],expected,atol=0,rtol=0);assert torch.equal(calls[0][2],mask)
    receipt=values['moss_image_actual']['native_references']
    assert receipt['branches']==['positive'] and len(receipt['images'])==2
    assert receipt['processor']['processor_sha256']==record['processor_sha256']
    assert values['moss_image_actual']['text_conditioning']['reference_images']=={'positive':[2,2]}
    assert parts['text_encoder'].rope_deltas is None
    for key,state in before.items():
        assert all(torch.equal(value,parts[key].state_dict()[name]) for name,value in state.items())
        assert all(p.device.type=='cpu' for p in parts[key].parameters())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('failure',['missing','budget','cancel'])
def test_reference_failure_cleanup_and_text_only_recovery(tmp_path,failure):
    parts,_,folder,_=equipped(tmp_path);manager=manager_for(parts,tmp_path)
    baseline=manager.generate_txt2img(params())[0][0].tobytes()
    if failure=='missing':(folder/RECORD).unlink()
    values=params(ref_images=images(),moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=3 if failure=='budget' else 64))
    if failure=='cancel':
        def cancel(*args):manager.cancel_requested=True
        with pytest.raises(RuntimeError,match='cancel'):manager.generate_txt2img(values,progress_callback=cancel)
        manager.cancel_requested=False
    else:
        with pytest.raises(Exception):manager.generate_txt2img(values)
    assert parts['text_encoder'].rope_deltas is None
    assert all(p.device.type=='cpu' for key in ('text_encoder','transformer','vae') for p in parts[key].parameters())
    assert manager.generate_txt2img(params())[0][0].tobytes()==baseline

@pytest.mark.parametrize('packed',[False,True])
def test_reference_timeline_reencodes_actual_qwen_adapter_windows(tmp_path,packed):
    from moss_image_text_training_test import owner,pack_text
    from moss_image_control_training_test import dataset,train
    from core.models.moss_image.loader import load_components
    parts,_,_,_=equipped(tmp_path)
    if packed:pack_text(tmp_path)
    trainer=owner(tmp_path,tmp_path/'adapter')
    train(trainer,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    path=next(trainer.output_dir.glob('*step_000001.safetensors'))
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    manager=manager_for(parts,tmp_path);seen=[]
    hook=parts['transformer'].register_forward_pre_hook(lambda module,args:seen.append(args[2].detach().clone()))
    values=params(steps=4,cfg_scale=1.,ref_images=images(),loras=[dict(path=str(path),step_range=[500,1000])],
        moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=64))
    try:manager.generate_txt2img(values)
    finally:hook.remove()
    assert len(seen)==4 and not torch.equal(seen[0],seen[-1])
    assert values['moss_image_actual']['text_conditioning']['profiles']==2
    assert parts['text_encoder'].rope_deltas is None


def test_reference_generation_composes_with_native_control(tmp_path):
    from core.models.moss_image.control import MossImageControl
    parts,_,_,_=equipped(tmp_path);manager=manager_for(parts,tmp_path)
    control=MossImageControl(parts['transformer'].config,rank=2,conditioning_channels=4)
    for block in control.blocks:torch.nn.init.normal_(block.up.weight,std=.2)
    path=tmp_path/'control.safetensors';control.save(path)
    config=dict(model_path=str(path),strength=1.,start_step=0,end_step=1000,is_lllite=True)
    values=params(ref_images=images(),controlnets=[config],
        controlnet_images=[dict(config,image=Image.new('RGB',(48,32),(80,100,120)))],
        moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=64))
    result=manager.generate_txt2img(values)
    assert result[0] and values['moss_image_actual']['controls'] and values['moss_image_actual']['native_references']


def test_config_installer_does_not_import_pipeline_or_initialize_cuda(tmp_path):
    import os,subprocess,sys
    from pathlib import Path
    parts,processor=setup(tmp_path);parts['tokenizer'].save_pretrained(parts['component_paths']['tokenizer'])
    source=tmp_path/'source';source.mkdir();processor.image_processor.save_pretrained(source)
    parts['text_encoder'].config.to_json_file(source/'config.json')
    repo=Path(__file__).resolve().parents[2]
    python=Path(sys.prefix)/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    assert python.is_file() and sys.prefix!=sys.base_prefix
    script="""import runpy,sys,torch

def forbidden(*a,**k):raise AssertionError('config installer must not touch CUDA')
torch.cuda.get_device_capability=forbidden
torch.cuda._lazy_init=forbidden
torch._C._cuda_init=forbidden
torch.cuda.is_available=lambda:False
sys.argv=['tools/install_moss_reference_processor.py','--model',sys.argv[1],'--source',sys.argv[2]]
runpy.run_path(sys.argv[0],run_name='__main__')
assert 'core.models.moss_image.loader' not in sys.modules
assert 'core.models.moss_image.model' not in sys.modules
assert not torch.cuda.is_initialized()
"""
    result=subprocess.run([str(python),'-c',script,str(tmp_path/'base'),str(source)],cwd=repo,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    assert bundle_path(parts['component_paths']).is_dir()

def test_zero_strength_edit_reports_unencoded_reference_request(tmp_path,monkeypatch):
    from api.param_defaults import IMG2IMG_DEFAULTS
    parts,_,_,_=equipped(tmp_path);manager=manager_for(parts,tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('zero strength edit must not encode references')
    monkeypatch.setattr(parts['text_encoder'],'forward',forbidden)
    source=Image.new('RGB',(48,32),(50,60,70))
    values=params(IMG2IMG_DEFAULTS,ref_images=images(),denoising_strength=0.)
    result=manager.generate_img2img(values,source)
    assert result[0][0].tobytes()==source.tobytes()
    assert values['moss_image_actual']['native_references']['encoded'] is False
    assert 'text_conditioning' not in values['moss_image_actual']

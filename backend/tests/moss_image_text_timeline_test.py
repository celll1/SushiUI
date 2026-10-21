"""TE window boundaries, independent encoder oracles and production cleanup."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.conditioning import encode_prompts
from core.models.moss_image.conditioning_timeline import ConditioningTimeline
from core.models.moss_image.lora import make_session,component
from core.models.moss_image.text_adapters import component as text_component
from core.models.moss_image.topology_adapter import load_session
from moss_image_text_training_test import owner,pack_text
from moss_image_loader_test import saved_components
from moss_image_control_training_test import dataset,train


def trained(tmp_path,algorithm='lora',decompose=False,packed=False,joint=False):
    parts=saved_components(tmp_path)
    if packed:pack_text(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',algorithm=algorithm,decompose=decompose,joint=joint)
    train(trainer,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    if packed:
        from core.models.moss_image.loader import load_components
        parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    return parts,next(trainer.output_dir.glob('*step_000001.safetensors'))


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
@pytest.mark.parametrize('windows,profiles', [([[0,166],[500,666]],[0,1,1,2,1,1]), ([[0,500],[333,833]],[0,1,1,1,2,3])],ids=['separated','overlap'])
def test_timeline_matches_per_step_current_encoder_and_deduplicates(tmp_path,monkeypatch,algorithm,decompose,windows,profiles):
    import core.models.moss_image.conditioning_timeline as module
    parts,path=trained(tmp_path,algorithm,decompose)
    session=make_session(lambda value:value,lambda *a:None)
    te=parts['text_encoder'];frozen=deepcopy(te.state_dict())
    load_session(session,[dict(path=str(path),step_range=windows[0]),dict(path=str(path),strength=-.5,step_range=windows[1])],
        parts['transformer'],component(parts['transformer']),[text_component(te)])
    calls=[];original=module.encode_prompts
    def record(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(module,'encode_prompts',record)
    prompts={'positive':['a cat','a cat a cat'],'negative':['','a'],'nag_negative':['a','']}
    timeline=ConditioningTimeline(session,te,parts['tokenizer'],prompts,steps=6,te_device='cpu',device='cpu',max_sequence_length=32,cancel=lambda:None)
    assert timeline.receipt()['step_profiles']==profiles
    unique=len(set(profiles))
    assert timeline.receipt()['profiles']==unique and len(calls)==3*unique
    for index in range(6):
        session.set_step(index,6)
        rows=timeline(index,6)
        for role,text in prompts.items():
            expected,mask=encode_prompts(te,parts['tokenizer'],text,device='cpu',max_sequence_length=32)
            torch.testing.assert_close(rows[role],expected,atol=0,rtol=0)
            assert torch.equal(rows[role+'_mask'],mask)
    assert len(calls)==3*unique
    with pytest.raises(ValueError,match='schedule differs'):timeline(0,7)
    session.release()
    assert all(torch.equal(value,te.state_dict()[key]) for key,value in frozen.items())


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('sampler,schedule',[('euler','uniform'),('heun','karras'),('euler','exponential')])
def test_production_switches_actual_context_and_keeps_phase_residency(tmp_path,operation,sampler,schedule):
    from PIL import Image
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from api.param_defaults import IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
    parts,path=trained(tmp_path)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    model,te=parts['transformer'],parts['text_encoder'];frozen=deepcopy(te.state_dict())
    seen=[];phases=[]
    def capture(_m,args):phases.append('dit');seen.append(args[2].detach().clone())
    hook=model.register_forward_pre_hook(capture)
    text_hook=te.register_forward_pre_hook(lambda *_:phases.append('text'))
    values=params(steps=6,cfg_scale=1.,sampler=sampler,schedule_type=schedule,loras=[dict(path=str(path),step_range=[500,1000])])
    image=Image.new('RGB',(32,32),(80,100,120))
    try:
        work=values
        if operation=='txt2img':images,_,_=manager.generate_txt2img(work)
        elif operation=='img2img':
            work={**deepcopy(IMG2IMG_DEFAULTS),**values,'denoising_strength':.6};images,_,_=manager.generate_img2img(work,image)
        elif operation=='inpaint':
            work={**deepcopy(INPAINT_DEFAULTS),**values,'denoising_strength':.6};images,_,_=manager.generate_inpaint(work,image,Image.new('L',image.size,255))
        else:
            work={**deepcopy(OUTPAINT_DEFAULTS),**values,'canvas_width':48,'canvas_height':32,'place_x':16,'place_y':0,'place_width':32,'place_height':32};images,_,_=manager.generate_outpaint(work,image)
    finally:hook.remove();text_hook.remove()
    assert images and seen
    assert not torch.equal(seen[0],seen[-1])
    assert phases==sorted(phases,key=lambda role:0 if role=='text' else 1)
    total=work['moss_image_actual']['sampling']['effective_steps']
    assert work['moss_image_actual']['text_conditioning']['effective_steps']==total
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,values['loras'],model,component(model),[text_component(te)])
    position=0
    try:
        for index in range(total):
            session.set_step(index,total)
            expected,_=encode_prompts(te,parts['tokenizer'],[values['prompt']],device='cpu',max_sequence_length=values['moss_image_options']['max_sequence_length'])
            for _ in range(2 if sampler=='heun' and index<total-1 else 1):
                torch.testing.assert_close(seen[position],expected,atol=0,rtol=0);position+=1
        assert position==len(seen)
    finally:session.release()
    assert all(torch.equal(value,te.state_dict()[key]) for key,value in frozen.items())
    assert all(parameter.device.type=='cpu' for module in (te,model,parts['vae']) for parameter in module.parameters())


@pytest.mark.parametrize('failure',['cancel','encode'])
def test_timeline_failure_restores_encoder_and_all_branches(tmp_path,monkeypatch,failure):
    import core.models.moss_image.conditioning_timeline as module
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    parts,path=trained(tmp_path);te=parts['text_encoder'];frozen=deepcopy(te.state_dict())
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    original=module.encode_prompts;calls=[]
    def broken(*args,**kwargs):
        calls.append(1)
        if len(calls)==2:
            if failure=='encode':raise RuntimeError('encoder failure')
            manager.cancel_requested=True
        return original(*args,**kwargs)
    monkeypatch.setattr(module,'encode_prompts',broken)
    with pytest.raises(RuntimeError,match='encoder failure|cancelled'):
        manager.generate_txt2img(params(steps=6,cfg_scale=1.,loras=[dict(path=str(path),step_range=[500,1000])]))
    assert all(torch.equal(value,te.state_dict()[key]) for key,value in frozen.items())
    assert all(parameter.device.type=='cpu' for parameter in te.parameters())
    manager.cancel_requested=False;monkeypatch.setattr(module,'encode_prompts',original)
    assert manager.generate_txt2img(params(cfg_scale=1.))[0]


@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_packed_qwen_timeline_updates_and_restores(tmp_path,algorithm):
    parts,path=trained(tmp_path,algorithm,packed=True)
    te=parts['text_encoder'];frozen=deepcopy(te.state_dict())
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,[dict(path=str(path),step_range=[500,1000])],parts['transformer'],component(parts['transformer']),[text_component(te)])
    try:
        timeline=ConditioningTimeline(session,te,parts['tokenizer'],{'positive':['a cat']},steps=4,
            te_device='cpu',device='cpu',max_sequence_length=32,cancel=lambda:None)
        assert timeline.receipt()['step_profiles']==[0,0,1,1]
        for index in range(4):
            session.set_step(index,4)
            expected,_=encode_prompts(te,parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
            torch.testing.assert_close(timeline(index,4)['positive'],expected,atol=0,rtol=0)
    finally:session.release()
    assert all(torch.equal(value,te.state_dict()[key]) for key,value in frozen.items())


def test_dit_only_windows_do_not_reencode_text(tmp_path):
    parts,path=trained(tmp_path,joint=True)
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,[dict(path=str(path),apply_to_text_encoder=False,step_range=[500,1000])],
        parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    try:
        timeline=ConditioningTimeline(session,parts['text_encoder'],parts['tokenizer'],{'positive':['a cat']},steps=6,
            te_device='cpu',device='cpu',max_sequence_length=32,cancel=lambda:None)
        assert timeline.receipt()['profiles']==1
        assert timeline.receipt()['step_profiles']==[0]*6
    finally:session.release()


@pytest.mark.parametrize('mode',['output','block','fbcache'])
def test_te_switch_invalidates_existing_acceleration_banks(tmp_path,mode):
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from moss_image_cache_test import MODES
    parts,path=trained(tmp_path)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    values=params(steps=8,cfg_scale=1.,loras=[dict(path=str(path),step_range=[500,1000])],**MODES[mode])
    assert manager.generate_txt2img(values)[0]
    assert values['moss_image_actual']['text_conditioning']['profiles']==2
    assert values['moss_image_actual']['sampling']['acceleration']['invalidations']==1


def test_cfg_and_nag_follow_the_same_text_window(tmp_path):
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    parts,path=trained(tmp_path);model,te=parts['transformer'],parts['text_encoder']
    config=[dict(path=str(path),step_range=[500,1000])]
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,config,model,component(model),[text_component(te)])
    expected=[]
    try:
        for index in range(4):
            session.set_step(index,4)
            expected.append({role:encode_prompts(te,parts['tokenizer'],[text],device='cpu',max_sequence_length=4096)[0]
                for role,text in dict(positive='a cat',negative='a',nag='a cat a cat').items()})
    finally:session.release()
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    seen=[]
    def record(_m,args,kwargs):
        pair=kwargs.get('nag')
        seen.append((args[2].clone(),None if pair is None else pair['negative'].clone()))
    hook=model.register_forward_pre_hook(record,with_kwargs=True)
    try:
        values=params(steps=4,negative_prompt='a',nag_enable=True,nag_negative_prompt='a cat a cat',loras=config)
        assert manager.generate_txt2img(values)[0]
    finally:hook.remove()
    assert len(seen)==8
    for index,rows in enumerate(expected):
        positive,nag=seen[2*index];negative,unused=seen[2*index+1]
        torch.testing.assert_close(positive,rows['positive'],atol=0,rtol=0)
        torch.testing.assert_close(negative,rows['negative'],atol=0,rtol=0)
        assert unused is None
        if nag is not None:torch.testing.assert_close(nag,rows['nag'],atol=0,rtol=0)
    assert any(nag is not None for _,nag in seen)


@pytest.mark.parametrize('sampler',['euler','euler_a','heun','dpmpp_2m','dpmpp_sde','unipc'])
def test_all_flow_solvers_use_the_current_conditional_and_null_rows(sampler):
    from moss_image_runtime_test import fixture,arguments
    from core.models.moss_image.runtime import sample_latents
    model,positive,negative=fixture();seen=[];steps=[]
    hook=model.register_forward_pre_hook(lambda _m,args:seen.append(args[2].clone()))
    def context(index,total):
        assert total==4;steps.append(index)
        shift=.1 if index>=2 else 0.
        return dict(positive=positive+shift,positive_mask=None,negative=negative-shift,negative_mask=None)
    try:actual=sample_latents(**arguments(model,positive,negative),sampler=sampler,conditioning_at_step=context)
    finally:hook.remove()
    assert steps==[0,1,2,3] and torch.isfinite(actual).all()
    position=0
    for index in range(4):
        shift=.1 if index>=2 else 0.
        for _ in range(2 if sampler=='heun' and index<3 else 1):
            torch.testing.assert_close(seen[position],positive+shift,atol=0,rtol=0)
            torch.testing.assert_close(seen[position+1],negative-shift,atol=0,rtol=0);position+=2
    assert position==len(seen)

"""Actual Full source-run state remapping and independent optimizer update oracles."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import pytest
import torch
from core.training.full_parameter_trainer import FullParameterTrainer
from core.depth.conversion import construct
from core.depth.artifacts import describe_source,load_exact,publish
from core.depth.resume import sidecar_writer
from core.depth.fitting import fit
from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
from moss_image_training_public_test import package,topology
from moss_image_vae_swap_test import dataset


def arguments(config=None):
    return dict(device='cpu',train_text_encoder=(config or {}).get('train_text_encoder',False),weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config={**dict(seed=91,bundle_vae=True,use_ema=True,ema_decay=.7,ema_update_every=2,rewarmup_on_optimizer_reset=False,
            gradient_accumulation_steps=2,multi_noise_timesteps=2),**(config or {})})


def train(owner,data,total=2,resume=None):
    owner.train([data],num_epochs=6,total_steps=total,batch_size=1,save_every_n_steps=2,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu' if owner.train_text_encoder else 'swap_onthefly',
        multi_noise_timesteps=2,gradient_accumulation_steps=2,lr_scheduler_type='constant',resume_from_checkpoint=resume,max_optimizer_saves_to_keep=4)


def source(root,layout='flat'):
    model=package(root);config={}
    if layout!='flat':
        spec=topology(model,preserve=layout=='gated')
        if layout in ('hybrid','rich'):
            from core.rewiring.hybrid_spec import default_hybrid_spec
            spec=default_hybrid_spec(spec,{'main':model.config.dim})
        config.update(dit_rewiring_mode='configure',dit_rewiring_spec=spec,dit_partition_training_enabled=True,dit_partition_fixed_count=2)
    if layout=='rich':config.update(train_text_encoder=True,latent_refiner='attach',latent_refiner_width=6,fused_grad_clip_factor=2.,fused_grad_clip_warmup_steps=1)
    owner=FullParameterTrainer(model_path=str(root/'base'),output_dir=str(root/'source'),**arguments(config))
    data=dataset(root);train(owner,data)
    return owner.output_dir/'source_step_000002.safetensors',data,config


def converted(root,path,operation='add',reset=True):
    from core.models.moss_image.loader import load_components
    parts=load_components(path,torch_dtype=torch.float32);description=describe_source(path,'moss_image')
    teacher=load_exact(parts['transformer'],'moss_image',description)
    student,plan=construct(teacher,'moss_image',dict(remove=[1] if operation=='remove' else [],insert=[] if operation=='remove' else [dict(before=2,donor=1,count=1)]))
    if operation=='remove':
        rows=[]
        for index in range(4):
            args=(torch.randn(1,teacher.config.latent_channels,4,4),torch.tensor([200.+150*index]),torch.randn(1,5,teacher.config.text_dim))
            with torch.no_grad():target=teacher(*args).sample.detach()
            rows.append(dict(args=args,kwargs={},target=target,prompt=index,fraction=index/3))
        fit(teacher,student,plan,rows[:2],rows[2:],dict(DEPTH_CONVERSION_DEFAULTS,local_updates=2,global_updates=2,global_scope='local',max_relative_rms=1.),lambda m,a,k:m(*a,**k))
    options=dict(DEPTH_CONVERSION_DEFAULTS,output_name='carried_step_000002.safetensors',resume_reset_fitted=reset,
        resume_state=str(path.with_name('source_step_000002_state.json')),resume_optimizer=str(path.with_name('source_step_000002_optimizer.pt')),
        resume_ema=str(path.with_name('source_step_000002_ema_state.pt')))
    writer=sidecar_writer(options,plan,student,'carried_step_000002',source=description,teacher=teacher)
    result=publish(student,teacher,description,plan,options['output_name'],sidecars=writer)
    return Path(result['model_path']),plan


def by_name(payload):
    return {name:payload['state'].get(number) for names,group in zip(payload['_sushi_param_names'],payload['param_groups']) for name,number in zip(names,group['params'])}


@pytest.mark.parametrize('operation,layout,reset',[('add','flat',True),('add','hybrid',True),('remove','flat',True),('add','rich',True),('remove','flat',False)])
def test_full_carry_moments_ema_scheduler_rng_and_independent_next_adamw(tmp_path,monkeypatch,operation,layout,reset):
    torch.manual_seed(331);path,data,config=source(tmp_path,layout)
    original=torch.load(path.with_name('source_step_000002_optimizer.pt'),map_location='cpu',weights_only=True)
    moments=by_name(original);old_ema=torch.load(path.with_name('source_step_000002_ema_state.pt'),map_location='cpu',weights_only=True)
    output,plan=converted(tmp_path,path,operation,reset=reset)
    runtime=torch.load(output.with_name('carried_step_000002_optimizer.pt'),map_location='cpu',weights_only=True)['_sushi_training_runtime']
    torch.testing.assert_close(runtime['torch_cpu'],original['_sushi_training_runtime']['torch_cpu'],rtol=0,atol=0)
    assert runtime['numpy']==original['_sushi_training_runtime']['numpy'] and runtime['python']==original['_sushi_training_runtime']['python']
    if layout=='rich':
        source_clip=original['_sushi_training_runtime']['gradient_state'];target_clip=runtime['gradient_state']
        for old,new in plan['parameter_map'].items():
            a='transformer.'+old;b=None if new is None else 'transformer.'+new
            if b is not None and a in source_clip['values']:
                torch.testing.assert_close(target_clip['values'][b]['scale'],source_clip['values'][a]['scale'],rtol=0,atol=0)
                assert target_clip['values'][b]['seen']==source_clip['values'][a]['seen']
        assert not any('transformer.'+name in target_clip['values'] for name in plan['fresh_parameters'])
    configuration=dict(config)
    if configuration.get('dit_rewiring_spec'):configuration['dit_rewiring_spec']=plan['target_topology']
    resumed=FullParameterTrainer(model_path=str(output),output_dir=str(output.parent),run_name='carried',resume_from_checkpoint='latest',**arguments(configuration))
    observed=[];load=resumed.load_optimizer_state
    def capture(step):
        result=load(step);names=resumed._build_ema_param_name_map()
        current={names[id(p)]:resumed.optimizer.state.get(p) for group in resumed.optimizer.param_groups for p in group['params']}
        fitted_reset={'transformer.'+name for name in plan.get('fitted_parameters',())} if reset else set()
        for old,new in plan['parameter_map'].items():
            a,b='transformer.'+old,None if new is None else 'transformer.'+new
            if b is not None and a in moments:
                if b in fitted_reset:assert not current[b]
                elif moments[a] is not None:
                    for key,value in moments[a].items():
                        if isinstance(value,torch.Tensor):torch.testing.assert_close(current[b][key],value,rtol=0,atol=0)
        for name in plan['fresh_parameters']:assert not current.get('transformer.'+name)
        original_step=resumed.optimizer.step
        def oracle(*args,**kwargs):
            checks=[]
            for name in ('layers.'+str(plan['source_to_target']['3'])+'.proj.o.weight', 'layers.2.proj.o.weight' if operation=='add' else 'layers.0.proj.o.weight'):
                parameter=dict(resumed.transformer.named_parameters())[name]
                group=next(group for group in resumed.optimizer.param_groups if any(p is parameter for p in group['params']))
                state=resumed.optimizer.state.get(parameter,{})
                before=parameter.detach().double();g=parameter.grad.detach().double();b1,b2=group['betas'];age=int(state.get('step',0))+1
                m=state.get('exp_avg',torch.zeros_like(parameter)).double()*b1+(1-b1)*g
                v=state.get('exp_avg_sq',torch.zeros_like(parameter)).double()*b2+(1-b2)*g.square()
                expected=before*(1-group['lr']*group['weight_decay'])-group['lr']/(1-b1**age)*m/(v.sqrt()/(1-b2**age)**.5+group['eps'])
                checks.append((parameter,expected))
            answer=original_step(*args,**kwargs)
            for parameter,expected in checks:torch.testing.assert_close(parameter.double(),expected,rtol=3e-5,atol=2e-7)
            observed.append(step)
            return answer
        resumed.optimizer.step=oracle
        return result
    monkeypatch.setattr(resumed,'load_optimizer_state',capture)
    loaded_shadow={};ema_load=resumed.load_ema_state
    def capture_ema(step):
        result=ema_load(step)
        for old,new in plan['parameter_map'].items():
            a,b='transformer.'+old,None if new is None else 'transformer.'+new
            if b is not None and a in old_ema['shadow'] and b not in ({'transformer.'+name for name in plan.get('fitted_parameters',())} if reset else set()):
                torch.testing.assert_close(resumed.ema_shadow[b],old_ema['shadow'][a],rtol=0,atol=0)
        for name in plan['fresh_parameters']:
            torch.testing.assert_close(resumed.ema_shadow['transformer.'+name],dict(resumed.transformer.named_parameters())[name],rtol=0,atol=0)
        loaded_shadow.update({name:value.clone() for name,value in resumed.ema_shadow.items()})
        assert resumed._ema_step_counter==old_ema['step_counter']
        return result
    monkeypatch.setattr(resumed,'load_ema_state',capture_ema)
    train(resumed,data,total=6,resume='latest')
    assert observed and resumed._optimizer_update_step==3
    assert resumed._ema_step_counter==old_ema['step_counter']+2
    saved_state=json.loads(output.with_name('carried_step_000006_state.json').read_text(encoding='utf-8'))
    assert saved_state['global_step']==6 and saved_state['optimizer_update_step']==3 and saved_state['scheduler_step']==3
    checkpoint=torch.load(output.with_name('carried_step_000004_ema_state.pt'),map_location='cpu',weights_only=True)
    for name,value in resumed.ema_shadow.items():torch.testing.assert_close(value,checkpoint['shadow'][name],rtol=0,atol=0)
    folder=tmp_path/'second';folder.mkdir()
    for file in output.parent.glob('carried_step_000004*'):
        if file.is_file():shutil.copy2(file,folder/file.name)
    again=FullParameterTrainer(model_path=str(output),output_dir=str(folder),run_name='carried',resume_from_checkpoint='latest',**arguments(configuration))
    train(again,data,total=6,resume='latest')
    for name,value in resumed.transformer.state_dict().items():torch.testing.assert_close(again.transformer.state_dict()[name],value,rtol=0,atol=0)

    if resumed.train_text_encoder:
        for name,value in resumed.text_encoder.state_dict().items():torch.testing.assert_close(again.text_encoder.state_dict()[name],value,rtol=0,atol=0)

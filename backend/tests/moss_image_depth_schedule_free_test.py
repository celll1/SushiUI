"""Schedule-Free native depth carry and independent y/z/variance/average oracles."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import math
import shutil
import pytest
import torch
from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
from core.training.full_parameter_trainer import FullParameterTrainer
from core.training.optimizer_factory import OptimizerFactory
from core.models.moss_image import schedule_free as sf
from core.models.moss_image.loader import load_components
from core.depth.artifacts import describe_source,load_exact,publish
from core.depth.conversion import construct
from core.depth.fitting import fit
from core.depth.resume import sidecar_writer
from moss_image_training_public_test import package,topology
from moss_image_vae_swap_test import dataset
from moss_image_native_depth_resume_test import arguments,by_name
from moss_image_depth_linear_test import examples,settings,call


def cpu_factory(monkeypatch):
    from core.training.optimizers import adamw8bit_ringbuffer as module
    monkeypatch.setattr(module,'get_extension',lambda:SimpleNamespace())
    original=OptimizerFactory.create_optimizer
    def create(**kw):
        if kw['optimizer_type']!='adamw8bit_ringbuffer':return original(**kw)
        return module.AdamW8bit_RingBuffer(kw['params'],lr=kw['learning_rate'],weight_decay=kw['weight_decay'],
            betas=kw['betas'],eps=kw['eps'],use_8bit=False,
            **{key:kw[key] for key in ('schedule_free','warmup_steps','r','weight_lr_power','use_radam','stochastic_rounding')})
    monkeypatch.setattr(OptimizerFactory,'create_optimizer',create)


def options(extra=None):return dict(optimizer='adamw8bit_ringbuffer',optimizer_schedule_free=True,use_ema=False,adapter_lr=.0003,**(extra or {}))


def owner(path,folder,config,resume=None,name=None):
    return FullParameterTrainer(model_path=str(path),output_dir=str(folder),resume_from_checkpoint=resume,
        run_name=name or Path(folder).name,optimizer_schedule_free=True,optimizer_use_radam=config.get('optimizer_use_radam',False),**arguments(config))


def train(own,data,total=2,resume=None):
    own.train([data],num_epochs=6,total_steps=total,batch_size=1,save_every_n_steps=2,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',
        text_encoding_mode='onthefly_gpu' if own.train_text_encoder else 'swap_onthefly',
        optimizer_type='adamw8bit_ringbuffer',multi_noise_timesteps=2,gradient_accumulation_steps=2,
        lr_scheduler_type='constant',resume_from_checkpoint=resume,max_optimizer_saves_to_keep=4)


@pytest.mark.parametrize('operation,layout,reset,radam',[('add','flat',True,False),('remove','flat',True,False),('remove','flat',False,False),
    ('linear','flat',True,False),('add','rich',True,False),('add','flat',True,True),('add','parent',True,False),('add','sharded',True,False)])
def test_source_state_carry_and_independent_next_schedule_free_update(tmp_path,monkeypatch,operation,layout,reset,radam):
    cpu_factory(monkeypatch);torch.manual_seed(601);config=options(dict(optimizer_use_radam=radam));step=12 if radam else 2;last=step+4
    if layout=='parent':
        from moss_image_clean_io_parent_spatial_checkpoint_test import converted
        _,base,_=converted(tmp_path,2,'hybrid');model=load_components(base,torch_dtype=torch.float32)['transformer']
        config.update(latent_refiner='attach',latent_refiner_width=6)
    else:base=tmp_path/'base';model=package(tmp_path)
    stem=f'carried_step_{step:06d}';source_stem=f'source_step_{step:06d}'
    if layout=='rich':
        from core.rewiring.hybrid_spec import default_hybrid_spec
        config.update(dit_rewiring_mode='configure',dit_rewiring_spec=default_hybrid_spec(topology(model,preserve=False),{'main':model.config.dim}),
            dit_partition_training_enabled=True,dit_partition_fixed_count=2,latent_refiner='attach',latent_refiner_width=6,train_text_encoder=True)
    source=owner(base,tmp_path/'source',config);data=dataset(tmp_path)
    with monkeypatch.context() as scoped:
        if layout=='sharded':scoped.setattr('core.models.common.quantized_export.DEFAULT_EXPORT_SHARD_BYTES',8192)
        train(source,data,total=step)
    path=source.output_dir/(source_stem+('.safetensors.index.json' if layout=='sharded' else '.safetensors'));original=torch.load(path.with_name(source_stem+'_optimizer.pt'),weights_only=True,map_location='cpu')
    moments=by_name(original);parts=load_components(path,torch_dtype=torch.float32);description=describe_source(path,'moss_image')
    teacher=load_exact(parts['transformer'],'moss_image',description)
    student,plan=construct(teacher,'moss_image',dict(remove=[] if operation=='add' else [1],insert=[dict(before=2,donor=1,count=1)] if operation=='add' else []))
    if operation!='add':
        training,holdout=examples(teacher)
        recipe=settings();recipe.update(compensation='linear_fold' if operation=='linear' else 'neighbor',local_updates=2,global_updates=2)
        fit(teacher,student,plan,training,holdout,recipe,call)
    request=dict(DEPTH_CONVERSION_DEFAULTS,resume_optimizer=str(path.with_name(source_stem+'_optimizer.pt')),
        resume_state=str(path.with_name(source_stem+'_state.json')),resume_reset_fitted=reset)
    writer=sidecar_writer(request,plan,student,stem,source=description,teacher=teacher)
    output=Path(publish(student,teacher,description,plan,stem+'.safetensors',sidecars=writer)['model_path'])
    config=dict(config)
    if 'dit_rewiring_spec' in config:config['dit_rewiring_spec']=plan['target_topology']
    target=owner(output,output.parent,config,'latest','carried');load=target.load_optimizer_state;observed=[]
    def capture(step):
        result=load(step);opt=target.optimizer;names=target._build_ema_param_name_map()
        assert opt.k==opt.step_count==original['k']==step//2 and opt.train_mode is True
        assert [group[sf.GROUP_STATE] for group in opt.param_groups]==[group[sf.GROUP_STATE] for group in original['param_groups']]
        current={names[id(p)]:opt.state.get(p) for group in opt.param_groups for p in group['params']}
        fitted={'transformer.'+name for name in plan.get('fitted_parameters',())} if reset else set()
        for old,new in plan['parameter_map'].items():
            a='transformer.'+old;b=None if new is None else 'transformer.'+new
            if b is None or a not in moments:continue
            if b in fitted:assert not current[b]
            else:
                for key,value in moments[a].items():
                    if isinstance(value,torch.Tensor):torch.testing.assert_close(current[b][key],value,rtol=0,atol=0)
        for name in plan['fresh_parameters']:assert not current.get('transformer.'+name)
        native_step=opt.step
        def oracle(*args,**kwargs):
            checks=[]
            for group in opt.param_groups:
                average=group[sf.GROUP_STATE];k=opt.k;b1,b2=group['betas']
                multiplier=min(1.,(k+1)/max(group['warmup_steps'],1))
                if group['use_radam']:
                    beta2t=b2**(k+1);rho_inf=2/(1-b2)-1;rho=rho_inf-2*(k+1)*beta2t/(1-beta2t)
                    multiplier=math.sqrt((rho-4)*(rho-2)*rho_inf/((rho_inf-4)*(rho_inf-2)*rho)) if rho>4 else 0.
                rate=group['lr']*multiplier;maximum=max(rate,average['lr_max'])
                weight=(k+1)**group['r']*maximum**group['weight_lr_power'];denominator=average['weight_sum']+weight
                c=weight/denominator if denominator else 0.
                for parameter in group['params']:
                    if parameter.grad is None:continue
                    row=opt.state.get(parameter,{})
                    y=parameter.detach().double();z=row.get('z',parameter.detach()).double().clone()
                    gradient=parameter.grad.detach().double();variance=row.get('exp_avg_sq',torch.zeros_like(parameter)).double()*b2+(1-b2)*gradient.square()
                    normalized=gradient/((variance/(1-b2**(k+1))).sqrt()+group['eps'])+group['weight_decay']*y
                    expected_y=(1-c)*y+c*z+rate*(b1*(1-c)-1)*normalized;expected_z=z-rate*normalized
                    checks.append((parameter,expected_y,expected_z,variance))
            answer=native_step(*args,**kwargs)
            for parameter,y,z,variance in checks:
                torch.testing.assert_close(parameter.double(),y,rtol=5e-5,atol=3e-7)
                torch.testing.assert_close(opt.state[parameter]['z'].double(),z,rtol=5e-5,atol=3e-7)
                torch.testing.assert_close(opt.state[parameter]['exp_avg_sq'].double(),variance,rtol=5e-5,atol=3e-7)
            observed.append(True);return answer
        opt.step=oracle;return result
    monkeypatch.setattr(target,'load_optimizer_state',capture)
    train(target,data,total=last,resume='latest');assert len(observed)==2 and target.optimizer.k==last//2
    parameters=[p for group in target.optimizer.param_groups for p in group['params']]
    before=[p.detach().clone() for p in parameters];rng=torch.get_rng_state().clone();state=deepcopy(target.optimizer.state_dict())
    with sf.evaluation(target):
        for group in target.optimizer.param_groups:
            beta=group['betas'][0]
            for parameter in group['params']:
                y=before[next(index for index,p in enumerate(parameters) if p is parameter)]
                expected=(y.double()-(1-beta)*target.optimizer.state[parameter]['z'].double())/beta
                torch.testing.assert_close(parameter.double(),expected,rtol=3e-5,atol=3e-7)
        torch.rand(5)
    assert torch.equal(rng,torch.get_rng_state()) and all(torch.equal(a,b) for a,b in zip(parameters,before))
    from moss_image_schedule_free_test import same
    same(state,target.optimizer.state_dict())
    folder=tmp_path/'second';folder.mkdir()
    for file in output.parent.glob(f'carried_step_{step+2:06d}*'):
        if file.is_file():shutil.copy2(file,folder/file.name)
    again=owner(output,folder,config,'latest','carried');train(again,data,total=last,resume='latest')
    for name,value in target.transformer.state_dict().items():torch.testing.assert_close(again.transformer.state_dict()[name],value,rtol=0,atol=0)
    assert [group[sf.GROUP_STATE] for group in target.optimizer.param_groups]==[group[sf.GROUP_STATE] for group in again.optimizer.param_groups]
    if target.train_text_encoder:
        for name,value in target.text_encoder.state_dict().items():torch.testing.assert_close(again.text_encoder.state_dict()[name],value,rtol=0,atol=0)
    assert not torch.cuda.is_initialized()

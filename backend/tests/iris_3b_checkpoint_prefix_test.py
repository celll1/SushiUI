"""Iris checkpoint prefixes preserve native gradients, pixels and swap replay."""
from copy import deepcopy
from pathlib import Path
import shutil

import pytest
import torch
from iris_3b_rewiring_test import fixture
from iris_3b_full_trainer_test import setup,cpu_threads
from core.models.iris_3b.checkpointing import block_limit,configure
from core.models.iris_3b.vendor.models import ac


def inputs():
    return torch.randn(2,3,16,24),torch.tensor([200.,600.]),torch.randn(2,8,2,32),torch.ones(2,8)


def trace_calls(monkeypatch,model):
    rows=[];original=ac.run
    indices={id(block):('main',index) for index,block in enumerate(model.blocks)}
    indices.update({id(block):('pixel',index) for index,block in enumerate(model.pixel_blocks or [])})
    def run(fn,args,policy,index,every):
        if id(fn) in indices:rows.append((*indices[id(fn)],policy))
        return original(fn,args,policy,index,every)
    monkeypatch.setattr(ac,'run',run)
    return rows


@pytest.mark.parametrize('topology',['native','residual','hybrid'])
@pytest.mark.parametrize('enabled',[False,True])
@pytest.mark.parametrize('limit',[None,0,1,4])
def test_prefix_gradients_and_pixel_global_policy(monkeypatch,topology,enabled,limit):
    from core.models.iris_3b.residual_unet import restore_topology
    model,cfg,spec=fixture();model.train()
    if topology=='hybrid':
        from core.rewiring.hybrid_spec import default_hybrid_spec
        from core.models.iris_3b.residual_unet import stream_widths
        spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    if topology!='native':restore_topology(model,spec)
    reference=deepcopy(model);reference.activation_checkpointing='none'
    model.activation_checkpointing='full' if enabled else 'none'
    configure(model,dict(dit_gradient_checkpointing_blocks=limit))
    rows=trace_calls(monkeypatch,model)
    x,t,text,mask=inputs();left=x.clone().requires_grad_();right=x.clone().requires_grad_()
    a=reference(left,t,text,y_mask=mask).x;b=model(right,t,text,y_mask=mask).x
    assert torch.equal(a,b)
    a.square().mean().backward();b.square().mean().backward()
    torch.testing.assert_close(right.grad,left.grad,rtol=1e-5,atol=1e-7)
    for (name,p),(_,q) in zip(reference.named_parameters(),model.named_parameters()):
        assert (p.grad is None)==(q.grad is None),name
        if p.grad is not None:torch.testing.assert_close(q.grad,p.grad,rtol=1e-5,atol=1e-7,msg=name)
    for stream,index,policy in rows:
        wanted='full' if enabled and (stream=='pixel' or limit is None or index<limit) else 'none'
        assert policy==wanted,(stream,index,policy,wanted)
    assert {stream for stream,index,policy in rows}=={'main','pixel'}


def test_zero_prefix_keeps_swapped_trunk_checkpointed_and_replays_cpu_transfer(monkeypatch):
    from iris_3b_memory_test import cpu_conductor,fused_updates
    model,cfg,spec=fixture();model.train();model.activation_checkpointing='full'
    reference=deepcopy(model);reference.activation_checkpointing='none'
    layers=list(model.blocks)+list(model.pixel_blocks)
    configure(model,dict(dit_gradient_checkpointing_blocks=0,blocks_to_swap=len(layers)-1))
    conductor=cpu_conductor(layers,1);conductor.register_hooks();rows=trace_calls(monkeypatch,model)
    handles=fused_updates(reference)+fused_updates(model);conductor.register_optimizer_hooks()
    try:
        x,t,text,mask=inputs();left=x.clone().requires_grad_();right=x.clone().requires_grad_()
        a=reference(left,t,text,y_mask=mask).x;b=model(right,t,text,y_mask=mask).x
        assert torch.equal(a,b)
        a.square().mean().backward();b.square().mean().backward();conductor.finish_backward();conductor.flush()
        torch.testing.assert_close(right.grad,left.grad,rtol=1e-5,atol=1e-7)
        for (name,p),(_,q) in zip(reference.named_parameters(),model.named_parameters()):
            assert p.grad is None and q.grad is None,name
            torch.testing.assert_close(q,p,rtol=0,atol=0,msg=name)
        assert ('main',0,'none') in rows
        assert all(policy=='full' for stream,index,policy in rows if stream=='pixel' or index>=1)
        assert conductor.engine.stats().d2h_bytes>0 and not conductor.engine.active
    finally:
        conductor.abort_step();conductor.cleanup()
        for handle in handles:handle.remove()


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('limit',[0,1,2])
def test_actual_prefix_training_sampling_and_resume(tmp_path,monkeypatch,method,limit):
    from core.training.lora_trainer import LoRATrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.arch.base_arch import SampleContext
    initial,data,root=setup(tmp_path,monkeypatch,'cpu_prefetch');initial.cleanup()
    cls=LoRATrainer if method=='lora' else FullParameterTrainer
    config=dict(seed=17,dit_gradient_checkpointing_blocks=limit,gradient_checkpointing=True)
    def make(folder,resume=None):
        return cls(model_path=str(root),output_dir=str(folder),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',mixed_precision=False,
            attention_backend='native',train_config=config.copy(),resume_from_checkpoint=resume)
    options=dict(num_epochs=4,total_steps=4,batch_size=1,save_every_n_steps=1,
        max_step_saves_to_keep=5,max_optimizer_saves_to_keep=5,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],text_encoding_mode='cpu_prefetch',latent_encoding_mode='onthefly_gpu')
    owner=make(tmp_path/'baseline/run');rows=trace_calls(monkeypatch,owner.transformer)
    forward_rows=[]
    def record(module,args):forward_rows.append(tuple(value.detach().clone() for value in args[:3]))
    hook=owner.transformer.register_forward_pre_hook(record)
    try:
        assert owner.transformer._training_gradient_checkpointing_blocks==limit
        owner.train([data],**options)
        expected_inputs=forward_rows.copy()
        assert len(expected_inputs)==4
        import json
        state=json.loads((owner.output_dir/'run_step_000002_state.json').read_text(encoding='utf-8'))
        assert state['iris_stochastic_rng_state']['version']==1
        assert any(stream=='pixel' and policy=='full' for stream,index,policy in rows)
        assert all(policy==('full' if stream=='pixel' or index<limit else 'none') for stream,index,policy in rows)
        rows.clear()
        owner.arch.sample(owner,SampleContext(prompt='red fox',width=32,height=32,
            num_inference_steps=2,guidance_scale=1.,seed=9,sampler='heun'))
        assert rows and all(policy=='none' for stream,index,policy in rows)
        destination=tmp_path/'resumed/run';destination.mkdir(parents=True)
        for path in owner.output_dir.glob('run_step_000002*'):shutil.copy2(path,destination/path.name)
        forward_rows.clear()
        resumed=make(destination,'latest');resumed_hook=resumed.transformer.register_forward_pre_hook(record)
        try:
            assert resumed.transformer._training_gradient_checkpointing_blocks==limit
            resumed.train([data],**(options|dict(resume_from_checkpoint='latest')))
            assert len(forward_rows)==2
            for wanted,actual in zip(expected_inputs[2:],forward_rows):
                for a,b in zip(wanted,actual):assert torch.equal(a,b)
            for name,value in owner.transformer.state_dict().items():
                other=resumed.transformer.state_dict()[name]
                if method=='lora':assert torch.equal(other,value),name
                else:torch.testing.assert_close(other,value,rtol=1e-6,atol=1e-7,msg=name)
        finally:resumed_hook.remove();resumed.cleanup()
    finally:hook.remove();owner.cleanup()


@pytest.mark.parametrize('value',[-1,True,1.5,'1',3])
def test_preload_constructor_and_raw_yaml_refuse_bad_prefix(tmp_path,monkeypatch,value):
    from core.models.iris_3b.loader import save_model
    from iris_3b_native_test import fixture_model
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.train_runner import _prepare_training_process_config
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'iris.safetensors')
    options=dict(dit_gradient_checkpointing_blocks=value)
    document=dict(config=dict(process=[dict(train=options.copy(),model=dict(name_or_path=str(root)),datasets=[])]))
    with pytest.raises(ValueError,match='dit_gradient_checkpointing_blocks'):_prepare_training_process_config(document,str(root))
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',lambda *a,**k:pytest.fail('loaded weights'))
    with pytest.raises(ValueError,match='dit_gradient_checkpointing_blocks'):
        FullParameterTrainer(model_path=str(root),output_dir=str(tmp_path/'bad'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,train_config=options)


@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_prefix_api_yaml_edit_defaults_and_native_depth(tmp_path,method):
    import yaml
    from core.models.iris_3b.loader import save_model
    from iris_3b_native_test import fixture_model
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _prepare_training_process_config
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'iris.safetensors')
    for value in [None,0,1,2]:
        request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,
            total_steps=1,dit_gradient_checkpointing_blocks=value)
        gen=TrainingConfigGenerator();generate=gen.generate_lora_config if method=='lora' else gen.generate_full_finetune_config
        document=yaml.safe_load(generate(request.model_dump(),run_name='prefix',base_model_path=str(root),
            output_dir=str(tmp_path/'out'),dataset_configs=[dict(dataset_id=1,path=str(tmp_path))]))
        _prepare_training_process_config(document,str(root));process=document['config']['process'][0]
        restored=_extract_request_params_from_yaml(process,job=method)
        assert process['train']['dit_gradient_checkpointing_blocks']==restored['dit_gradient_checkpointing_blocks']==value
    with pytest.raises(ValueError,match='between 0 and 2'):
        TrainingRunCreateRequest(base_model_path=str(root),training_method=method,dit_gradient_checkpointing_blocks=3)
    key='dit_gradient_checkpointing_blocks'
    public=yaml.safe_load((Path(__file__).parents[2]/'openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['TrainingRunCreateRequest']['properties'][key]
    runtime=TrainingRunCreateRequest.model_json_schema()['properties'][key]
    assert public['default']==runtime['default']==TRAINING_DEFAULTS[key]
    assert public['description']==runtime['description']


def test_alias_conflicts_and_reconfigure_removes_prior_prefix():
    model,cfg,spec=fixture()
    assert block_limit(dict(qwen_gradient_checkpointing_blocks=1),4)==1
    with pytest.raises(ValueError,match='conflicts'):
        block_limit(dict(dit_gradient_checkpointing_blocks=1,qwen_gradient_checkpointing_blocks=2),4)
    configure(model,dict(dit_gradient_checkpointing_blocks=1))
    configure(model,{})
    assert model._training_gradient_checkpointing_blocks is None

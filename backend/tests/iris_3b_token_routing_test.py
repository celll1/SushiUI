"""Native Iris routes patch/RoPE rows together and restores identity-carried pixels."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from iris_3b_native_test import fixture_model
from iris_3b_full_trainer_test import setup,cpu_threads


@pytest.mark.parametrize('checkpoint',['none','full'])
@pytest.mark.parametrize('span',[(0,1),(1,2),(0,9)])
def test_routed_tokens_rope_and_all_gradient_oracle(monkeypatch,checkpoint,span):
    from core.training import token_routing
    model,_,positive,_=fixture_model();model.activation_checkpointing=checkpoint;oracle=deepcopy(model)
    kept=torch.tensor([0,2,5]);calls=[]
    def select(tokens,ratio,device,**kwargs):calls.append((tokens,ratio));return kept
    monkeypatch.setattr(token_routing,'select_kept_indices',select)
    start,end=span;last=min(end,len(model.blocks))
    old={};reference_parameters=dict(oracle.named_parameters())
    hooks=[]
    def before(module,args):
        s,y,cond,rope_img,rope_txt=args
        old['full']=s
        return s[:,kept],y,cond,rope_img[kept],rope_txt
    def after(module,args,out):
        s,y=out
        full=old['full']
        mask=torch.zeros(full.shape[1],dtype=torch.bool);mask[kept]=True
        values=[];index=0
        for token in range(full.shape[1]):
            if mask[token]:values.append(s[:,index]);index+=1
            else:values.append(full[:,token])
        return torch.stack(values,dim=1),y
    hooks.append(oracle.blocks[start].register_forward_pre_hook(before))
    def route_rope(module,args):
        s,y,cond,rope_img,rope_txt=args
        return s,y,cond,rope_img[kept],rope_txt
    for index in range(start+1,last):
        hooks.append(oracle.blocks[index].register_forward_pre_hook(route_rope))
    hooks.append(oracle.blocks[last-1].register_forward_hook(after))
    rows=[]
    for index,block in enumerate(model.blocks):
        def trace(module,args,index=index):
            rows.append((index,args[0].shape[1],args[1].shape[1],args[3].detach().clone()))
        hooks.append(block.register_forward_pre_hook(trace))
    pixels=torch.randn(2,3,8,12);times=torch.tensor([200.,700.])
    actual=model(pixels,times,positive.embeddings,y_mask=positive.mask,
                 tread_config=dict(drop_ratio=.5,start_block=start,end_block=end))
    # The oracle hooks are outside checkpoint recomputation; retain its activations.
    oracle.activation_checkpointing='none'
    expected=oracle(pixels,times,positive.embeddings,y_mask=positive.mask)
    torch.testing.assert_close(actual.x,expected.x,rtol=1e-5,atol=1e-7)
    actual.x.square().mean().backward();expected.x.square().mean().backward()
    assert calls==[(6,.5)]
    first_pass=rows[:2]
    full_rope=model._fetch_rope_img((2,3),pixels.device)
    for index,image_tokens,text_tokens,rope in first_pass:
        assert image_tokens==(3 if start<=index<last else 6)
        assert text_tokens==8
        assert torch.equal(rope,full_rope[kept] if start<=index<last else full_rope)
    for name,parameter in model.named_parameters():
        wanted=reference_parameters[name].grad
        if wanted is None:assert parameter.grad is None,name
        else:torch.testing.assert_close(parameter.grad,wanted,rtol=1e-4,atol=1e-7,msg=name)
    assert model.pixel_blocks[0].attn.qkv.weight.grad is not None
    for hook in hooks:hook.remove()


def test_eval_zero_ratio_and_no_dropped_token_are_exact_without_rng():
    model,_,positive,_=fixture_model();pixels=torch.randn(2,3,8,12);times=torch.tensor([200.,700.])
    expected=model(pixels,times,positive.embeddings,y_mask=positive.mask).x
    state=torch.random.get_rng_state()
    for ratio in [0.,.01]:
        actual=model(pixels,times,positive.embeddings,y_mask=positive.mask,
            tread_config=dict(drop_ratio=ratio,start_block=0,end_block=2)).x
        assert torch.equal(actual,expected) and torch.equal(state,torch.random.get_rng_state())
    model.eval()
    actual=model(pixels,times,positive.embeddings,y_mask=positive.mask,
        tread_config=dict(drop_ratio=.5,start_block=0,end_block=2)).x
    assert torch.equal(actual,expected) and torch.equal(state,torch.random.get_rng_state())


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('dropout',[False,True])
def test_actual_tread_training_samples_and_random_resume(tmp_path,monkeypatch,method,dropout):
    import shutil
    from PIL import Image
    from core.training import token_routing
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial,data,root=setup(tmp_path,monkeypatch,'cpu_prefetch');initial.cleanup()
    for index in range(2):
        path=tmp_path/f'extra_{index}.png';Image.new('RGB',(32,32),(40+index*80,80,60)).save(path)
        data.items.append(dict(data.items[0],image_path=str(path)))
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    config=dict(seed=3 if dropout else 17,tread_enable=True,tread_drop_ratio=.5,tread_start_block=0,
        tread_end_block=1 if dropout else 9)
    if dropout:config.update(block_skip_rate=.35,block_skip_protect_start=0,block_skip_protect_end=0)
    def trainer(folder,resume=None):
        return cls(model_path=str(root),output_dir=str(folder),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',mixed_precision=False,attention_backend='native',
            train_config=config.copy(),resume_from_checkpoint=resume)
    masks=[];rows=[];lengths=[];skip_masks=[]
    original=token_routing.select_kept_indices
    def select(*args,**kwargs):
        result=original(*args,**kwargs);masks.append(result.clone());return result
    monkeypatch.setattr(token_routing,'select_kept_indices',select)
    if dropout:
        from core.training import block_dropout
        original_draw=block_dropout.compute_skip_mask
        def draw(*args,**kwargs):
            result=original_draw(*args,**kwargs)
            skip_masks.append(list(result[0]))
            return result
        monkeypatch.setattr(block_dropout,'compute_skip_mask',draw)
    def record(module,args,kwargs):rows.append(tuple(value.detach().clone() for value in args[:3]))
    options=dict(num_epochs=2,total_steps=4,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        max_step_saves_to_keep=5,max_optimizer_saves_to_keep=5,enable_bucketing=False,
        base_resolutions=[32],text_encoding_mode='cpu_prefetch',latent_encoding_mode='onthefly_gpu')
    baseline=trainer(tmp_path/'baseline/run');hook=baseline.transformer.register_forward_pre_hook(record,with_kwargs=True)
    block_hook=baseline.transformer.blocks[0].register_forward_pre_hook(lambda m,a:lengths.append((m.training,a[0].shape[1])))
    try:
        baseline.train([data],**options)
        expected_masks=masks.copy();expected_rows=rows.copy();expected_skips=skip_masks.copy()
        if dropout:
            assert len(skip_masks)==4 and all(not mask[0] for mask in skip_masks)
            assert any(mask[1] for mask in skip_masks) and any(not mask[1] for mask in skip_masks)
        assert len(masks)==4 and all(mask.numel()==32 for mask in masks)
        assert lengths and all(length==32 for training,length in lengths if training)
        from core.training.arch.base_arch import SampleContext
        baseline.arch.sample(baseline,SampleContext(
            prompt='red fox',width=32,height=32,num_inference_steps=2,guidance_scale=1.,seed=9,sampler='heun'))
        assert any(not training and length==64 for training,length in lengths)
        destination=tmp_path/'resumed/run';destination.mkdir(parents=True)
        for path in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(path,destination/path.name)
        masks.clear();rows.clear();skip_masks.clear()
        resumed=trainer(destination,'latest');resumed_hook=resumed.transformer.register_forward_pre_hook(record,with_kwargs=True)
        try:
            resumed.train([data],**(options|dict(resume_from_checkpoint='latest')))
            assert len(masks)==2 and all(torch.equal(a,b) for a,b in zip(expected_masks[2:],masks))
            if dropout:assert skip_masks==expected_skips[2:]
            assert len(rows)==2
            for wanted,actual in zip(expected_rows[2:],rows):
                for a,b in zip(wanted,actual):assert torch.equal(a,b)
            for name,value in baseline.transformer.state_dict().items():
                actual=resumed.transformer.state_dict()[name]
                if method=='lora':assert torch.equal(value,actual),name
                else:torch.testing.assert_close(value,actual,rtol=1e-6,atol=1e-7,msg=name)
            def counters(owner):
                return {name:float(owner.optimizer.state[parameter]['step'])
                    for name,parameter in owner.transformer.named_parameters()
                    if parameter in owner.optimizer.state}
            assert counters(resumed)==counters(baseline)
            assert set(counters(resumed).values())==({2.,4.} if dropout else {4.})
        finally:resumed_hook.remove();resumed.cleanup()
    finally:hook.remove();block_hook.remove();baseline.cleanup()


@pytest.mark.parametrize('policy',[dict(tread_drop_ratio=-.1),dict(tread_drop_ratio=1.),
    dict(tread_drop_ratio=float('nan')),dict(tread_start_block=-1),
    dict(tread_start_block=2,tread_end_block=2),dict(blocks_to_swap=1)])
def test_api_refuses_invalid_or_pending_token_routing(tmp_path,policy):
    from core.models.iris_3b.loader import save_model
    from api.routes import TrainingRunCreateRequest
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'iris.safetensors')
    with pytest.raises(ValueError):TrainingRunCreateRequest(base_model_path=str(root),tread_enable=True,**policy)


@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_tread_api_yaml_edit_and_preload_depth_guard(tmp_path,monkeypatch,method):
    import yaml
    from core.models.iris_3b.loader import save_model
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _prepare_training_process_config
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'iris.safetensors')
    values=dict(tread_enable=True,tread_drop_ratio=.5,tread_start_block=0,tread_end_block=26)
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,total_steps=1,**values)
    gen=TrainingConfigGenerator();generate=gen.generate_lora_config if method=='lora' else gen.generate_full_finetune_config
    document=yaml.safe_load(generate(request.model_dump(),run_name='route',base_model_path=str(root),
        output_dir=str(tmp_path/'out'),dataset_configs=[dict(dataset_id=1,path=str(tmp_path))]))
    _prepare_training_process_config(document,str(root));process=document['config']['process'][0]
    restored=_extract_request_params_from_yaml(process,job=method)
    public=yaml.safe_load((Path(__file__).parents[2]/'openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['TrainingRunCreateRequest']['properties']
    runtime=TrainingRunCreateRequest.model_json_schema()['properties']
    for key,value in values.items():
        assert process['train'][key]==restored[key]==value
        assert public[key]['description']==runtime[key]['description']
        assert public[key]['default']==runtime[key]['default']==TRAINING_DEFAULTS[key]
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',lambda *a,**k:pytest.fail('loaded weights'))
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    with pytest.raises(ValueError,match='start must be below the patch trunk depth'):
        cls(model_path=str(root),output_dir=str(tmp_path/'bad'),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',mixed_precision=False,train_config=values|dict(tread_start_block=2))


def test_routing_excludes_span_from_dropout_and_repa(monkeypatch):
    from core.training import block_dropout,token_routing
    from core.training.repa import assert_repa_depth_compatible
    model,_,positive,_=fixture_model();seen=[]
    monkeypatch.setattr(token_routing,'select_kept_indices',lambda *a,**k:torch.tensor([0,2,5]))
    original=block_dropout.compute_skip_mask
    def draw(*args,**kwargs):seen.append(kwargs['exclude']);return original(*args,**kwargs)
    monkeypatch.setattr(block_dropout,'compute_skip_mask',draw)
    model(torch.randn(2,3,8,12),torch.tensor([200.,700.]),positive.embeddings,y_mask=positive.mask,
        tread_config=dict(drop_ratio=.5,start_block=0,end_block=1),
        block_skip_config=dict(skip_rate=.2,protect_start=0,protect_end=0))
    assert seen==[{0}]
    owner=SimpleNamespace(tread_config=dict(drop_ratio=.5,start_block=0,end_block=1),
        blockskip_config=None,block_skip_config=None)
    with pytest.raises(ValueError,match='inside the TREAD routed span'):assert_repa_depth_compatible(owner,0,2)
    assert_repa_depth_compatible(owner,1,2)

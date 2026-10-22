"""Structural ReLoRA keeps full payloads while only Linear factors reset."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
import moss_image_relora_accumulation_test as accumulation
import moss_image_frozen_caption_relora_test as equipped
from moss_image_control_training_test import dataset,train


def source(root,profile,packed):
    equipped.source(root,'gated' if profile=='gated_hybrid' else profile,packed=packed)
    if profile!='gated_hybrid':return
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata
    from core.rewiring.hybrid_spec import default_hybrid_spec
    model=load_transformer(root/'base',dtype=torch.float32)
    restore_topology(model,default_hybrid_spec(model._residual_unet_spec,{'main':model.config.dim}))
    path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    metadata.update(model_topology_metadata(model))
    save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(path),metadata=metadata)


def payloads(trainer):
    from core.adapters.full_module import FullModulePayload
    return {name:layer for name,layer in trainer.lora_layers.items() if isinstance(layer,FullModulePayload)}


@pytest.mark.parametrize('profile',['gated','hybrid','parent_hybrid','gated_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('role',['dit','joint'])
@pytest.mark.parametrize('mnt,gas,checkpoint',[(1,1,1),(2,3,4)])
def test_actual_structural_relora_continuation(tmp_path,monkeypatch,profile,packed,role,mnt,gas,checkpoint,*,strategy="full_reset",unit="steps"):
    monkeypatch.setattr(accumulation,'saved_components',lambda root:source(root,profile,packed))
    original=accumulation.owner;owners=[];snapshots=[];cycles=[]
    def owner(*args,**kwargs):
        trainer=original(*args,**kwargs);full=payloads(trainer);assert full
        initial={name:{key:value.clone() for key,value in layer.branch_tensors().items()} for name,layer in full.items()}
        perform=trainer.perform_merge_reinit_cycle
        def merge(step,epoch):
            parameters=[p for layer in full.values() for p in layer.trainable_parameters()]
            values=[p.detach().clone() for p in parameters]
            states=deepcopy([trainer.optimizer.state.get(p,{}) for p in parameters])
            perform(step,epoch);cycles.append(step)
            for p,wanted,state in zip(parameters,values,states):
                assert torch.equal(p,wanted)
                actual=trainer.optimizer.state.get(p,{})
                assert state.keys()==actual.keys()
                for key,value in state.items():
                    if isinstance(value,torch.Tensor):assert torch.equal(value,actual[key]),key
                    else:assert value==actual[key]
        trainer.perform_merge_reinit_cycle=merge;owners.append(trainer);snapshots.append(initial);return trainer
    monkeypatch.setattr(accumulation,'owner',owner)
    accumulation.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,role,mnt,gas,checkpoint,
        extra={'full_finetune_dequantize_int8_base':packed,'optimizer_reset_strategy':strategy},unit=unit)
    assert len(owners)==2 and cycles
    for trainer,initial in zip(owners,snapshots):
        full=payloads(trainer)
        assert not set(full).intersection(trainer._moss_relora_history[0])
        assert trainer.arch.training_runtime_recipe(trainer)['structural_relora']['optimizer_policy']=='preserve-structural-state'
        for name,layer in full.items():assert any(not torch.equal(value,initial[name][key]) for key,value in layer.branch_tensors().items()),name


@pytest.mark.parametrize('profile',['hybrid_cpu','hybrid_recompute'])
@pytest.mark.parametrize('packed',[False,True])
def test_structural_cpu_and_recomputed_skips(tmp_path,monkeypatch,profile,packed):
    test_actual_structural_relora_continuation(tmp_path,monkeypatch,profile,packed,'joint',2,3,4)


@pytest.mark.parametrize('profile',['gated','hybrid','parent_hybrid','gated_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('role',['dit','joint'])
def test_structural_original_source_generation(tmp_path,profile,packed,role):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    source(tmp_path,profile,packed)
    trainer=accumulation.owner(tmp_path,tmp_path/'run',role,gas=1,every=2,extra={'full_finetune_dequantize_int8_base':packed})
    train(trainer,dataset(tmp_path),num_epochs=4,total_steps=5,save_every_n_steps=5,text_encoding_mode=trainer.config['text_encoding_mode'])
    path=next(trainer.output_dir.glob('*step_000005.safetensors'));values=load_file(str(path))
    full=payloads(trainer);assert full
    for name,layer in full.items():
        assert name+'.alpha' not in values
        for key,value in layer.branch_tensors().items():assert torch.equal(value,values[name+'.'+key])
    from core.models.moss_image.relora import resume_path
    with safe_open(str(resume_path(path)),framework='pt',device='cpu') as handle:
        assert not any(key.startswith(('rewiring_modules.','moss_unet_gates.')) for key in handle.keys())
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    for name in ('transformer','text_encoder'):parts[name].eval();getattr(trainer,name).eval()
    frozen={name:{key:value.clone() for key,value in parts[name].state_dict().items()} for name in ('transformer','text_encoder')}
    image=torch.ones(2,8,4,4);time=torch.tensor([200.,600.])
    def run(model,encoder,tokenizer):
        with torch.no_grad():
            text,mask=encode_prompts(encoder,tokenizer,['a cat',''],device='cpu',max_sequence_length=32)
            return model(image,time,text,mask).sample
    baseline=run(parts['transformer'],parts['text_encoder'],parts['tokenizer'])
    expected=run(trainer.transformer,trainer.text_encoder,trainer.tokenizer)
    session=make_session(lambda value:value,lambda *args:None)
    components=[component(parts['transformer']),text_component(parts['text_encoder'])]
    try:
        load_session(session,[dict(path=str(path),strength=1)],parts['transformer'],components[0],[components[1]])
        torch.testing.assert_close(run(parts['transformer'],parts['text_encoder'],parts['tokenizer']),expected,atol=1e-5,rtol=1e-5)
        session.unload(components)
        for change in [dict(strength=0),dict(strength=-.5),dict(step_range=[500,1000])]:
            with pytest.raises(ValueError,match='strength one'):
                load_session(session,[dict(dict(path=str(path),strength=1),**change)],parts['transformer'],components[0],[components[1]])
        torch.testing.assert_close(run(parts['transformer'],parts['text_encoder'],parts['tokenizer']),baseline,atol=0,rtol=0)
        for name,state in frozen.items():assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in state.items())
    finally:session.release()


@pytest.mark.parametrize('profile',['gated','hybrid','parent_hybrid','gated_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
def test_structural_dense_parameter_gradient_oracle(tmp_path,profile,packed):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import iter_targets,flatten_to_key
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear,materialize_convrot_linears
    from core.models.moss_image.full_text import align_cpu_storage
    from core.models.moss_image.attention import install_attention
    from torch import nn
    source(tmp_path,profile,packed)
    trainer=accumulation.owner(tmp_path,tmp_path/'run','dit',gas=1,
        extra={'full_finetune_dequantize_int8_base':packed,'gradient_checkpointing':True})
    from core.models.moss_image.relora_structural import split_layers
    linear,full=split_layers(trainer.lora_layers)
    model=trainer.transformer.train();align_cpu_storage(model)
    with torch.no_grad():
        for layer in linear.values():layer.lora_up.weight.normal_(std=.02)
        for layer in full.values():
            for value in layer.branch_tensors().values():value.add_(torch.randn_like(value)*.02)
    reference=load_components(tmp_path/'base',torch_dtype=torch.float32)['transformer']
    for path,parent,slot,current in list(iter_targets(reference)):
        if flatten_to_key(path) not in linear or not isinstance(current,ConvRotInt8Linear):continue
        holder=nn.Module();holder.add_module('target',current);materialize_convrot_linears(holder,torch.float32)
        if isinstance(parent,nn.ModuleDict):parent[slot]=holder.target
        else:setattr(parent,slot,holder.target)
    align_cpu_storage(reference);reference.requires_grad_(False).train();install_attention(reference,'native',training=True)
    overrides={};factors={};structures=[]
    for path,parent,slot,current in iter_targets(reference):
        name=flatten_to_key(path)
        if name not in linear:continue
        live=linear[name];down=live.lora_down.weight.detach().clone().requires_grad_();up=live.lora_up.weight.detach().clone().requires_grad_()
        overrides[path+'.weight']=current.weight.detach()+up@down*live.scale;factors[name]=(down,up)
    for name,layer in full.items():
        for key,target in layer.branch_tensors().items():
            path=f'rewiring_preservation.regions.{key}.gate' if name=='moss_unet_gates' else name+'.'+key
            leaf=target.detach().clone().requires_grad_();overrides[path]=leaf;structures.append((path,target,leaf))
    image=torch.randn(2,8,4,4);time=torch.tensor([200.,600.]);text=torch.randn(2,5,256)
    mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    actual=model(image,time,text,mask).sample
    expected=torch.func.functional_call(reference,overrides,(image,time,text,mask)).sample
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=1e-5)
    actual.square().sum().backward();expected.square().sum().backward()
    for name,(down,up) in factors.items():
        torch.testing.assert_close(linear[name].lora_down.weight.grad,down.grad,atol=1e-5,rtol=1e-4,msg=name+'.down')
        torch.testing.assert_close(linear[name].lora_up.weight.grad,up.grad,atol=1e-5,rtol=1e-4,msg=name+'.up')
    assert structures
    for path,target,leaf in structures:
        assert target.grad is not None and target.grad.abs().sum()>0,path
        torch.testing.assert_close(target.grad,leaf.grad,atol=1e-5,rtol=1e-4,msg=path)


@pytest.mark.parametrize('damage',['missing_gate','hybrid_shape','nonfinite_gate','recipe','base'])
@pytest.mark.parametrize('checkpoint',[1,4])
def test_structural_resume_refuses_corruption(tmp_path,monkeypatch,damage,checkpoint):
    source(tmp_path,'gated_hybrid',False)
    trainer=accumulation.owner(tmp_path,tmp_path/'baseline'/'run','dit',gas=3,every=2)
    data=dataset(tmp_path);options=dict(total_steps=6,multi_noise_timesteps=1,gradient_accumulation_steps=3,
        save_every_n_steps=1,max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20)
    train(trainer,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    files=list(trainer.output_dir.glob(f'*step_{checkpoint:06d}*'));assert files
    for file in files:shutil.copy2(file,destination/file.name)
    if damage in {'missing_gate','hybrid_shape','nonfinite_gate'}:
        path=next(destination.glob('*.safetensors'))
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        values=load_file(str(path));gate=next(key for key in values if key.startswith('moss_unet_gates.'))
        if damage=='missing_gate':values.pop(gate)
        elif damage=='nonfinite_gate':values[gate].fill_(float('nan'))
        else:
            key=next(key for key in values if key.startswith('rewiring_modules.'));values[key]=torch.zeros(1)
        save_file(values,str(path),metadata=metadata)
        from core.models.moss_image.relora import resume_path,file_digest
        companion=resume_path(path)
        if companion.is_file():
            with safe_open(str(companion),framework='pt',device='cpu') as handle:record=handle.metadata()
            record['artifact_sha256']=file_digest(path);save_file(load_file(str(companion)),str(companion),metadata=record)
    elif damage=='recipe':
        from core.training.checkpoint_runtime import RUNTIME_KEY
        path=next(destination.glob('*_optimizer.pt'));value=torch.load(path,map_location='cpu',weights_only=False)
        value[RUNTIME_KEY]['recipe'].pop('structural_relora');torch.save(value,path)
    else:
        path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        values=load_file(str(path));key=next(key for key in values if key.startswith('rewiring_modules.'))
        values[key].add_(.01);save_file(values,str(path),metadata=metadata)
    from core.training.ops import moss_image_ops
    def forbidden(*args,**kwargs):raise AssertionError('Corrupt structural resume reached training')
    monkeypatch.setattr(moss_image_ops,'train_step',forbidden)
    with pytest.raises(ValueError):
        resumed=accumulation.owner(tmp_path,destination,'dit',gas=3,every=2,resume='latest')
        train(resumed,data,'latest',**dict(options,total_steps=9))


@pytest.mark.parametrize('profile',['gated','hybrid','parent_hybrid','gated_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
def test_public_structural_relora_scope(tmp_path,monkeypatch,profile,packed):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'equipped';source(root,profile,packed)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'relora',model_path_override=str(root/'base'),
        extra_training_options=dict(train_unet=True,train_adapter=True,train_text_encoder=True,
            full_finetune_dequantize_int8_base=packed,gradient_accumulation_steps=3,multi_noise_timesteps=2))


@pytest.mark.parametrize('strategy',['magnitude_pruning','random_pruning'])
def test_structural_pruning_preserves_slots(tmp_path,monkeypatch,strategy):
    test_actual_structural_relora_continuation(tmp_path,monkeypatch,'gated_hybrid',True,'joint',2,3,4,strategy=strategy)


def test_structural_epoch_merge_continuation(tmp_path,monkeypatch):
    test_actual_structural_relora_continuation(tmp_path,monkeypatch,'gated_hybrid',True,'joint',2,3,4,unit='epochs')


@pytest.mark.parametrize('damage',['nonfinite_gate','hybrid_shape'])
def test_failed_structural_restore_is_atomic(tmp_path,damage):
    from core.models.moss_image.relora import restore_resume,resume_path,resume_recipe,file_digest
    source(tmp_path,'gated_hybrid',False)
    trainer=accumulation.owner(tmp_path,tmp_path/'run','dit',gas=1,every=2)
    train(trainer,dataset(tmp_path),total_steps=3,multi_noise_timesteps=1,save_every_n_steps=3)
    path=next(trainer.output_dir.glob('*step_000003.safetensors'))
    clean=accumulation.owner(tmp_path,tmp_path/'fresh','dit',gas=1,every=2)
    for name in ('_moss_external_conditioner_cache_recipe','_moss_frozen_text_recipe'):
        if hasattr(trainer,name):setattr(clean,name,deepcopy(getattr(trainer,name)))
    assert resume_recipe(clean)==resume_recipe(trainer)
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(path))
    key=next(key for key in values if key.startswith('moss_unet_gates.' if damage=='nonfinite_gate' else 'rewiring_modules.'))
    if damage=='nonfinite_gate':values[key].fill_(float('nan'))
    else:values[key]=torch.zeros(1)
    save_file(values,str(path),metadata=metadata)
    companion=resume_path(path)
    with safe_open(str(companion),framework='pt',device='cpu') as handle:record=handle.metadata()
    record['artifact_sha256']=file_digest(path);save_file(load_file(str(companion)),str(companion),metadata=record)
    before={key:value.clone() for key,value in clean.transformer.state_dict().items()}
    with pytest.raises(ValueError):restore_resume(clean,path,metadata)
    assert not clean._moss_relora_history
    assert all(torch.equal(value,clean.transformer.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('profile',['gated','hybrid','parent_hybrid','gated_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
def test_structural_live_preview_restores_state_and_cancel(tmp_path,profile,packed):
    from core.models.moss_image.training_sampling import generate_sample
    from core.training.arch.base_arch import SampleContext
    source(tmp_path,profile,packed)
    trainer=accumulation.owner(tmp_path,tmp_path/'run','joint',gas=1,every=2,
        extra={'full_finetune_dequantize_int8_base':packed})
    train(trainer,dataset(tmp_path),total_steps=3,multi_noise_timesteps=1,save_every_n_steps=3,
        text_encoding_mode=trainer.config['text_encoding_mode'])
    assert trainer.merge_count==1
    modes=[(module,module.training) for root in (trainer.transformer,trainer.text_encoder,trainer.vae) for module in root.modules()]
    states={name:{key:value.clone() for key,value in getattr(trainer,name).state_dict().items()} for name in ('transformer','text_encoder')}
    rng=torch.get_rng_state().clone()
    ctx=SampleContext(prompt='a cat',negative_prompt='',width=32,height=32,num_inference_steps=2,guidance_scale=3.,seed=14)
    image=generate_sample(trainer,ctx)
    assert image.size==(32,32)
    def cancel(*args):raise RuntimeError('cancelled')
    ctx.step_progress_callback=cancel
    with pytest.raises(RuntimeError,match='cancelled'):generate_sample(trainer,ctx)
    ctx.step_progress_callback=None
    assert generate_sample(trainer,ctx).tobytes()==image.tobytes()
    assert torch.equal(torch.get_rng_state(),rng)
    assert all(module.training==mode for module,mode in modes)
    for name,state in states.items():assert all(torch.equal(value,getattr(trainer,name).state_dict()[key]) for key,value in state.items())

"""Caption ReLoRA inherits immutable U-Net structures without merge payloads."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file,load_file
import moss_image_relora_accumulation_test as accumulation
from moss_image_control_training_test import dataset,train

PROFILES=['residual','gated','parent','hybrid','parent_hybrid']


def source(root,profile,*,packed=False):
    from moss_image_loader_test import saved_components
    from core.models.moss_image.model import MOSSImageTransformer,load_transformer
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    from moss_image_local_refiner_grid_test import topology
    components=saved_components(root);config=dict(components['transformer'].config)
    config={key:value for key,value in config.items() if not key.startswith('_')}
    config.update(num_layers=4)
    if packed:config.update(dim=256,ffn_dim=256,num_heads=4)
    model=MOSSImageTransformer(**config)
    folder=root/'base'/'transformer';path=folder/'diffusion_pytorch_model.safetensors';quant_metadata={}
    if packed:
        from core.models.moss_image.conversion import convert_shard
        from moss_image_text_training_test import pack_text
        (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')),encoding='utf-8')
        state=model.state_dict();save_file(state,str(path))
        target=folder/'packed.safetensors'
        assert convert_shard(path,target,config,expected_keys=state,provenance={'test':True})['layers']
        with safe_open(str(target),framework='pt',device='cpu') as handle:quant_metadata=handle.metadata()
        target.replace(path);model=load_transformer(root/'base',dtype=torch.float32)
        pack_text(root)
    if profile=='hybrid_cpu':
        from moss_image_hybrid_test import graph
        spec=graph(model,False,storage='cpu')
    else:spec=topology(model,profile)
    restore_topology(model,spec)
    metadata=dict(quant_metadata,model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model))
    (folder/'config.json').write_text(json.dumps(dict(native_config(model),_class_name='MOSSImageTransformer')),encoding='utf-8')
    save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(path),metadata=metadata)


def assert_linear_ownership(trainer):
    from core.training.adapters.base_adapter import LORA_COMPONENT_ADAPTER,LORA_COMPONENT_TEXT_ENCODER
    assert trainer.lora_layers and not trainer.adapter.owns_hybrid_payload
    assert all(hasattr(layer,'lora_down') and hasattr(layer,'lora_up') and hasattr(layer,'original_module') for layer in trainer.lora_layers.values())
    assert set(trainer.adapter.lora_components.values())<={LORA_COMPONENT_ADAPTER,LORA_COMPONENT_TEXT_ENCODER}
    assert any(trainer.adapter.lora_components[name]==LORA_COMPONENT_ADAPTER for name in trainer.lora_layers)
    for name,parameter in trainer.transformer.named_parameters():
        if not name.startswith('text_embedder.'):assert not parameter.requires_grad,name


def assert_caption_learned(trainer):
    from core.training.adapters.base_adapter import LORA_COMPONENT_ADAPTER
    names=[name for name in trainer.lora_layers if trainer.adapter.lora_components[name]==LORA_COMPONENT_ADAPTER]
    assert any(cycle[name][1].count_nonzero()>0 for cycle in trainer._moss_relora_history for name in names)


@pytest.mark.parametrize('profile',PROFILES)
@pytest.mark.parametrize('role',['bridge','caption_text'])
@pytest.mark.parametrize('mnt,gas,checkpoint',[(1,1,1),(2,3,4)])
def test_frozen_equipped_caption_continuation(tmp_path,monkeypatch,profile,role,mnt,gas,checkpoint,*,packed=False):
    monkeypatch.setattr(accumulation,'saved_components',lambda root:source(root,profile,packed=packed))
    original=accumulation.owner;owners=[]
    def owner(*args,**kwargs):
        trainer=original(*args,**kwargs);assert_linear_ownership(trainer)
        state={key:value.clone() for key,value in trainer.transformer.state_dict().items() if not key.startswith('text_embedder.')}
        owners.append((trainer,state));return trainer
    monkeypatch.setattr(accumulation,'owner',owner)
    accumulation.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,role,mnt,gas,checkpoint,
        extra={'full_finetune_dequantize_int8_base':packed})
    assert len(owners)==2
    for trainer,state in owners:
        assert_caption_learned(trainer)
        assert all(torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in state.items())
        recipe=trainer.arch.training_runtime_recipe(trainer) or {}
        if profile=='parent':assert 'frozen_caption_relora' not in recipe
        else:
            assert recipe['frozen_caption_relora']['format']=='frozen-caption-relora-v1'
            assert recipe['frozen_caption_relora']['scope']==dict(train_unet=False,train_adapter=True)
        ids={id(parameter) for group in trainer.optimizer.param_groups for parameter in group['params']}
        assert not ids.intersection(id(parameter) for name,parameter in trainer.transformer.named_parameters() if not name.startswith('text_embedder.'))


@pytest.mark.parametrize('profile',['gated','hybrid','parent_hybrid'])
@pytest.mark.parametrize('role',['bridge','caption_text'])
@pytest.mark.parametrize('mnt,gas,checkpoint',[(1,1,1),(2,3,4)])
def test_packed_frozen_equipped_caption_continuation(tmp_path,monkeypatch,profile,role,mnt,gas,checkpoint):
    test_frozen_equipped_caption_continuation(tmp_path,monkeypatch,profile,role,mnt,gas,checkpoint,packed=True)


@pytest.mark.parametrize('profile',PROFILES)
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('role',['bridge','caption_text'])
def test_frozen_caption_cumulative_inference_and_windows(tmp_path,profile,packed,role):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    source(tmp_path,profile,packed=packed)
    trainer=accumulation.owner(tmp_path,tmp_path/'run',role,gas=1,every=2,extra={'full_finetune_dequantize_int8_base':packed})
    assert_linear_ownership(trainer)
    train(trainer,dataset(tmp_path),num_epochs=4,total_steps=5,save_every_n_steps=5,text_encoding_mode=trainer.config['text_encoding_mode'])
    assert_caption_learned(trainer)
    path=next(trainer.output_dir.glob('*step_000005.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        metadata=handle.metadata();keys=list(handle.keys())
    assert not any(key.startswith(('rewiring_modules.','moss_unet_gates.')) for key in keys)
    assert 'sushi.rewiring.full_module' not in metadata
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
        for strength in (0.,1.,-.5):
            load_session(session,[dict(path=str(path),strength=strength,step_range=[500,1000])],parts['transformer'],components[0],[components[1]])
            session.set_step(0,4);torch.testing.assert_close(run(parts['transformer'],parts['text_encoder'],parts['tokenizer']),baseline,atol=0,rtol=0)
            session.set_step(3,4);actual=run(parts['transformer'],parts['text_encoder'],parts['tokenizer'])
            if strength==1.:torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
            elif strength==0.:torch.testing.assert_close(actual,baseline,atol=0,rtol=0)
            else:assert not torch.equal(actual,baseline)
            session.unload(components)
            torch.testing.assert_close(run(parts['transformer'],parts['text_encoder'],parts['tokenizer']),baseline,atol=0,rtol=0)
            for name,state in frozen.items():
                assert state.keys()==parts[name].state_dict().keys()
                assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in state.items())
    finally:session.release()


@pytest.mark.parametrize('damage',['body','gates','hybrid','tokenizer','recipe'])
def test_premerge_pending_caption_resume_binds_frozen_sources(tmp_path,monkeypatch,damage):
    profile='hybrid' if damage=='hybrid' else 'gated'
    source(tmp_path,profile)
    trainer=accumulation.owner(tmp_path,tmp_path/'baseline'/'run','bridge',gas=3,every=2)
    data=dataset(tmp_path);options=dict(total_steps=3,gradient_accumulation_steps=3,save_every_n_steps=1)
    train(trainer,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in trainer.output_dir.glob('*step_000001*'):shutil.copy2(file,destination/file.name)
    if damage in ('body','gates','hybrid'):
        path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        values={key:value.clone() for key,value in load_file(str(path)).items()}
        prefix={'body':'layers.','gates':'rewiring_preservation.','hybrid':'rewiring_modules.'}[damage]
        key=next(key for key,value in values.items() if key.startswith(prefix) and value.is_floating_point())
        values[key].add_(.01);save_file(values,str(path),metadata=metadata)
    elif damage=='tokenizer':
        path=tmp_path/'shared'/'tokenizer'/'tokenizer_config.json';value=json.loads(path.read_text(encoding='utf-8'))
        value['chat_template']='user user {{ messages[0]["content"] }} assistant';path.write_text(json.dumps(value),encoding='utf-8')
    else:
        from core.training.checkpoint_runtime import RUNTIME_KEY
        path=next(destination.glob('*_optimizer.pt'));value=torch.load(path,map_location='cpu',weights_only=False)
        value[RUNTIME_KEY]['recipe'].pop('frozen_caption_relora');torch.save(value,path)
    from core.training.ops import moss_image_ops
    def forbidden(*args,**kwargs):raise AssertionError('changed sources must refuse before training')
    monkeypatch.setattr(moss_image_ops,'train_step',forbidden)
    with pytest.raises(ValueError):
        resumed=accumulation.owner(tmp_path,destination,'bridge',gas=3,every=2,resume='latest')
        train(resumed,data,'latest',**dict(options,total_steps=6))


@pytest.mark.parametrize('profile',['gated','hybrid','parent_hybrid'])
@pytest.mark.parametrize('text',[False,True])
def test_public_frozen_caption_relora_scope(tmp_path,monkeypatch,profile,text):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'equipped';source(root,profile,packed=True)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'relora',model_path_override=str(root/'base'),
        extra_training_options=dict(train_unet=False,train_adapter=True,train_text_encoder=text,
            full_finetune_dequantize_int8_base=True,gradient_accumulation_steps=3,multi_noise_timesteps=2))


@pytest.mark.parametrize('profile',['hybrid_cpu','hybrid_recompute'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('role',['bridge','caption_text'])
def test_frozen_caption_cpu_and_recomputed_skip_continuation(tmp_path,monkeypatch,profile,packed,role):
    test_frozen_equipped_caption_continuation(tmp_path,monkeypatch,profile,role,2,3,4,packed=packed)


@pytest.mark.parametrize('profile',['hybrid_cpu','hybrid_recompute'])
@pytest.mark.parametrize('packed',[False,True])
def test_frozen_caption_cpu_and_recomputed_skip_inference(tmp_path,profile,packed):
    test_frozen_caption_cumulative_inference_and_windows(tmp_path,profile,packed,'bridge')


@pytest.mark.parametrize('profile',['gated','hybrid','parent_hybrid','hybrid_recompute'])
@pytest.mark.parametrize('packed',[False,True])
def test_frozen_caption_gradient_matches_dense_parameter_oracle(tmp_path,profile,packed):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import iter_targets,flatten_to_key
    from core.models.common.convrot_int8_linear import materialize_convrot_linears
    from core.models.moss_image.full_text import align_cpu_storage
    from core.models.moss_image.attention import install_attention
    source(tmp_path,profile,packed=packed)
    trainer=accumulation.owner(tmp_path,tmp_path/'run','bridge',gas=1,
        extra={'full_finetune_dequantize_int8_base':packed,'gradient_checkpointing':False})
    model=trainer.transformer.train();align_cpu_storage(model)
    with torch.no_grad():
        for layer in trainer.lora_layers.values():layer.lora_up.weight.normal_(std=.02)
    reference=load_components(tmp_path/'base',torch_dtype=torch.float32)['transformer']
    materialize_convrot_linears(reference,torch.float32);align_cpu_storage(reference)
    reference.requires_grad_(False).train();install_attention(reference,'native',training=True)
    overrides={};factors={}
    for path,parent,slot,layer in iter_targets(reference):
        if not path.startswith('text_embedder.'):continue
        name=flatten_to_key(path);live=trainer.lora_layers[name]
        down=live.lora_down.weight.detach().clone().requires_grad_();up=live.lora_up.weight.detach().clone().requires_grad_()
        overrides[path+'.weight']=layer.weight.detach()+up@down*live.scale
        factors[name]=(down,up)
    image=torch.randn(2,8,4,4);time=torch.tensor([200.,600.]);text=torch.randn(2,5,256)
    mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    actual=model(image,time,text,mask).sample
    expected=torch.func.functional_call(reference,overrides,(image,time,text,mask)).sample
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=1e-5)
    actual.square().sum().backward();expected.square().sum().backward()
    for name,(down,up) in factors.items():
        live=trainer.lora_layers[name]
        assert live.lora_up.weight.grad is not None and live.lora_up.weight.grad.abs().sum()>0
        torch.testing.assert_close(live.lora_down.weight.grad,down.grad,atol=1e-5,rtol=1e-4,msg=name+'.down')
        torch.testing.assert_close(live.lora_up.weight.grad,up.grad,atol=1e-5,rtol=1e-4,msg=name+'.up')
    assert all(parameter.grad is None for name,parameter in model.named_parameters() if not name.startswith('text_embedder.'))

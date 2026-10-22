"""Global summaries survive ReLoRA factor resets and exact continuation."""
from copy import deepcopy
from types import SimpleNamespace
import json
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file,load_file
from core.models.moss_image.partition_global import NAME,KEY,PAYLOAD_KEY,configure_training,metadata_for,identity
from moss_image_partition_global_test import OPTIONS
import moss_image_relora_accumulation_test as shared
from moss_image_control_training_test import dataset,train


def source(root,*,packed=False,existing=False):
    from moss_image_frozen_caption_relora_test import source as native
    native(root,'native',packed=packed)
    if not existing:return
    from core.models.moss_image.model import load_transformer
    model=load_transformer(root/'base',dtype=torch.float32)
    configure_training(SimpleNamespace(transformer=model,config=OPTIONS))
    with torch.no_grad():getattr(model,NAME).out.weight.normal_(std=.1)
    path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(path),metadata=dict(metadata,**metadata_for(model)))


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('existing',[False,True])
@pytest.mark.parametrize('role',['dit','joint'])
@pytest.mark.parametrize('mnt,gas,checkpoint',[(1,1,1),(2,3,4)])
def test_global_summary_merge_state_and_continuation(tmp_path,monkeypatch,packed,existing,role,mnt,gas,checkpoint,*,strategy='full_reset',unit='steps'):
    monkeypatch.setattr(shared,'saved_components',lambda root:source(root,packed=packed,existing=existing))
    original=shared.owner;owners=[];cycles=[]
    def owner(*args,**kwargs):
        options=dict(OPTIONS,full_finetune_dequantize_int8_base=packed)
        options.update(kwargs.pop('extra',{}) or {})
        trainer=original(*args,extra=options,**kwargs);owners.append(trainer)
        module=getattr(trainer.transformer,NAME);perform=trainer.perform_merge_reinit_cycle
        def merge(step,epoch):
            values=deepcopy(module.state_dict());states=deepcopy([trainer.optimizer.state.get(p,{}) for p in module.parameters()])
            perform(step,epoch);cycles.append(step)
            assert all(torch.equal(value,module.state_dict()[key]) for key,value in values.items())
            for p,state in zip(module.parameters(),states):
                actual=trainer.optimizer.state.get(p,{})
                assert actual.keys()==state.keys()
                for key,value in state.items():
                    if torch.is_tensor(value):assert torch.equal(value,actual[key])
                    else:assert value==actual[key]
        trainer.perform_merge_reinit_cycle=merge
        return trainer
    monkeypatch.setattr(shared,'owner',owner)
    shared.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,role,mnt,gas,checkpoint,
        unit=unit,extra=dict(optimizer_reset_strategy=strategy))
    assert cycles and len(owners)==2
    for trainer in owners:
        assert NAME not in trainer._moss_relora_history[0]
        record=trainer.arch.training_runtime_recipe(trainer)['structural_relora']
        assert record['topology'] is None and record['global_summary']['source']==trainer.transformer._moss_global_source_identity
        path=next(trainer.output_dir.glob('*step_000012.safetensors'))
        tensors=load_file(str(path))
        for key,value in getattr(trainer.transformer,NAME).state_dict().items():assert torch.equal(value,tensors[NAME+'.'+key])
        from core.models.moss_image.relora import resume_path
        with safe_open(str(resume_path(path)),framework='pt',device='cpu') as handle:
            assert not any(key.startswith(NAME+'.') for key in handle.keys())


@pytest.mark.parametrize('strategy',['magnitude_pruning','random_pruning'])
def test_other_reset_policies_preserve_summary_state(tmp_path,monkeypatch,strategy):
    test_global_summary_merge_state_and_continuation(tmp_path,monkeypatch,False,True,'joint',2,3,4,strategy=strategy)


def test_epoch_merges_preserve_summary_state(tmp_path,monkeypatch):
    test_global_summary_merge_state_and_continuation(tmp_path,monkeypatch,True,False,'joint',2,3,4,unit='epochs')


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('existing',[False,True])
def test_cumulative_generation_with_global_payload(tmp_path,packed,existing):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    source(tmp_path,packed=packed,existing=existing)
    trainer=shared.owner(tmp_path,tmp_path/'run','joint',gas=1,extra=dict(OPTIONS,full_finetune_dequantize_int8_base=packed))
    train(trainer,dataset(tmp_path),num_epochs=4,total_steps=5,save_every_n_steps=5,text_encoding_mode='onthefly_gpu')
    path=next(trainer.output_dir.glob('*step_000005.safetensors'))
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    for name in ('transformer','text_encoder'):parts[name].eval();getattr(trainer,name).eval()
    before={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    image=torch.ones(2,8,4,4);time=torch.tensor([200.,600.])
    def run(model,encoder,tokenizer):
        with torch.no_grad():
            text,mask=encode_prompts(encoder,tokenizer,['a cat',''],device='cpu',max_sequence_length=32)
            return model(image,time,text,mask).sample
    baseline=run(parts['transformer'],parts['text_encoder'],parts['tokenizer'])
    expected=run(trainer.transformer,trainer.text_encoder,trainer.tokenizer)
    session=make_session(lambda value:value,lambda *args:None)
    components=[component(parts['transformer']),text_component(parts['text_encoder'])]
    load_session(session,[dict(path=str(path),strength=1.)],parts['transformer'],components[0],[components[1]])
    torch.testing.assert_close(run(parts['transformer'],parts['text_encoder'],parts['tokenizer']),expected,atol=1e-5,rtol=1e-5)
    session.unload(components)
    torch.testing.assert_close(run(parts['transformer'],parts['text_encoder'],parts['tokenizer']),baseline,atol=0,rtol=0)
    assert not hasattr(parts['transformer'],'_moss_global_generation')
    for name,state in before.items():assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in state.items())


def test_public_relora_summary_create_edit_yaml(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'relora',extra_training_options=OPTIONS)


@pytest.mark.parametrize('damage',['source','dtype','missing','companion_recipe','companion_missing'])
def test_bad_relora_summary_resume_refuses_before_mutation(tmp_path,damage):
    from core.models.moss_image.relora import resume_path
    source(tmp_path,existing=True)
    trainer=shared.owner(tmp_path,tmp_path/'run','dit',gas=1,extra=OPTIONS)
    train(trainer,dataset(tmp_path),num_epochs=4,total_steps=5,save_every_n_steps=5)
    path=next(trainer.output_dir.glob('*step_000005.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=dict(handle.metadata())
    values=load_file(str(path));companion=resume_path(path)
    if damage=='source':metadata[PAYLOAD_KEY]=json.dumps(dict(format='moss-global-payload-v1',source='0'*64))
    elif damage=='dtype':values[NAME+'.out.weight']=values[NAME+'.out.weight'].bfloat16()
    elif damage=='missing':values.pop(NAME+'.out.weight')
    elif damage=='companion_missing':companion.unlink()
    else:
        with safe_open(str(companion),framework='pt',device='cpu') as handle:record=dict(handle.metadata())
        saved=load_file(str(companion));recipe=json.loads(record['recipe'])
        recipe['structural']['global_summary']['source']='none';record['recipe']=json.dumps(recipe,sort_keys=True)
        save_file(saved,str(companion),metadata=record)
    if damage in ('source','dtype','missing'):save_file(values,str(path),metadata=metadata)
    before=deepcopy(trainer.transformer.state_dict())
    with pytest.raises(ValueError):trainer.load_checkpoint(str(path))
    for key,value in before.items():assert torch.equal(value,trainer.transformer.state_dict()[key])

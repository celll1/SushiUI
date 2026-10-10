"""Real Iris dataset-policy continuation verifies exposure ledgers and optimizer carry."""
from collections import Counter
import json
import shutil
from types import SimpleNamespace

from PIL import Image
import pytest
import torch
from iris_3b_full_trainer_test import setup,cpu_threads


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('policy,change',[
    ('strict','selection'),('rebase_remaining','selection'),
    ('rebase_remaining','caption'),('existing','selection'),('existing','epoch_target')])
def test_actual_iris_changed_datasets_resume(tmp_path,monkeypatch,method,policy,change):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.ops import iris_3b_ops
    from core.training.resume_batch_plan import load_plan
    initial,_,root=setup(tmp_path,monkeypatch,'cpu_prefetch');initial.cleanup()
    palette={}
    def dataset(name,count,offset):
        items=[]
        for index in range(count):
            path=tmp_path/f'{name}_{index}.png'
            red=offset+index*20
            Image.new('RGB',(32,32),(red,60,40)).save(path)
            palette[str(path)]=red
            items.append(dict(image_path=str(path),caption='red fox',raw_caption='red fox',
                width=32,height=32,is_tags_format=True,
                tag_data=[dict(tag='red_fox',category='Character')]))
        return SimpleNamespace(unique_id=name,dataset_root=tmp_path,items=items,
                               reload_for_epoch=lambda **kw:None)
    a,b,c=dataset('a',2,40),dataset('b',2,100),dataset('c',1,180)
    concept=dict(enabled=True,min_items_per_concept=1,focus_batches=1,
                 local_swap_window=0,batch_multiplier=2)
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    def trainer(folder,resume=None):
        return cls(model_path=str(root),output_dir=str(folder),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',mixed_precision=False,attention_backend='native',
            train_config=dict(seed=17,text_encoding_mode='cpu_prefetch',concept_batch_order=concept),
            resume_from_checkpoint=resume)
    options=dict(num_epochs=1,batch_size=1,multi_noise_timesteps=1,
        save_every_n_steps=1,sample_every_n_steps=0,max_step_saves_to_keep=10,
        max_optimizer_saves_to_keep=10,enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode='onthefly_gpu',text_encoding_mode='cpu_prefetch',
        concept_batch_order=concept,resume_dataset_change_policy=policy)
    baseline=trainer(tmp_path/'baseline/run')
    try:
        baseline.train([a,b],total_steps=2,**options)
        source_state=json.loads((baseline.output_dir/'run_step_000002_state.json').read_text())
        assert source_state['batch_idx']==2 and source_state['global_step']==2
        before={key:value.clone() for key,value in baseline.transformer.state_dict().items()}
        optimizer_before={key:{name:value.clone() if torch.is_tensor(value) else value
            for name,value in state.items()} for key,state in baseline.optimizer.state_dict()['state'].items()}
        source_plan=load_plan(baseline.output_dir,source_state['resume_batch_plan']) if policy=='rebase_remaining' else None
        destination=tmp_path/'resumed/run';destination.mkdir(parents=True)
        for path in [*baseline.output_dir.glob('run_step_000002*'),
                     *baseline.output_dir.glob('run_epoch_*batch_plan*.json.gz')]:
            shutil.copy2(path,destination/path.name)
        if change=='caption':
            a.items[0]=dict(a.items[0],caption='blue bird',raw_caption='blue bird',
                           tag_data=[dict(tag='blue_bird',category='Character')])
            selected=[a,b]
        else:selected=[a,c]
        resumed=trainer(destination,'latest')
        seen=[]
        original=iris_3b_ops.train_step
        def record(owner,ctx):
            if not seen:
                for key,value in before.items():assert torch.equal(value,owner.transformer.state_dict()[key]),key
                restored=owner.optimizer.state_dict()['state']
                assert restored.keys()==optimizer_before.keys()
                for key,state in optimizer_before.items():
                    for name,value in state.items():
                        if torch.is_tensor(value):assert torch.equal(value,restored[key][name]),name
                        else:assert value==restored[key][name]
            seen.append(round(float((ctx.latents[0,0].mean()+1)*127.5)))
            return original(owner,ctx)
        monkeypatch.setattr(iris_3b_ops,'train_step',record)
        try:
            if policy=='strict' or change=='caption':
                message='Cannot strictly resume' if policy=='strict' else 'changed internally'
                with pytest.raises(ValueError,match=message):
                    resumed.train(selected,total_steps=6,resume_from_checkpoint='latest',**options)
                assert not seen
                assert not (destination/'run_step_000003.safetensors').exists()
            else:
                resumed.train(selected,total_steps=8 if policy=='existing' and change=='selection' else None,
                    resume_from_checkpoint='latest',**options)
                checkpoints=sorted(destination.glob('run_step_*_state.json'))
                final=json.loads(checkpoints[-1].read_text())
                assert final['global_step']==2+len(seen)
                assert {float(state['step']) for state in resumed.optimizer.state.values()}=={float(2+len(seen))}
                if policy=='rebase_remaining':
                    revised=load_plan(destination,final['resume_batch_plan'])
                    assert revised['selected']==['a','c']
                    assert revised['batches'][:2]==source_plan['batches'][:2]
                    expected=[entry for batch in source_plan['batches'][2:] for entry in batch if entry[0]=='a']
                    remaining=[entry for batch in revised['batches'][2:] for entry in batch]
                    old_ids={(entry[0],entry[1],entry[6]['id']) for batch in source_plan['batches'][:2] for entry in batch}
                    assert not old_ids.intersection((entry[0],entry[1],entry[6]['id']) for entry in remaining)
                    assert Counter(palette[entry[1]] for entry in remaining)==Counter(seen)
                    assert Counter(entry[1] for entry in remaining if entry[0]=='a')==Counter(entry[1] for entry in expected)
                    assert sum(entry[0]=='c' for entry in remaining)==2
                    assert all(entry[0]!='b' for entry in remaining)
                else:
                    assert resumed._resume_structure_changed
                    if change=='selection':
                        assert Counter(seen)==Counter({40:2,60:2,180:2})
                        assert final['global_step']==8 and final['batch_idx']==6
                    else:
                        assert len(seen)==4 and final['global_step']==6 and final['batch_idx']==4
                        assert set(seen)<={40,60,180} and max(Counter(seen).values())<=2
                    assert final['epoch']==0
                    assert final['resume_batch_plan'] is None
        finally:resumed.cleanup()
    finally:baseline.cleanup()


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('policy',['existing','strict','rebase_remaining'])
def test_iris_dataset_policy_api_yaml_edit_roundtrip(tmp_path,method,policy):
    import yaml
    from iris_3b_native_test import fixture_model
    from core.models.iris_3b.loader import save_model
    from api.routes import TrainingRunCreateRequest,_check_adapter_params,_extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _prepare_training_process_config
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'iris.safetensors')
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,
        resume_from_checkpoint='latest',resume_dataset_change_policy=policy,total_steps=8,
        text_encoding_mode='cpu_prefetch',concept_batch_order=dict(enabled=True,
            min_items_per_concept=1,batch_multiplier=2,batch_multiplier_mode='uniform_int',
            batch_multiplier_min=2,batch_multiplier_max=3))
    _check_adapter_params(request)
    gen=TrainingConfigGenerator()
    generate=gen.generate_lora_config if method=='lora' else gen.generate_full_finetune_config
    payload=yaml.safe_load(generate(request.model_dump(),run_name='resume',base_model_path=str(root),
        output_dir=str(tmp_path/'out'),dataset_configs=[dict(dataset_id=1,path=str(tmp_path))]))
    process=payload['config']['process'][0]
    _prepare_training_process_config(payload,str(root))
    restored=_extract_request_params_from_yaml(process,job=method)
    for key,value in dict(resume_from_checkpoint='latest',resume_dataset_change_policy=policy,
                         concept_batch_order=request.concept_batch_order.model_dump()).items():
        assert process['train'][key]==restored[key]==value
    with pytest.raises(ValueError):
        TrainingRunCreateRequest(base_model_path=str(root),resume_dataset_change_policy='discard_history')

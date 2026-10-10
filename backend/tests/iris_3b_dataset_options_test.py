"""Iris physical multi-dataset snapshots and dormant VAE swap intervals."""
import asyncio
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
import yaml
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from iris_3b_full_trainer_test import setup,cpu_threads


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('mode',['swap_onthefly','pre_encoded_cache'])
def test_saved_swap_intervals_do_not_change_rgb_training(tmp_path,monkeypatch,method,mode):
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    cls=LoRATrainer if method=='lora' else FullParameterTrainer
    generate=getattr(TrainingConfigGenerator,'generate_'+method+'_config')
    final=[]
    for interval in [1,7,256]:
        request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,
            total_steps=2,latent_encoding_mode=mode,latent_encoding_swap_interval=interval)
        train=yaml.safe_load(generate(request.model_dump(),run_name='rgb',base_model_path=str(root),
            output_dir=str(tmp_path)))['config']['process'][0]['train']
        assert train['latent_encoding_swap_interval']==interval
        torch.manual_seed(42)
        owner=cls(model_path=str(root),output_dir=str(tmp_path/f'interval_{interval}'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
            train_config=dict(seed=17,text_encoding_mode='pre_encoded_cache'))
        def forbidden(*a,**kw):pytest.fail('native RGB entered a latent disk cache')
        monkeypatch.setattr(owner,'_setup_latent_caches',forbidden)
        before=deepcopy(owner.transformer.state_dict())
        try:
            owner.train([data],num_epochs=1,total_steps=2,batch_size=1,multi_noise_timesteps=2,
                save_every_n_steps=2,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
                text_encoding_mode='pre_encoded_cache',latent_encoding_mode=mode,
                latent_encoding_swap_interval=train['latent_encoding_swap_interval'])
            assert owner._latent_encoding_mode=='onthefly_gpu' and owner.vae is None
            assert any(not torch.equal(value,owner.transformer.state_dict()[name]) for name,value in before.items())
            assert list(owner.output_dir.glob('*step_000002.safetensors'))
            final.append(deepcopy(owner.transformer.state_dict()))
        finally:owner.cleanup()
    for state in final[1:]:
        assert state.keys()==final[0].keys()
        for name,value in state.items():torch.testing.assert_close(value,final[0][name],rtol=0,atol=0)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_two_physical_dataset_configs_reach_iris_batches(tmp_path,monkeypatch,method):
    from api.routes import TrainingRunCreateRequest
    from database.models import Dataset,DatasetBase
    from core.datasets import scanning
    from core.training.dataset_drift import rescan_dataset_inline
    from core.training.dataset_params import resolve_dataset_configs_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import get_dataset_items_cached
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.ops import iris_3b_ops
    initial,_,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    monkeypatch.setattr(scanning,'create_thumbnail',lambda *a,**kw:None)
    engine=create_engine(f"sqlite:///{tmp_path/'datasets.db'}");DatasetBase.metadata.create_all(engine)
    with Session(engine) as db:
        sources=[];rows=[]
        for name,red,caption in [('fox',60,'red fox'),('bird',180,'blue bird')]:
            folder=tmp_path/name;folder.mkdir()
            Image.new('RGB',(32,32),(red,80,100)).save(folder/'image.png')
            (folder/'image.txt').write_text(caption,encoding='utf-8')
            row=Dataset(name=name,path=str(folder));db.add(row);db.commit()
            asyncio.run(rescan_dataset_inline(row.id,db));rows.append(row)
            sources.append(dict(dataset_id=row.id,path=str(folder),caption_types=[],filters={}))
        request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,
            total_steps=2,dataset_configs=sources)
        generate=getattr(TrainingConfigGenerator,'generate_'+method+'_config')
        config=generate(request.model_dump(),run_name='datasets',base_model_path=str(root),
            output_dir=str(tmp_path),dataset_configs=sources)
        restored=resolve_dataset_configs_from_yaml(config,db)
        assert [x['dataset_id'] for x in restored]==[row.id for row in rows]
        datasets=[]
        for source,row in zip(restored,rows):
            items=get_dataset_items_cached(db,row.id,tmp_path/'snapshots',caption_types=source['caption_types'],force_reload=True)
            assert len(items)==1 and items[0]['raw_caption']==('red fox' if row.name=='fox' else 'blue bird')
            for item in items:item['dataset_unique_id']=row.unique_id
            datasets.append(SimpleNamespace(unique_id=row.unique_id,items=items,dataset_root=tmp_path/row.name,
                reload_for_epoch=lambda **kw:None))
        assert datasets[0].unique_id!=datasets[1].unique_id
        cls=LoRATrainer if method=='lora' else FullParameterTrainer
        owner=cls(model_path=str(root),output_dir=str(tmp_path/'multi'),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',mixed_precision=False,attention_backend='native',
            train_config=dict(seed=17,text_encoding_mode='pre_encoded_cache'))
        seen=[];original=iris_3b_ops.train_step
        def record(trainer,ctx):
            seen.extend(ctx.latents[:,0].mean(dim=(1,2)).detach().tolist())
            return original(trainer,ctx)
        monkeypatch.setattr(iris_3b_ops,'train_step',record)
        before=deepcopy(owner.transformer.state_dict())
        try:
            owner.train(datasets,num_epochs=1,total_steps=2,batch_size=1,multi_noise_timesteps=1,
                save_every_n_steps=2,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
                text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu')
            assert sorted(seen)==pytest.approx(sorted([60/127.5-1,180/127.5-1]),abs=1e-6)
            assert any(not torch.equal(value,owner.transformer.state_dict()[name]) for name,value in before.items())
            assert list(owner.output_dir.glob('*step_000002.safetensors'))
        finally:owner.cleanup()
    engine.dispose()
    assert not torch.cuda.is_initialized()

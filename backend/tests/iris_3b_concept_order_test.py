"""Occurrence-aware Iris restart inputs are exact; full CPU weights are near-equal."""
import json
import shutil
from PIL import Image
import pytest
import torch
from iris_3b_full_trainer_test import setup,cpu_threads


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('mode,randomized,policy,gas',[('swap_onthefly',False,'strict',2),
    ('cpu_prefetch',True,'strict',2),('cpu_prefetch',True,'rebase_remaining',2),
    ('cpu_prefetch',True,'rebase_remaining',3)])
def test_real_iris_concept_multiplier_resume_matches_continuous(tmp_path,monkeypatch,method,mode,randomized,policy,gas,*,concept_options=None):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial,data,root=setup(tmp_path,monkeypatch,mode);initial.cleanup()
    caption=dict(shuffle_tokens=True,shuffle_per_epoch=True,normalize_tags=False)
    data.caption_config=caption
    data.items=[]
    for index in range(4):
        path=tmp_path/f'item_{index}.png'
        Image.new('RGB',(32,32),(80+index*20,60,40)).save(path)
        data.items.append(dict(image_path=str(path),caption='red fox, snow, mountain',
            raw_caption='red fox, snow, mountain',width=32,height=32,is_tags_format=True,
            _caption_processing_config=caption,tag_data=[dict(tag='red_fox',category='Character'),
                dict(tag='snow',category='General'),dict(tag='mountain',category='General')]))
    concept=dict(enabled=True,min_items_per_concept=1,focus_batches=2,local_swap_window=0,
        batch_multiplier=2,batch_multiplier_mode='uniform_int' if randomized else 'fixed',
        batch_multiplier_min=2,batch_multiplier_max=3)
    concept.update(concept_options or {})
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    cfg=dict(seed=17,text_encoding_mode=mode,concept_batch_order=concept,cfg_uncond_drop_rate=.5,cfg_uncond_drop_per_mnt=False)
    def trainer(folder,resume=None):
        return cls(model_path=str(root),output_dir=str(folder),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',mixed_precision=False,attention_backend='native',
            train_config=cfg.copy(),resume_from_checkpoint=resume)
    def train(owner,resume=None):
        owner.train([data],num_epochs=2,total_steps=6 if gas==3 else 4,batch_size=2,multi_noise_timesteps=2,
            gradient_accumulation_steps=gas,save_every_n_steps=1,sample_every_n_steps=0,
            max_step_saves_to_keep=5,max_optimizer_saves_to_keep=5,enable_bucketing=False,
            base_resolutions=[32],latent_encoding_mode='onthefly_gpu',text_encoding_mode=mode,
            text_encoding_swap_interval=2,concept_batch_order=concept,
            resume_dataset_change_policy=policy,resume_from_checkpoint=resume)
    baseline=trainer(tmp_path/'continuous/run')
    rows=[]
    outputs=[]
    def trace(module,args,kwargs):
        rows.append(tuple(x.detach().clone() for x in args[:3])+(kwargs['y_mask'].detach().clone(),))
    hook=baseline.transformer.register_forward_pre_hook(trace,with_kwargs=True)
    oh=baseline.transformer.register_forward_hook(lambda m,a,o:outputs.append(o.x.detach().clone()))
    try:
        train(baseline)
        expected=rows.copy()
        expected_outputs=outputs.copy()
        state=json.loads((baseline.output_dir/'run_step_000002_state.json').read_text())
        assert state['concept_batch_plan']['version']==2
        assert state['concept_batch_plan']['multiplier_samples']>0
        if gas==3:
            assert state['occurrence_gradients']['parameter_count']>0
            assert state['occurrence_gradients']['gas']==3
            assert (baseline.output_dir/state['occurrence_gradients']['file']).is_file()
        if policy=='rebase_remaining':assert state['resume_batch_plan']['version']==2
        else:assert state['resume_batch_plan'] is None
        destination=tmp_path/'resumed/run';destination.mkdir(parents=True)
        for path in [*baseline.output_dir.glob('run_step_000002*'),
                     *baseline.output_dir.glob('run_epoch_*batch_plan*.json.gz')]:
            shutil.copy2(path,destination/path.name)
        rows.clear();outputs.clear()
        resumed=trainer(destination,'latest')
        if method=='full_finetune':
            from core.models.iris_3b.loader import load_model
            saved=load_model(destination/'run_step_000002.safetensors',dtype=torch.float32)[0].state_dict()
            for key,value in resumed.transformer.state_dict().items():
                assert torch.equal(value,saved[key]),'initial '+key
        pending=(torch.load(destination/state['occurrence_gradients']['file'],weights_only=True)
                 if gas==3 else None)
        def resumed_trace(module,args,kwargs):
            if not rows and pending is not None:
                from core.training.occurrence_checkpoint import named_parameters
                from core.training.base_trainer import all_optimizers
                for name,parameter in named_parameters(resumed,all_optimizers(resumed)).items():
                    gradient=pending['gradients'].get(name)
                    if gradient is None:assert parameter.grad is None,name
                    else:assert torch.equal(parameter.grad,gradient),name
            trace(module,args,kwargs)
        restored_hook=resumed.transformer.register_forward_pre_hook(resumed_trace,with_kwargs=True)
        roh=resumed.transformer.register_forward_hook(lambda m,a,o:outputs.append(o.x.detach().clone()))
        try:
            train(resumed,'latest')
            assert len(rows)==len(expected)-2
            for wanted,actual in zip(expected[2:],rows):
                for a,b in zip(wanted,actual):torch.testing.assert_close(a,b,rtol=0,atol=0)
            assert len(outputs)==len(expected_outputs)-2
            for wanted,actual_output in zip(expected_outputs[2:],outputs):
                torch.testing.assert_close(wanted,actual_output,rtol=1e-6,atol=1e-7)
            actual=resumed.transformer.state_dict()
            for key,value in baseline.transformer.state_dict().items():
                if method=='lora':assert torch.equal(value,actual[key]),key
                else:torch.testing.assert_close(value,actual[key],rtol=1e-7,atol=3e-8 if gas==3 else 2e-8,msg=key)
            assert {float(s['step']) for s in resumed.optimizer.state.values()}=={2.}
        finally:
            restored_hook.remove();roh.remove();resumed.cleanup()
    finally:
        hook.remove();oh.remove();baseline.cleanup()


@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_iris_runner_preflights_components_and_concept_cache(tmp_path,method):
    import yaml
    from iris_3b_native_test import fixture_model
    from core.models.iris_3b.loader import save_model
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _prepare_training_process_config
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'iris.safetensors')
    generator=TrainingConfigGenerator()
    generate=generator.generate_lora_config if method=='lora' else generator.generate_full_finetune_config
    config=yaml.safe_load(generate(dict(total_steps=1),run_name='concept',base_model_path=str(root),
        output_dir=str(tmp_path/'out'),dataset_configs=[dict(dataset_id=1,path=str(tmp_path))]))
    train=config['config']['process'][0]['train']
    assert train['train_text_encoder'] is False
    train['train_image_encoder']=True
    with pytest.raises(ValueError,match='Iris train_image_encoder integration is pending'):
        _prepare_training_process_config(config,str(root))
    train['train_image_encoder']=False
    train['concept_batch_order']=dict(enabled=True,batch_multiplier=2)
    train['text_encoding_mode']='pre_encoded_cache'
    with pytest.raises(ValueError,match='per-exposure text encoding'):
        _prepare_training_process_config(config,str(root))

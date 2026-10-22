"""Public reference ReLoRA merges, complete bases and shared continuation."""
import json
import random

import pytest
import torch
from PIL import Image
from safetensors import safe_open

from iris_3b_full_vision_training_test import reference_package,cpu_threads
from core.training.relora_trainer import ReLoRATrainer
from core.models.iris_3b.loader import load_components
from core.models.iris_3b.lora import generation_adapters
from core.models.iris_3b.relora_artifacts import resolve_base
from core.models.iris_3b.reference_resume import STATE_KEY,capture
from core.models.iris_3b.reference_adapters import METADATA_KEY
from core.models.iris_3b.runtime import sample


def construct(root,output,mode='mixed',strategy='full_reset',resume=None,**options):
    return ReLoRATrainer(model_path=root,output_dir=str(output),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',lora_rank=4,lora_alpha=6,
        train_unet=mode!='text',train_text_encoder=mode!='transformer',text_encoder_1_lr=.0003,
        relora_merge_every=4,restart_warmup_steps=2,optimizer_reset_strategy=strategy,optimizer_pruning_ratio=.5,
        resume_from_checkpoint=resume,train_config=dict(seed=17,use_reference_images=True,
            train_vision_encoder=False,iris_reference_max_tokens=8,train_adapter=False,
            gradient_checkpointing=True,cfg_uncond_drop_rate=.25,cfg_uncond_drop_per_mnt=False,
            use_ema=True,ema_decay=.7)|options)


def train(owner,data,steps,stop_after=None):
    def progress(**values):
        if stop_after is not None and values.get("phase")=="training" and values.get("step",0)>=stop_after:
            (owner.output_dir/".stop_training").touch()
    owner.train([data],num_epochs=8,total_steps=steps,batch_size=2,optimizer_type='adamw',
        gradient_accumulation_steps=2,multi_noise_timesteps=2,save_every_n_steps=2,sample_every_n_steps=2,
        sample_prompts=[dict(positive='red fox',negative='blue dog',reference_image_paths=data.items[0]['reference_images'])],
        sample_width=32,sample_height=32,sample_steps=2,sample_guidance_scale=3.,sample_seed=17,
        enable_bucketing=False,base_resolutions=[32],text_encoding_mode='cpu_prefetch',
        latent_encoding_mode='onthefly_gpu',use_reference_images=True,train_vision_encoder=False,progress_callback=progress)


def prediction(model,cfg,encoder,images):
    positive=encoder.encode(['red fox'],[images]);negative=encoder.encode(['blue dog'])
    return positive.embeddings, sample(model,cfg,positive,negative,height=32,width=32,steps=2,cfg_scale=3.,seed=17,device="cpu",sampler="euler")


@pytest.mark.parametrize('bundle',[False,True])
@pytest.mark.parametrize('mode,strategy',[('transformer','full_reset'),('text','magnitude_pruning'),('mixed','random_pruning')])
def test_reference_relora_merge_generation_ema_and_latest(reference_package,tmp_path,monkeypatch,mode,strategy,bundle):
    root,data=reference_package
    if bundle:
        from core.models.iris_3b.loader import load_reference_training_components,save_model
        source=load_reference_training_components(root,dtype=torch.float32,max_reference_tokens=8)
        with torch.no_grad():next(source['text_encoder'].vision.parameters()).add_(.02)
        root=save_model(source['transformer'],source['config'],tmp_path/'learned-reference.safetensors',
                        reference_encoder=source['text_encoder'])
    expected=construct(root,tmp_path/'expected',mode,strategy)
    owner=resumed=None
    try:
        train(expected,data,8)
        rng=torch.get_rng_state().clone()
        owner=construct(root,tmp_path/'run',mode,strategy)
        vision={key:value.clone() for key,value in owner.iris_3b_encoder.vision.state_dict().items()}
        images=[]
        for path in data.items[0]['reference_images']:
            with Image.open(path) as image:images.append(image.convert('RGB'))
        snapshots={}
        save=owner.adapter.save_checkpoint
        def record(layers,step,epoch,path):
            result=save(layers,step,epoch,path)
            if step==4 and ("_premerge_" in str(path) or "_ema_" in str(path)):
                key="ema" if "_ema_" in str(path) else step
                with torch.no_grad():snapshots[key]=prediction(owner.transformer,owner.iris_3b_config,owner.iris_3b_encoder,images)
            return result
        monkeypatch.setattr(owner.adapter,'save_checkpoint',record)
        with pytest.raises(KeyboardInterrupt):train(owner,data,8,stop_after=4)
        assert owner.merge_count==1
        assert owner._text_encoding_mode=='onthefly_gpu'
        assert not owner.iris_3b_encoder.vision.training
        assert all(not p.requires_grad and p.grad is None for p in owner.iris_3b_encoder.vision.parameters())
        assert all(torch.equal(value,owner.iris_3b_encoder.vision.state_dict()[key]) for key,value in vision.items())
        checkpoint=owner.output_dir/'run_step_000004.safetensors'
        with safe_open(checkpoint,framework='pt') as handle:metadata=handle.metadata();assert METADATA_KEY in metadata
        assert json.loads(checkpoint.with_name('run_step_000004_state.json').read_text())[STATE_KEY]['method']=='relora'
        assert capture(owner)['reference_adapter']['vision_sha256']
        generation_checkpoint=owner.output_dir/'relora_premerge/run_step_000004_premerge_1.safetensors'
        with safe_open(generation_checkpoint,framework='pt') as handle:
            generation_metadata=handle.metadata()
            assert any(torch.count_nonzero(handle.get_tensor(key)) for key in handle.keys() if 'lora_up' in key)
        base=resolve_base(generation_checkpoint,generation_metadata)
        loaded=load_components(base,dtype=torch.float32,text_encoder_base_path=root)
        assert loaded['text_encoder'].decoder._iris_relora_base_sha256==loaded['transformer']._iris_relora_base_sha256
        assert all(torch.equal(value,loaded['text_encoder'].vision.state_dict()[key]) for key,value in vision.items())
        with torch.no_grad():
            target=snapshots[4]
            with generation_adapters(loaded['transformer'],[dict(path=str(generation_checkpoint),strength=1.)],
                    resolve_path=lambda path:path,decoder=loaded['text_encoder'].decoder,encoder=loaded['text_encoder']):
                actual=prediction(loaded['transformer'],loaded['config'],loaded['text_encoder'],images)
            for lhs,rhs in zip(actual,target):torch.testing.assert_close(lhs,rhs,rtol=2e-5,atol=2e-6)
        ema=owner.output_dir/'run_ema_step_000004.safetensors'
        with safe_open(ema,framework='pt') as handle:ema_metadata=handle.metadata()
        ema_loaded=load_components(resolve_base(ema,ema_metadata),dtype=torch.float32,text_encoder_base_path=root)
        assert hasattr(ema_loaded['text_encoder'],'vision')
        assert all(torch.equal(value,ema_loaded['text_encoder'].vision.state_dict()[key]) for key,value in vision.items())

        with torch.no_grad():
            with generation_adapters(ema_loaded['transformer'],[dict(path=str(ema),strength=1.)],
                    resolve_path=lambda path:path,decoder=ema_loaded['text_encoder'].decoder,encoder=ema_loaded['text_encoder']):
                ema_actual=prediction(ema_loaded['transformer'],ema_loaded['config'],ema_loaded['text_encoder'],images)
            for lhs,rhs in zip(ema_actual,snapshots['ema']):torch.testing.assert_close(lhs,rhs,rtol=2e-5,atol=2e-6)
        resumed=construct(root,tmp_path/'run',mode,strategy,resume='latest')
        train(resumed,data,8)
        assert resumed.merge_count==expected.merge_count==2
        assert torch.equal(rng,torch.get_rng_state())
        assert resumed._ema_step_counter==expected._ema_step_counter
        assert resumed.lr_scheduler.last_epoch==expected.lr_scheduler.last_epoch
        assert [group["lr"] for group in resumed.optimizer.param_groups]==[group["lr"] for group in expected.optimizer.param_groups]
        for lhs,rhs in [(resumed.transformer,expected.transformer),(resumed.text_encoder,expected.text_encoder)]:
            for key,value in rhs.state_dict().items():torch.testing.assert_close(lhs.state_dict()[key],value,rtol=2e-5,atol=1e-6)
        for name,value in expected.ema_shadow.items():torch.testing.assert_close(resumed.ema_shadow[name],value,rtol=2e-5,atol=1e-6)
        lhs,rhs=resumed.optimizer.state_dict()['state'],expected.optimizer.state_dict()['state']
        assert lhs.keys()==rhs.keys()
        for key,state in rhs.items():
            for name,value in state.items():
                if torch.is_tensor(value):torch.testing.assert_close(lhs[key][name],value,rtol=2e-5,atol=1e-6)
                else:assert lhs[key][name]==value
        assert list(owner.output_dir.rglob('step_*_sample_*.webp'))
    finally:
        for current in (resumed,owner,expected):
            if current is not None:current.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('tamper',['missing','method','budget','vision','layout'])
def test_reference_relora_state_refuses_before_restoration(reference_package,tmp_path,tamper):
    root,data=reference_package
    owner=construct(root,tmp_path/'run')
    resumed=None
    try:
        train(owner,data,2)
        resumed=construct(root,tmp_path/'run',resume='latest')
        path=owner.output_dir/'run_step_000002_state.json'
        saved=json.loads(path.read_text())
        if tamper=='missing':saved.pop(STATE_KEY)
        elif tamper=='method':saved[STATE_KEY]['method']='lora'
        elif tamper=='budget':saved[STATE_KEY]['reference_adapter']['recipe']['max_reference_tokens']+=1
        elif tamper=='vision':saved[STATE_KEY]['reference_adapter']['vision_sha256']='0'*64
        else:saved[STATE_KEY]['trainable_parameters']=[]
        path.write_text(json.dumps(saved),encoding='utf-8')
        rng=torch.get_rng_state().clone()
        resumed._resume_scheduler_step='untouched'
        python_rng=random.getstate()
        merge_count=resumed.merge_count
        optimizer=getattr(resumed,"optimizer",None)
        with pytest.raises(ValueError,match='Iris reference ReLoRA'):
            resumed.load_training_state(2)
        assert torch.equal(rng,torch.get_rng_state())
        assert resumed._resume_scheduler_step=='untouched' and resumed.merge_count==merge_count
        assert random.getstate()==python_rng
        assert getattr(resumed,"optimizer",None) is optimizer
    finally:
        for current in (resumed,owner):
            if current is not None:current.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('ema',[False,True])
def test_reference_relora_first_save_capacity_includes_frozen_conditioner(reference_package,tmp_path,monkeypatch,ema):
    root,_=reference_package
    owner=construct(root,tmp_path/'run',mode='transformer')
    try:
        encoder=owner.iris_3b_encoder
        frozen=sum(value.numel()*value.element_size() for module in (encoder.decoder,encoder.vision)
                   for value in module.state_dict().values())
        owner.use_ema=ema
        owner.ema_shadow={}
        actual=owner._estimate_checkpoint_set_bytes([])
        from core.models.iris_3b import training_references
        with monkeypatch.context() as patch:
            patch.setattr(training_references,'reference_capable',lambda encoder:False)
            native=owner._estimate_checkpoint_set_bytes([])
        assert actual-native==(2 if ema else 1)*frozen
    finally:owner.cleanup()

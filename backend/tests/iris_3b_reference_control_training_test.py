"""Public frozen-Vision Control reference training and complete continuation."""
from copy import deepcopy
from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors import safe_open

from iris_3b_full_vision_training_test import reference_package,cpu_threads
from iris_3b_control_text_training_test import close
from core.training.iris_3b_control_trainer import Iris3BControlTrainer
from core.models.iris_3b.loader import load_reference_training_components,save_model
from core.models.iris_3b.control_artifacts import load_control
from core.models.iris_3b.control_generation import generation_controls
from core.models.iris_3b.control_bundle import validate_bundle,bundle_path
from core.models.iris_3b.reference_resume import STATE_KEY
from core.models.iris_3b.reference_adapters import METADATA_KEY,generation_budget
from core.models.iris_3b.runtime import sample


def construct(root,output,kind='lllite',decoder=False,resume=None,**options):
    return Iris3BControlTrainer(model_path=str(root),output_dir=str(output),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',controlnet_type=kind,
        lllite_conditioning_channels=5,lllite_rank=3,text_encoder_1_lr=.0003,resume_from_checkpoint=resume,
        train_config=dict(seed=17,use_reference_images=True,train_vision_encoder=False,iris_reference_max_tokens=8,
            train_text_encoder=decoder,gradient_checkpointing=True,cfg_uncond_drop_rate=.25,cfg_uncond_drop_per_mnt=False,
            use_ema=True,ema_decay=.7)|options)


def train(owner,data,steps,stop_after=None):
    def progress(**values):
        if stop_after is not None and values.get('phase')=='training' and values.get('step',0)>=stop_after:
            (owner.output_dir/'.stop_training').touch()
    owner.train([data],num_epochs=8,total_steps=steps,batch_size=2,optimizer_type='adamw',
        gradient_accumulation_steps=2,multi_noise_timesteps=2,save_every_n_steps=2,sample_every_n_steps=2,
        sample_prompts=[dict(positive='red fox',negative='blue dog',reference_image_paths=data.items[0]['reference_images'])],
        sample_width=32,sample_height=32,sample_steps=2,sample_guidance_scale=3.,sample_seed=17,
        enable_bucketing=False,base_resolutions=[32],text_encoding_mode='cpu_prefetch',
        latent_encoding_mode='onthefly_gpu',use_reference_images=True,train_vision_encoder=False,progress_callback=progress,
        resume_from_checkpoint=owner.resume_from_checkpoint)


def prediction(model,cfg,encoder,images,context):
    positive=encoder.encode(['red fox'],[images]);negative=encoder.encode(['blue dog'])
    return positive.embeddings,sample(model,cfg,positive,negative,height=32,width=32,steps=2,cfg_scale=3.,seed=17,
                                     device='cpu',sampler='euler',control_context=context)


@pytest.mark.parametrize('bundle',[False,True])
@pytest.mark.parametrize('decoder',[False,True])
@pytest.mark.parametrize('kind',['standard','lllite'])
def test_reference_control_real_stop_latest_and_generation(reference_package,tmp_path,monkeypatch,bundle,decoder,kind):
    root,data=reference_package
    if bundle:
        source=load_reference_training_components(root,dtype=torch.float32,max_reference_tokens=8)
        with torch.no_grad():next(source['text_encoder'].vision.parameters()).add_(.02)
        root=save_model(source['transformer'],source['config'],tmp_path/'learned-reference.safetensors',reference_encoder=source['text_encoder'])

    from core.training.ops import iris_3b_ops
    real_step=iris_3b_ops.train_step
    traces={'expected':[],'run':[],'resumed':[]}
    def trace(trainer,ctx):
        key='resumed' if trainer.resume_from_checkpoint else trainer.output_dir.name
        traces[key].append((torch.get_rng_state().clone(),[None if getattr(ctx,name) is None else getattr(ctx,name).detach().clone()
            for name in ('latents','text_embeddings','timesteps','cfg_drop_mask')],
            [group['lr'] for group in trainer.optimizer.param_groups],deepcopy(trainer.controlnet.state_dict()),deepcopy(trainer.optimizer.state_dict())))
        result=real_step(trainer,ctx)
        traces[key][-1]=traces[key][-1]+(result[0].detach().clone(),)
        return result
    monkeypatch.setattr(iris_3b_ops,'train_step',trace)
    expected=construct(root,tmp_path/'expected',kind,decoder)
    owner=resumed=None
    try:
        train(expected,data,4)
        rng=torch.get_rng_state().clone()
        owner=construct(root,tmp_path/'run',kind,decoder)
        vision=deepcopy(owner.iris_3b_encoder.vision.state_dict());base=deepcopy(owner.transformer.state_dict())
        control=deepcopy(owner.controlnet.state_dict());language=deepcopy(owner.text_encoder.state_dict())
        images=[]
        for path in data.items[0]['reference_images']:
            with Image.open(path) as image:images.append(image.convert('RGB'))
        with Image.open(data.items[0]['image_path']) as image:condition=image.convert('RGB')
        pixels=torch.from_numpy(np.array(condition).copy()).permute(2,0,1).unsqueeze(0).float()/255
        snapshots={};save=owner.adapter.save_checkpoint
        def record(network,step,epoch,path):
            result=save(network,step,epoch,path)
            if step==2:
                key='ema' if '_ema_' in str(path) else 'ordinary'
                mode=network.training
                try:
                    network.eval()
                    with torch.no_grad():snapshots[key]=prediction(owner.transformer,owner.iris_3b_config,owner.iris_3b_encoder,
                                                                  images,network.context(pixels,strength=1.))
                finally:network.train(mode)
            return result
        monkeypatch.setattr(owner.adapter,'save_checkpoint',record)
        with pytest.raises(KeyboardInterrupt):train(owner,data,4,stop_after=2)
        assert owner._text_encoding_mode=='onthefly_gpu'
        assert not owner.iris_3b_encoder.vision.training
        assert all(not p.requires_grad and p.grad is None for p in owner.iris_3b_encoder.vision.parameters())
        close(owner.iris_3b_encoder.vision.state_dict(),vision);close(owner.transformer.state_dict(),base)
        assert any(not torch.equal(value,owner.controlnet.state_dict()[key]) for key,value in control.items())
        if decoder:assert any(not torch.equal(value,owner.text_encoder.state_dict()[key]) for key,value in language.items())
        else:close(owner.text_encoder.state_dict(),language)
        checkpoint=owner.output_dir/'run_step_000002.safetensors'
        receipt=validate_bundle(checkpoint,owner)
        assert receipt['schema_version']==4 and receipt['reference_images'] and receipt['train_text_encoder']==decoder
        state=json.loads(checkpoint.with_name('run_step_000002_state.json').read_text())
        assert state[STATE_KEY]['method']=='controlnet'
        with safe_open(checkpoint,framework='pt') as handle:assert METADATA_KEY in handle.metadata()
        manager=SimpleNamespace(load_iris_control=lambda path,model,**options:load_control(path,model,**options)[0])
        for key,path in [('ordinary',checkpoint),('ema',owner.output_dir/'run_ema_step_000002.safetensors')]:
            loaded=load_reference_training_components(root,dtype=torch.float32,max_reference_tokens=8)
            config=dict(model_path=str(path),image=condition,strength=1.,layer_weights=None,start_step=0,end_step=1000)
            assert generation_budget(None,resolve_path=lambda path:path,controls=[config],resolve_control_path=lambda path:path)==8
            with generation_controls(loaded['transformer'],[config],width=32,height=32,device='cpu',manager=manager,
                                     encoder=loaded['text_encoder'],image_prefix=True) as context:
                actual=prediction(loaded['transformer'],loaded['config'],loaded['text_encoder'],images,context)
            for lhs,rhs in zip(actual,snapshots[key]):torch.testing.assert_close(lhs,rhs,rtol=2e-5,atol=2e-6)
        resumed=construct(root,tmp_path/'run',kind,decoder,resume='latest')
        train(resumed,data,4)
        assert traces['resumed'] and len(traces['resumed'])<len(traces['expected'])
        for actual,target in zip(traces['resumed'],traces['expected'][-len(traces['resumed']):]):
            assert torch.equal(actual[0],target[0]) and actual[2]==target[2]
            close(actual[1],target[1]);close(actual[3],target[3]);close(actual[4],target[4]);close(actual[5],target[5])
        close(resumed.controlnet.state_dict(),expected.controlnet.state_dict())
        close(resumed.text_encoder.state_dict(),expected.text_encoder.state_dict())
        close(resumed.optimizer.state_dict(),expected.optimizer.state_dict())
        close(resumed.ema_shadow,expected.ema_shadow)
        assert resumed._ema_step_counter==expected._ema_step_counter and torch.equal(rng,torch.get_rng_state())
        assert list(owner.output_dir.rglob('step_*_sample_*.webp'))
    finally:
        for current in (resumed,owner,expected):
            if current is not None:current.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('change',['vision','budget','selection','missing'])
def test_reference_control_resume_refuses_before_parameter_mutation(reference_package,tmp_path,change):
    from safetensors.torch import load_file,save_file
    root,data=reference_package
    owner=construct(root,tmp_path/'run',decoder=True)
    candidate=None
    try:
        train(owner,data,2)
        path=owner.output_dir/'run_step_000002.safetensors'
        candidate=construct(root,tmp_path/'candidate',decoder=True)
        if change=='vision':
            with torch.no_grad():next(candidate.iris_3b_encoder.vision.parameters()).add_(.01)
        elif change=='budget':candidate.iris_3b_encoder.max_reference_tokens+=1
        elif change=='selection':candidate.config['use_reference_images']=False
        else:
            with safe_open(path,framework='pt') as handle:metadata=handle.metadata()
            metadata.pop(METADATA_KEY);edited=tmp_path/'missing-reference.safetensors'
            save_file(load_file(path),edited,metadata=metadata);path=edited
        control=deepcopy(candidate.controlnet.state_dict());language=deepcopy(candidate.text_encoder.state_dict())
        with pytest.raises(ValueError,match='Iris reference adapter'):
            candidate.adapter.load_checkpoint(candidate.controlnet,path)
        close(candidate.controlnet.state_dict(),control);close(candidate.text_encoder.state_dict(),language)
    finally:
        for current in (candidate,owner):
            if current is not None:current.cleanup()


@pytest.mark.parametrize('change',['missing','method','vision','layout'])
def test_reference_control_bundle_checks_semantics_before_restoration(reference_package,tmp_path,change):
    import hashlib,random
    root,data=reference_package
    owner=construct(root,tmp_path/'run')
    try:
        train(owner,data,2)
        path=owner.output_dir/'run_step_000002.safetensors';state_path=path.with_name(path.stem+'_state.json')
        state=json.loads(state_path.read_text())
        if change=='missing':state.pop(STATE_KEY)
        elif change=='method':state[STATE_KEY]['method']='lora'
        elif change=='vision':state[STATE_KEY]['reference_adapter']['vision_sha256']='0'*64
        else:state[STATE_KEY]['trainable_parameters']=[]
        state_path.write_text(json.dumps(state),encoding='utf-8')
        manifest=bundle_path(path);receipt=json.loads(manifest.read_text())
        receipt['files'][state_path.name]=hashlib.sha256(state_path.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(receipt),encoding='utf-8')
        rng=torch.get_rng_state().clone();python_rng=random.getstate();control=deepcopy(owner.controlnet.state_dict())
        with pytest.raises(ValueError,match='Iris reference Control'):validate_bundle(path,owner)
        assert torch.equal(rng,torch.get_rng_state()) and python_rng==random.getstate()
        close(owner.controlnet.state_dict(),control)
    finally:owner.cleanup()


def test_reference_control_frozen_decoder_latest_requires_complete_bundle(reference_package,tmp_path):
    root,data=reference_package
    owner=construct(root,tmp_path/'run')
    try:
        train(owner,data,2)
        (owner.output_dir/'run_step_000002_optimizer.pt').unlink()
        with pytest.raises(ValueError,match='complete compatible Iris Control'):
            construct(root,tmp_path/'run',resume='latest')
    finally:owner.cleanup()

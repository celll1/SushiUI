"""Actual shared Native Control trainer plus local Qwen decoder continuation."""
from copy import deepcopy
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_full_text_training_test import setup
from core.training.iris_3b_control_trainer import Iris3BControlTrainer
from core.models.iris_3b.control_artifacts import load_control,inspect_control
from core.models.iris_3b.text_artifacts import restore_component
from core.models.iris_3b.loader import load_text_encoder
from core.models.iris_3b.conditioning_contract import conditioning_contract


@pytest.fixture
def experimental_te(monkeypatch):
    from api.arch_capabilities import TRAINING_FEATURE_UNSUPPORTED
    from core.models.iris_3b import training_contract
    monkeypatch.setitem(TRAINING_FEATURE_UNSUPPORTED['iris_3b']['text_encoder_training'],'methods',['relora'])
    original=training_contract.validate_training_components
    def validate(options):
        if options.get('training_method')=='controlnet':options=dict(options,training_method='full_finetune')
        return original(options)
    monkeypatch.setattr(training_contract,'validate_training_components',validate)


def make(root,output,kind,mode,resume=None):
    return Iris3BControlTrainer(model_path=str(root),output_dir=str(output),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
        controlnet_type=kind,lllite_conditioning_channels=5,lllite_rank=3,
        text_encoder_lr=.0002,text_encoder_1_lr=.0003,
        resume_from_checkpoint=resume,train_config=dict(seed=17,train_text_encoder=True,
            gradient_checkpointing=True,cfg_uncond_drop_rate=0.,text_encoding_mode=mode,
            use_ema=mode=='cpu_prefetch',ema_decay=.5,ema_device='cpu'))


def run(owner,data,steps,mode,mnt,gas):
    owner.train([data],num_epochs=10,total_steps=steps,batch_size=2,optimizer_type='adamw',
        gradient_accumulation_steps=gas,multi_noise_timesteps=mnt,
        save_every_n_steps=2,sample_every_n_steps=2,max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20,
        sample_prompts=[dict(positive='red fox',negative='blue dog')],sample_width=32,sample_height=32,
        sample_steps=2,sample_sampler='euler',sample_guidance_scale=3.,sample_seed=17,
        enable_bucketing=False,base_resolutions=[32],text_encoding_mode=mode,latent_encoding_mode='onthefly_gpu',resume_from_checkpoint=owner.resume_from_checkpoint)


def close(actual,expected):
    if torch.is_tensor(expected):torch.testing.assert_close(actual,expected,rtol=2e-5,atol=1e-6)
    elif isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for key,value in expected.items():close(actual[key],value)
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected):close(a,b)
    else:assert actual==expected


@pytest.mark.parametrize('kind',['lllite','standard'])
@pytest.mark.parametrize('mode,mnt,gas',[('pre_encoded_cache',1,1),('cpu_prefetch',2,2),('swap_onthefly',1,1),('onthefly_gpu',1,1)])
def test_shared_control_decoder_updates_preview_and_resume(tmp_path,monkeypatch,experimental_te,kind,mode,mnt,gas):
    root,data=setup(tmp_path,monkeypatch)
    for item in data.items:item['reference_images']=[item['image_path']]
    owner=make(root,tmp_path/'control/run',kind,mode);resumed=None
    base=deepcopy(owner.transformer.state_dict());text=deepcopy(owner.text_encoder.state_dict())
    control=deepcopy(owner.controlnet.state_dict())
    groups=owner.setup_trainable_parameters()
    te=next(group for group in groups if group['component']=='text_encoder_1')
    assert te['lr']==.0003
    actual={id(p) for group in groups for p in group['params']}
    expected={id(p) for module in (owner.controlnet,owner.text_encoder) for p in module.parameters() if p.requires_grad}
    assert actual==expected and sum(len(group['params']) for group in groups)==len(actual)
    assert not actual&{id(p) for p in owner.transformer.parameters()}
    try:
        estimate=[]
        original_estimate=owner._estimate_checkpoint_set_bytes
        def record(parts):
            result=original_estimate(parts)
            if not parts:estimate.append(result)
            return result
        monkeypatch.setattr(owner,'_estimate_checkpoint_set_bytes',record)
        run(owner,data,4,mode,mnt,gas)
        assert owner.train_text_encoder and not owner.train_unet
        assert owner._text_encoding_mode=='onthefly_gpu'
        assert any(not torch.equal(value,owner.text_encoder.state_dict()[key]) for key,value in text.items())
        assert any(not torch.equal(value,owner.controlnet.state_dict()[key]) for key,value in control.items())
        close(owner.transformer.state_dict(),base)
        reference=dict(control=deepcopy(owner.controlnet.state_dict()),text=deepcopy(owner.text_encoder.state_dict()),
                       optimizer=deepcopy(owner.optimizer.state_dict()),rng=torch.get_rng_state().clone(),
                       scheduler=owner.lr_scheduler.last_epoch,shadow=deepcopy(owner.ema_shadow),counter=owner._ema_step_counter)
        assert estimate
        saved=sum(path.stat().st_size for path in owner.output_dir.glob('run*000002*') if path.is_file())
        assert estimate[0]>=saved
        if owner.use_ema:
            assert owner._ema_step_counter==4//gas
            assert any(name.startswith('text_encoder.') for name in owner.ema_shadow)
            ema=owner.output_dir/'run_ema_step_000004.safetensors'
            assert ema.is_file()
            module,_=load_control(ema,owner.transformer,device='cpu',dtype=torch.float32)
            assert module._iris_text_conditioning_contract==conditioning_contract(owner.iris_3b_encoder)
            for name,value in module._iris_text_decoder_artifact[0].items():
                torch.testing.assert_close(value,owner.ema_shadow['text_encoder.'+name],rtol=0,atol=0)
        checkpoint=owner.output_dir/'run_step_000002.safetensors'
        assert checkpoint.is_file() and owner._is_complete_controlnet_checkpoint(checkpoint)
        assert inspect_control(checkpoint,include_components=True)['has_text_encoder']
        loaded,_=load_control(owner.output_dir/'run_step_000004.safetensors',owner.transformer,device='cpu',dtype=torch.float32)
        assert loaded._iris_text_conditioning_contract==conditioning_contract(owner.iris_3b_encoder)
        encoder=load_text_encoder(owner.iris_3b_config,tmp_path);restore_component(encoder,loaded._iris_text_decoder_artifact)
        close(encoder.decoder.state_dict(),owner.text_encoder.state_dict())
        assert list((owner.output_dir/'samples').glob('*.png'))
        resumed=make(root,tmp_path/'resume/run',kind,mode,str(checkpoint))
        run(resumed,data,4,mode,mnt,gas)
        close(dict(control=deepcopy(resumed.controlnet.state_dict()),text=deepcopy(resumed.text_encoder.state_dict()),
                   optimizer=deepcopy(resumed.optimizer.state_dict()),rng=torch.get_rng_state().clone(),
                   scheduler=resumed.lr_scheduler.last_epoch,shadow=deepcopy(resumed.ema_shadow),counter=resumed._ema_step_counter),reference)
    finally:
        for item in (resumed,owner):
            if item is not None:item.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',['lllite','standard'])
def test_pretrained_control_retains_frozen_learned_decoder(tmp_path,monkeypatch,experimental_te,kind):
    root,data=setup(tmp_path,monkeypatch)
    for item in data.items:item['reference_images']=[item['image_path']]
    source=make(root,tmp_path/'source/run',kind,'onthefly_gpu');target=None
    try:
        run(source,data,2,'onthefly_gpu',1,1)
        checkpoint=source.output_dir/'run_step_000002.safetensors'
        learned=deepcopy(source.text_encoder.state_dict())
        target=Iris3BControlTrainer(model_path=str(root),output_dir=str(tmp_path/'frozen/run'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
            controlnet_type=kind,lllite_conditioning_channels=5,lllite_rank=3,controlnet_pretrained_path=str(checkpoint),
            train_config=dict(seed=17,train_text_encoder=False,gradient_checkpointing=True))
        assert not target.train_text_encoder
        assert all(not p.requires_grad for p in target.text_encoder.parameters())
        close(target.text_encoder.state_dict(),learned)
        assert {group['component'] for group in target.setup_trainable_parameters()}=={'controlnet'}
        run(target,data,2,'pre_encoded_cache',1,1)
        close(target.text_encoder.state_dict(),learned)
        saved=target.output_dir/'run_step_000002.safetensors'
        assert inspect_control(saved,include_components=True)['has_text_encoder']
        loaded,_=load_control(saved,target.transformer,device='cpu',dtype=torch.float32)
        close(loaded._iris_text_decoder_artifact[0],learned)
    finally:
        for item in (target,source):
            if item is not None:item.cleanup()


@pytest.mark.parametrize('fault',['config','overflow','missing_component','missing_encoder'])
def test_decoder_validation_precedes_both_control_and_encoder_mutation(tmp_path,fault):
    from iris_3b_text_artifacts_test import fixture
    from iris_3b_control_text_artifacts_test import network,equal_state
    from core.models.iris_3b.control_artifacts import save_control,restore_control
    from core.models.iris_3b.text_artifacts import decoder_artifact
    model,cfg,encoder=fixture(tmp_path)
    source=network(model,'lllite');target=network(model,'lllite')
    artifact=decoder_artifact(encoder.decoder)
    if fault=='overflow':
        state={key:value.clone() for key,value in artifact[0].items()}
        next(iter(state.values())).flatten()[0]=1e10
        artifact=(state,artifact[1]);encoder.decoder.to(torch.float16)
    path=tmp_path/'control.safetensors'
    save_control(source,model,path,step=2,epoch=0,text_decoder=None if fault=='missing_component' else artifact)
    if fault=='config':encoder.decoder.config.hidden_size+=32
    before=deepcopy(target.state_dict());text=deepcopy(encoder.decoder.state_dict())
    with pytest.raises(ValueError):
        restore_control(target,model,path,text_encoder=None if fault=='missing_encoder' else encoder,require_text_decoder=True)
    equal_state(target.state_dict(),before);equal_state(encoder.decoder.state_dict(),text)
    assert not hasattr(encoder,'_iris_decoder_checkpoint_identity')

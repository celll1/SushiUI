"""Public Iris reference LoRA shared training, samples and latest continuation."""
from copy import deepcopy
import json
import random

import pytest
import torch
from safetensors import safe_open

from iris_3b_full_vision_training_test import reference_package,cpu_threads
from core.training.lora_trainer import LoRATrainer
from core.models.iris_3b.reference_resume import STATE_KEY,capture,validate
from core.models.iris_3b.reference_adapters import METADATA_KEY


def construct(root,output,mode='mixed',algorithm='lora',decompose=False,resume=None,**options):
    return LoRATrainer(model_path=root,output_dir=str(output),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',lora_rank=4,lora_alpha=6,
        adapter_algorithm=algorithm,weight_decompose=decompose,train_unet=mode!='text',
        train_text_encoder=mode!='transformer',text_encoder_lr=.0003,resume_from_checkpoint=resume,
        train_config=dict(seed=17,use_reference_images=True,train_vision_encoder=False,iris_reference_max_tokens=8,
                          train_adapter=False,gradient_checkpointing=True,cfg_uncond_drop_rate=.25,cfg_uncond_drop_per_mnt=False,
                          use_ema=True,ema_decay=.7)|options)


def train(owner,data,steps,mnt=2,gas=2):
    owner.train([data],num_epochs=4,total_steps=steps,batch_size=2,optimizer_type='adamw',
        gradient_accumulation_steps=gas,multi_noise_timesteps=mnt,save_every_n_steps=2,sample_every_n_steps=2,
        sample_prompts=[dict(positive='red fox',negative='blue dog',reference_image_paths=data.items[0]['reference_images'])],
        sample_width=32,sample_height=32,sample_steps=2,sample_guidance_scale=3.,sample_seed=17,
        enable_bucketing=False,base_resolutions=[32],text_encoding_mode='cpu_prefetch',
        latent_encoding_mode='onthefly_gpu',use_reference_images=True,train_vision_encoder=False)


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),
                                               ('lora',True),('loha',True),('lokr',True)])
def test_shared_reference_lora_families_sample_ema_and_latest(reference_package,tmp_path,algorithm,decompose):
    root,data=reference_package
    expected=construct(root,tmp_path/'expected',algorithm=algorithm,decompose=decompose)
    owner=resumed=None
    try:
        train(expected,data,4)
        rng=torch.get_rng_state().clone()
        owner=construct(root,tmp_path/'run',algorithm=algorithm,decompose=decompose)
        vision={key:value.clone() for key,value in owner.iris_3b_encoder.vision.state_dict().items()}
        before={name:{key:value.clone() for key,value in layer.branch_tensors().items()} for name,layer in owner.lora_layers.items()}
        train(owner,data,2)
        assert owner._text_encoding_mode=='onthefly_gpu'
        assert owner.text_encoder.training and owner.text_encoder.is_gradient_checkpointing
        assert set(group['component'] for group in owner.optimizer.param_groups)=={'unet','text_encoder_1'}
        for prefix in ('lora_unet_','lora_te1_'):
            assert any(not torch.equal(value,owner.lora_layers[name].branch_tensors()[key])
                       for name,tensors in before.items() if name.startswith(prefix) for key,value in tensors.items())
        assert not owner.iris_3b_encoder.vision.training
        assert all(not p.requires_grad and p.grad is None for p in owner.iris_3b_encoder.vision.parameters())
        assert all(torch.equal(value,owner.iris_3b_encoder.vision.state_dict()[key]) for key,value in vision.items())
        checkpoint=owner.output_dir/'run_step_000002.safetensors'
        with safe_open(checkpoint,framework='pt') as handle:assert METADATA_KEY in handle.metadata()
        saved=json.loads(checkpoint.with_name('run_step_000002_state.json').read_text())
        assert saved[STATE_KEY]['method']=='lora'
        assert saved[STATE_KEY]['reference_adapter']['vision_sha256']
        assert list(owner.output_dir.rglob('step_*_sample_*.webp'))
        resumed=construct(root,tmp_path/'run',algorithm=algorithm,decompose=decompose,resume='latest')
        train(resumed,data,4)
        assert torch.equal(rng,torch.get_rng_state())
        assert resumed._ema_step_counter==expected._ema_step_counter
        for name,layer in expected.lora_layers.items():
            for key,value in layer.branch_tensors().items():
                torch.testing.assert_close(resumed.lora_layers[name].branch_tensors()[key],value,rtol=2e-5,atol=1e-6)
        for name,value in expected.ema_shadow.items():
            torch.testing.assert_close(resumed.ema_shadow[name],value,rtol=2e-5,atol=1e-6)
        lhs,rhs=expected.optimizer.state_dict()['state'],resumed.optimizer.state_dict()['state']
        assert lhs.keys()==rhs.keys()
        for index,values in lhs.items():
            for key,value in values.items():
                if isinstance(value,torch.Tensor):torch.testing.assert_close(rhs[index][key],value,rtol=2e-5,atol=1e-6)
                else:assert rhs[index][key]==value
    finally:
        for current in (resumed,owner,expected):
            if current is not None:current.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['transformer','text'])
def test_shared_reference_lora_component_only_scopes(reference_package,tmp_path,mode):
    root,data=reference_package
    owner=construct(root,tmp_path/mode,mode=mode)
    try:
        train(owner,data,2,mnt=1,gas=1)
        assert set(group['component'] for group in owner.optimizer.param_groups)==({'unet'} if mode=='transformer' else {'text_encoder_1'})
        assert capture(owner)['method']=='lora'
        assert list(owner.output_dir.rglob('step_*_sample_*.webp'))
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('tamper',['missing','method','budget','vision','layout'])
def test_reference_lora_state_tamper_precedes_rng_and_optimizer_mutation(reference_package,tmp_path,tamper):
    root,data=reference_package
    owner=construct(root,tmp_path/'run')
    resumed=None
    try:
        train(owner,data,2)
        state_path=owner.output_dir/'run_step_000002_state.json'
        state=json.loads(state_path.read_text())
        if tamper=='missing':state.pop(STATE_KEY)
        elif tamper=='method':state[STATE_KEY]['method']='full_finetune'
        elif tamper=='budget':state[STATE_KEY]['recipe']['max_reference_tokens']=9
        elif tamper=='vision':state[STATE_KEY]['reference_adapter']['vision_sha256']='0'*64
        else:state[STATE_KEY]['trainable_parameters']=[]
        state_path.write_text(json.dumps(state))
        resumed=construct(root,tmp_path/'run',resume='latest')
        resumed._resume_scheduler_step='untouched'
        python_rng,torch_rng=random.getstate(),torch.get_rng_state().clone()
        with pytest.raises(ValueError,match='Iris reference LoRA'):resumed.load_training_state(2)
        assert resumed._resume_scheduler_step=='untouched'
        assert random.getstate()==python_rng and torch.equal(torch_rng,torch.get_rng_state())
    finally:
        if resumed is not None:resumed.cleanup()
        owner.cleanup()
    assert not torch.cuda.is_initialized()

"""Public request, generated YAML and real runner construction train Control + Qwen."""
from copy import deepcopy
import pytest
import torch
import yaml
from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
from core.training.training_config import TrainingConfigGenerator
from core.training.train_runner import _prepare_training_process_config
from core.models.iris_3b.control_bundle import validate_bundle
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_full_text_training_test import setup
from iris_3b_control_runner_test import runner_constructor
from iris_3b_control_text_training_test import run, close, public_control_te


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('rates,expected',[(dict(text_encoder_lr=.0002,text_encoder_1_lr=.0003),.0003),
    (dict(text_encoder_lr=.0002),.0002),(dict(),.0007)])
def test_public_control_te_yaml_runner_updates_and_external_resume(tmp_path,monkeypatch,public_control_te,kind,rates,expected):
    root,data=setup(tmp_path,monkeypatch)
    for item in data.items:item['reference_images']=[item['image_path']]
    def make(output,resume=None):
        request=TrainingRunCreateRequest(base_model_path=str(root),training_method='controlnet',
            train_text_encoder=True,train_unet=False,train_adapter=False,learning_rate=.0007,
            controlnet_type=kind,lllite_conditioning_channels=5,lllite_rank=3,
            attention_impl='conduit',attention_backend='native',weight_dtype='fp32',
            training_dtype='fp32',output_dtype='fp32',mixed_precision=False,optimizer='adamw',
            text_encoding_mode='pre_encoded_cache',gradient_checkpointing=True,
            cfg_uncond_drop_rate=0.,use_ema=True,ema_decay=.5,ema_device='cpu',seed=17,
            total_steps=4,resume_from_checkpoint=resume,**rates)
        payload=request.model_dump();payload['_explicit_fields']=sorted(request.model_fields_set)
        rendered=TrainingConfigGenerator.generate_controlnet_config(payload,run_name='public',
            base_model_path=str(root),output_dir=str(output))
        process,train,network,method=_prepare_training_process_config(yaml.safe_load(rendered),str(root))
        assert method=='controlnet' and train['train_text_encoder'] and not train['train_unet']
        restored=_extract_request_params_from_yaml(process,job=method)
        assert restored['train_text_encoder'] and not restored['train_unet']
        for key,value in rates.items():assert train[key]==restored[key]==value
        owner,_=runner_constructor(process,train,network,root,output,resume)
        groups=owner.setup_trainable_parameters()
        assert next(group for group in groups if group['component']=='text_encoder_1')['lr']==expected
        return owner
    owner=make(tmp_path/'source');resumed=None
    before=deepcopy(owner.text_encoder.state_dict());base=deepcopy(owner.transformer.state_dict())
    try:
        run(owner,data,4,'pre_encoded_cache',2,2)
        assert owner._text_encoding_mode=='onthefly_gpu'
        assert any(not torch.equal(value,owner.text_encoder.state_dict()[name]) for name,value in before.items())
        close(owner.transformer.state_dict(),base)
        checkpoint=owner.output_dir/'public_step_000002.safetensors'
        assert validate_bundle(checkpoint,owner)['train_text_encoder']
        expected_state=dict(control=deepcopy(owner.controlnet.state_dict()),decoder=deepcopy(owner.text_encoder.state_dict()),
            optimizer=deepcopy(owner.optimizer.state_dict()),shadow=deepcopy(owner.ema_shadow),
            counter=owner._ema_step_counter,rng=torch.get_rng_state().clone(),scheduler=owner.lr_scheduler.last_epoch)
        resumed=make(tmp_path/'destination',str(checkpoint))
        run(resumed,data,4,'pre_encoded_cache',2,2)
        close(dict(control=deepcopy(resumed.controlnet.state_dict()),decoder=deepcopy(resumed.text_encoder.state_dict()),
            optimizer=deepcopy(resumed.optimizer.state_dict()),shadow=deepcopy(resumed.ema_shadow),
            counter=resumed._ema_step_counter,rng=torch.get_rng_state().clone(),scheduler=resumed.lr_scheduler.last_epoch),expected_state)
    finally:
        for actual in (resumed,owner):
            if actual is not None:actual.cleanup()

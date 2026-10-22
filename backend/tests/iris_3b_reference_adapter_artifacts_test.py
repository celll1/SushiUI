"""Image-prefix adapter artifact foundation; public admission remains separate."""
from copy import deepcopy
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file

from iris_3b_reference_artifacts_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_training_test import fixture as trainer_fixture
from core.adapters import AdapterIncompatible
from core.models.iris_3b.lora import generation_adapters
from core.models.iris_3b.reference_adapters import METADATA_KEY,capture,read,validate_resume,vision_digest
from core.models.iris_3b.runtime import training_loss,sample
from core.training.adapters.iris_3b_adapter import Iris3BLoRAAdapter
from core.training.lora_trainer import LoRATrainer


def refs():
    from PIL import Image
    return [Image.new('RGB',(8,8),'red'),Image.new('RGB',(8,8),'blue')]


def owner(model,cfg,encoder,algorithm='lora',decompose=False,mode='mixed'):
    trainer,_,_,_=trainer_fixture()
    trainer.transformer,trainer.iris_3b_config=model,cfg
    trainer.text_encoder,trainer.iris_3b_encoder=encoder.decoder,encoder
    trainer.is_iris_3b=True
    trainer.train_unet=mode!='text'
    trainer.train_text_encoder=mode!='transformer'
    trainer.config=dict(training_method='lora',use_reference_images=True,train_adapter=False,text_encoder_lr=.0003)
    trainer.text_encoder_lr=.0003
    trainer.adapter_algorithm,trainer.weight_decompose=algorithm,decompose
    trainer.output_dtype,trainer.lora_dropout=torch.float32,0.
    trainer.gradient_checkpointing=False
    trainer.lora_rank,trainer.lora_alpha,trainer.log_prefix=4,6,'[Iris reference adapter test]'
    trainer.adapter=Iris3BLoRAAdapter(trainer,4,6,torch.float32)
    trainer.lora_layers={}
    if trainer.train_unet:trainer.adapter.apply_lora_to_unet(trainer.lora_layers)
    if trainer.train_text_encoder:trainer.adapter.apply_lora_to_text_encoders(trainer.lora_layers)
    return trainer


def step(trainer,optimizer):
    optimizer.zero_grad()
    enc=trainer.iris_3b_encoder.encode_training(['red fox'],[refs()])
    loss=training_loss(trainer.transformer,trainer.iris_3b_config,torch.zeros(1,3,8,12),enc.embeddings,enc.mask,
                       noise=torch.ones(1,3,8,12),timestep_idx=torch.tensor([500])).loss
    loss.backward();optimizer.step()
    return loss.detach()


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),
                                               ('lora',True),('loha',True),('lokr',True)])
@pytest.mark.parametrize('mode',['transformer','text','mixed'])
def test_real_prefix_update_export_generation_restore_and_next_update(tmp_path,algorithm,decompose,mode):
    model,cfg,encoder=fixture(tmp_path)
    base_model,base_encoder=deepcopy(model),deepcopy(encoder)
    vision={key:value.clone() for key,value in encoder.vision.state_dict().items()}
    trainer=owner(model,cfg,encoder,algorithm,decompose,mode)
    optim=torch.optim.AdamW(trainer.adapter.arch_param_groups(trainer.lora_layers))
    before={name:{key:value.clone() for key,value in layer.branch_tensors().items()}
            for name,layer in trainer.lora_layers.items()}
    step(trainer,optim)
    for prefix in (['lora_unet_'] if mode=='transformer' else ['lora_te1_'] if mode=='text' else ['lora_unet_','lora_te1_']):
        assert any(not torch.equal(value,trainer.lora_layers[name].branch_tensors()[key])
                   for name,tensors in before.items() if name.startswith(prefix) for key,value in tensors.items())
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in encoder.vision.parameters())
    assert all(torch.equal(value,encoder.vision.state_dict()[key]) for key,value in vision.items())
    path=tmp_path/'reference-adapter.safetensors'
    trainer.adapter.save_checkpoint(trainer.lora_layers,1,1,path)
    with safe_open(path,framework='pt') as handle:metadata=handle.metadata()
    record=read(metadata)
    assert record['recipe']==encoder.conditioning_recipe()
    assert record['vision_sha256']==vision_digest(encoder.vision,record['vision_dtype'])
    encoder.decoder.eval();model.eval()
    positive=encoder.encode(['red fox'],[refs()]);negative=encoder.null()
    options=dict(height=8,width=12,steps=2,cfg_scale=3.,seed=19,device='cpu',sampler='euler')
    oracle=sample(model,cfg,positive,negative,**options)
    modules=dict(base_encoder.decoder.named_modules())
    with generation_adapters(base_model,[dict(path=str(path),strength=1.)],encoder=base_encoder,
                             decoder=base_encoder.decoder,resolve_path=lambda p:p):
        actual=sample(base_model,cfg,base_encoder.encode(['red fox'],[refs()]),base_encoder.null(),**options)
        torch.testing.assert_close(actual,oracle,rtol=3e-5,atol=3e-6)
    assert all(dict(base_encoder.decoder.named_modules())[key] is module for key,module in modules.items())
    resumed=owner(deepcopy(base_model),cfg,deepcopy(base_encoder),algorithm,decompose,mode)
    assert LoRATrainer.load_checkpoint(resumed,str(path))==1
    resumed_optim=torch.optim.AdamW(resumed.adapter.arch_param_groups(resumed.lora_layers))
    resumed_optim.load_state_dict(deepcopy(optim.state_dict()))
    torch.testing.assert_close(step(resumed,resumed_optim),step(trainer,optim),rtol=0,atol=0)
    for name,layer in trainer.lora_layers.items():
        for key,value in layer.branch_tensors().items():
            torch.testing.assert_close(resumed.lora_layers[name].branch_tensors()[key],value,rtol=0,atol=0)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('change',['vision','budget','processor','missing','selection'])
def test_adapter_reference_mismatch_refuses_before_branch_install_or_resume(tmp_path,change):
    model,cfg,encoder=fixture(tmp_path)
    base_model,base_encoder=deepcopy(model),deepcopy(encoder)
    trainer=owner(model,cfg,encoder)
    path=tmp_path/'reference-adapter.safetensors'
    trainer.adapter.save_checkpoint(trainer.lora_layers,1,1,path)
    tensors=load_file(path)
    with safe_open(path,framework='pt') as handle:metadata=handle.metadata()
    resumed=owner(base_model,cfg,base_encoder)
    if change=='vision':
        with torch.no_grad():next(base_encoder.vision.parameters()).add_(.1)
    if change=='budget':base_encoder.max_reference_tokens+=1
    if change=='processor':
        mean=list(base_encoder.processor.image_processor.image_mean)
        mean[0]+=.1
        base_encoder.processor.image_processor.image_mean=mean
    if change=='missing':
        metadata.pop(METADATA_KEY);save_file(tensors,str(path),metadata=metadata)
    if change=='selection':resumed.config['use_reference_images']=False
    before={key:value.clone() for key,value in resumed.transformer.state_dict().items()}
    rng=torch.get_rng_state().clone()
    with pytest.raises(ValueError,match='reference adapter'):
        LoRATrainer.load_checkpoint(resumed,str(path))
    assert torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(value,resumed.transformer.state_dict()[key]) for key,value in before.items())
    if change in ('vision','budget','processor'):
        independent=deepcopy(base_model)
        modules=dict(independent.named_modules())
        with pytest.raises(AdapterIncompatible,match='reference adapter'):
            with generation_adapters(independent,[dict(path=str(path))],encoder=base_encoder,
                                     decoder=base_encoder.decoder,resolve_path=lambda p:p):
                pytest.fail('mismatched conditioning installed')
        assert all(dict(independent.named_modules())[key] is module for key,module in modules.items())


@pytest.mark.parametrize('bad',['duplicate','boolean_version','bad_hash','extra','bad_dtype'])
def test_strict_reference_adapter_declaration(tmp_path,bad):
    model,cfg,encoder=fixture(tmp_path)
    trainer=owner(model,cfg,encoder)
    metadata=capture(trainer)
    value=json.loads(metadata[METADATA_KEY])
    if bad=='duplicate':metadata[METADATA_KEY]='{"schema_version":1,"schema_version":1}'
    else:
        if bad=='boolean_version':value['schema_version']=True
        if bad=='bad_hash':value['vision_sha256']='a'*63
        if bad=='extra':value['other']=1
        if bad=='bad_dtype':value['vision_dtype']='float8_e4m3fn'
        metadata[METADATA_KEY]=json.dumps(value)
    with pytest.raises(ValueError):read(metadata)


def test_trainable_vision_cannot_be_omitted_from_adapter_artifact(tmp_path):
    model,cfg,encoder=fixture(tmp_path)
    trainer=owner(model,cfg,encoder)
    encoder.vision.requires_grad_(True)
    with pytest.raises(ValueError,match='frozen Vision'):capture(trainer)

@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_reference_adapter_vision_fingerprint_uses_recorded_precision(tmp_path,dtype):
    from core.models.iris_3b.reference_adapters import validate_generation
    model,cfg,encoder=fixture(tmp_path)
    encoder.vision.to(dtype=dtype)
    trainer=owner(model,cfg,encoder)
    metadata=capture(trainer)
    candidate=deepcopy(encoder)
    candidate.vision.to(dtype=torch.float32)
    validate_generation(candidate,metadata)
    assert read(metadata)['vision_dtype']==str(dtype).removeprefix('torch.')
    assert vision_digest(candidate.vision,str(dtype).removeprefix('torch.'))==read(metadata)['vision_sha256']


def test_reference_adapter_cannot_record_training_mode_vision(tmp_path):
    model,cfg,encoder=fixture(tmp_path)
    trainer=owner(model,cfg,encoder)
    encoder.vision.train()
    with pytest.raises(ValueError,match='frozen Vision'):capture(trainer)


def test_reference_adapter_executes_native_text_only_without_vision(tmp_path):
    from core.models.iris_3b.text_encoder import IrisTextEncoder
    model,cfg,encoder=fixture(tmp_path)
    baseline=deepcopy(model)
    trainer=owner(model,cfg,encoder)
    optim=torch.optim.AdamW(trainer.adapter.arch_param_groups(trainer.lora_layers))
    step(trainer,optim)
    path=tmp_path/'reference-adapter.safetensors'
    trainer.adapter.save_checkpoint(trainer.lora_layers,1,1,path)
    native=IrisTextEncoder(cfg.text_encoder)
    encoder.decoder.eval()
    expected=encoder.encode(['red fox']).embeddings
    modules=dict(native.decoder.named_modules())
    with generation_adapters(baseline,[dict(path=str(path))],encoder=native,
                             decoder=native.decoder,resolve_path=lambda p:p):
        torch.testing.assert_close(native.encode(['red fox']).embeddings,expected,rtol=2e-5,atol=2e-6)
    assert all(dict(native.decoder.named_modules())[key] is module for key,module in modules.items())
    assert not hasattr(native,'reference_model')
    native._prefix_ids=native._prefix_ids.clone()+1
    with pytest.raises(AdapterIncompatible,match='native caption contract'):
        with generation_adapters(baseline,[dict(path=str(path))],encoder=native,
                                 decoder=native.decoder,resolve_path=lambda p:p):
            pytest.fail('mismatched native caption contract installed')
    assert not torch.cuda.is_initialized()

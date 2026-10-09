"""Iris real-tree adapter update, generation, stack rollback and resume gates."""
from copy import deepcopy
import pytest
import torch
from iris_3b_training_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from core.training.adapters.iris_3b_adapter import Iris3BLoRAAdapter
from core.models.iris_3b.lora import generation_adapters,iter_lora_slots


@pytest.mark.parametrize("algorithm,decompose",[("lora",False),("loha",False),("lokr",False),("lora",True),("loha",True),("lokr",True)])
def test_train_save_generation_stack_and_cleanup(tmp_path,algorithm,decompose):
    trainer,ctx,positive,_=fixture()
    base=deepcopy(trainer.transformer)
    trainer.adapter_algorithm=algorithm
    trainer.weight_decompose=decompose
    trainer.output_dtype=torch.float32
    trainer.lora_dropout=0.
    adapter=Iris3BLoRAAdapter(trainer,4,6,torch.float32)
    layers={};count=adapter.apply_lora_to_unet(layers)
    assert count==len(layers)>0
    assert not any(key.startswith('lora_unet_modulation_cores') for key in layers)
    assert len(list(iter_lora_slots(trainer.transformer)))==count
    params=[p for group in adapter.arch_param_groups(layers) for p in group['params']]
    optimizer=torch.optim.AdamW(params,lr=.001)
    from core.training.arch.iris_3b import Iris3BArchHandler
    loss=Iris3BArchHandler().train_step(trainer,ctx)[0]
    loss.backward();optimizer.step()
    inputs=(ctx.latents,torch.tensor([10.,200.]),positive.embeddings)
    kwargs={'y_mask':positive.mask}
    expected=trainer.transformer(*inputs,**kwargs).x.detach()
    original=base(*inputs,**kwargs).x.detach()
    assert not torch.equal(expected,original)
    path=tmp_path/'adapter.safetensors'
    adapter.save_checkpoint(layers,2,1,path)
    from core.training.lora_trainer import LoRATrainer
    resumed=deepcopy(base)
    other=deepcopy(trainer)
    other.transformer=resumed
    other.is_iris_3b=True
    other.lora_rank=4;other.lora_alpha=6;other.log_prefix="[Iris test]"
    other.adapter=Iris3BLoRAAdapter(other,4,6,torch.float32)
    other.lora_layers={};other.adapter.apply_lora_to_unet(other.lora_layers)
    assert LoRATrainer.load_checkpoint(other,str(path))==2
    torch.testing.assert_close(resumed(*inputs,**kwargs).x,expected,rtol=0,atol=0)
    configs=[{'path':str(path),'strength':1.}]
    before={key:module for key,module in base.named_modules()}
    with generation_adapters(base,configs,resolve_path=lambda path:path) as session:
        actual=base(*inputs,**kwargs).x.detach()
        torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
        with pytest.raises(RuntimeError):
            with generation_adapters(base,configs,resolve_path=lambda path:path):
                pass
        torch.testing.assert_close(base(*inputs,**kwargs).x,actual,rtol=0,atol=0)
    assert all(dict(base.named_modules())[key] is module for key,module in before.items())
    torch.testing.assert_close(base(*inputs,**kwargs).x,original,rtol=0,atol=0)
    with generation_adapters(base,configs*2,resolve_path=lambda path:path):
        assert not torch.equal(base(*inputs,**kwargs).x,actual)
    torch.testing.assert_close(base(*inputs,**kwargs).x,original,rtol=0,atol=0)
    with pytest.raises(RuntimeError):
        with generation_adapters(base,configs,resolve_path=lambda path:path):
            raise RuntimeError('cancelled')
    assert all(dict(base.named_modules())[key] is module for key,module in before.items())


@pytest.mark.parametrize("algorithm,decompose",[("lora",False),("loha",False),("lokr",False),("lora",True),("loha",True),("lokr",True)])
def test_shared_lora_trainer_dataset_and_checkpoint_resume(tmp_path,monkeypatch,algorithm,decompose):
    from iris_3b_full_trainer_test import setup
    from core.training.lora_trainer import LoRATrainer
    owner,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache')
    owner.cleanup()
    options=dict(model_path=str(root),output_dir=str(tmp_path/'lora_run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        attention_backend='native',lora_rank=4,lora_alpha=6,
        adapter_algorithm=algorithm,weight_decompose=decompose,
        train_config={'seed':17,'text_encoding_mode':'pre_encoded_cache'})
    owner=LoRATrainer(**options)
    def run(owner,steps):
        owner.train([data],num_epochs=steps,total_steps=steps,batch_size=1,
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
            base_resolutions=[32],text_encoding_mode='pre_encoded_cache',
            latent_encoding_mode='onthefly_gpu')
    try:
        before={name:{key:value.detach().clone() for key,value in layer.branch_tensors().items()}
                for name,layer in owner.lora_layers.items()}
        run(owner,1)
        path=owner.output_dir/'lora_run_step_000001.safetensors'
        assert path.is_file()
        assert any(not torch.equal(value,before[name][key]) for name,layer in owner.lora_layers.items()
                   for key,value in layer.branch_tensors().items())
        resumed=LoRATrainer(**(options|{'resume_from_checkpoint':str(path)}))
        try:
            for name,layer in owner.lora_layers.items():
                for key,value in layer.branch_tensors().items():
                    assert torch.equal(value,resumed.lora_layers[name].branch_tensors()[key])
            run(resumed,2)
            assert (resumed.output_dir/'lora_run_step_000002.safetensors').is_file()
        finally:resumed.cleanup()
    finally:owner.cleanup()


def test_public_generation_scheduling_cancel_and_detection(tmp_path):
    from iris_3b_generation_test import manager,request
    from core.extensions.lora_manager import classify_lora_keys
    from safetensors import safe_open
    from core.models.iris_3b.runtime import IrisCancelled
    trainer,_,_,_=fixture()
    adapter=Iris3BLoRAAdapter(trainer,4,6,torch.float32)
    layers={};adapter.apply_lora_to_unet(layers)
    with torch.no_grad():
        for layer in layers.values():
            for tensor in layer.branch_tensors().values():tensor.uniform_(-.1,.1)
    path=tmp_path/'adapter.safetensors'
    adapter.save_checkpoint(layers,1,1,path)
    with safe_open(str(path),framework='pt') as reader:
        assert classify_lora_keys(reader.keys(),reader.metadata())['arch']=='iris_3b'
    pipeline=manager();model=pipeline.iris_3b_components['transformer']
    before={key:value for key,value in model.named_modules()}
    calls=[]
    params=request()|{'loras':[{'path':str(path),'strength':1.,'step_range':[500,1000]}]}
    pipeline._generate_txt2img_iris_3b(params,step_callback=lambda step,total:calls.append((step,total)))
    assert calls==[(0,3),(1,3),(2,3)]
    assert all(dict(model.named_modules())[key] is value for key,value in before.items())
    def cancel(step,total):pipeline.cancel_requested=True
    with pytest.raises(IrisCancelled):pipeline._generate_txt2img_iris_3b(params,step_callback=cancel)
    assert all(dict(model.named_modules())[key] is value for key,value in before.items())
    assert next(model.parameters()).device.type=='cpu'


@pytest.mark.parametrize("algorithm",["loha","lokr"])
@pytest.mark.parametrize("strength",[0.,.35,1.,-0.4])
def test_decomposed_iris_targets_match_independent_dense_oracle(algorithm,strength):
    from core.adapters.reference import adapter_delta_weight,dora_effective_weight
    import torch.nn.functional as F
    trainer,_,_,_=fixture()
    trainer.adapter_algorithm=algorithm;trainer.weight_decompose=True;trainer.lora_dropout=0.
    adapter=Iris3BLoRAAdapter(trainer,4,6,torch.float32)
    layers={};adapter.apply_lora_to_unet(layers)
    for name,layer in layers.items():
        tensors=layer.branch_tensors()
        with torch.no_grad():
            for key,value in tensors.items():
                if key=="dora_scale":value.mul_(1.1)
                elif key!="alpha":value.normal_(std=.04)
        layer.set_adapter_strength(strength)
        source=torch.randn(2,3,layer.in_features)
        base=layer.original_module
        delta=adapter_delta_weight(algorithm,tensors,rank=4,alpha=float(layer.branch.alpha))
        expected_weight=dora_effective_weight(base.weight,delta,tensors["dora_scale"],strength=strength)
        torch.testing.assert_close(layer(source),F.linear(source,expected_weight,base.bias),rtol=2e-5,atol=2e-6,msg=name)

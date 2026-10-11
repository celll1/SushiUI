"""Packed Control region swaps retain frozen planes and learned artifacts."""
from copy import deepcopy
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_partition_swap_test import emulate_cuda_contract
from iris_3b_partition_packed_swap_test import packages,bytes_of


def sources(monkeypatch,format):
    import iris_3b_full_trainer_test as full
    import iris_3b_rewiring_test as topology
    import iris_3b_control_public_topology_test as inherited
    from core.models.iris_3b.loader import load_model,save_model
    from core.models.iris_3b.residual_unet import restore_topology
    original=full.setup
    packages(monkeypatch,format)
    def setup(*args,**kwargs):
        donor,data,root=original(*args,**kwargs);donor.cleanup()
        model,cfg,_=topology.fixture();save_model(model,cfg,root)
        return donor,data,root
    def saved(tmp_path,patch,profile):
        donor,data,root=setup(tmp_path,patch,'cpu_prefetch')
        model,cfg=load_model(root,dtype=torch.float32)
        _,_,spec=topology.fixture();restore_topology(model,spec)
        root=save_model(model,cfg,tmp_path/'base.safetensors')
        return root,data,deepcopy(spec)
    monkeypatch.setattr(full,'setup',setup)
    monkeypatch.setattr(inherited,'saved_base',saved)


def observe(monkeypatch,format):
    import iris_3b_control_runner_test as runner
    from core.models.iris_3b.training_quantization import packed_contract
    original=runner.runner_constructor;owners=[]
    def constructor(*args,**kwargs):
        owner,forwarded=original(*args,**kwargs);owners.append(owner)
        contract=packed_contract(owner.transformer)
        assert contract['formats']['fp8' if format.startswith('fp8') else format]>0
        train=owner.train
        def run(*args,**kwargs):
            frozen={key:bytes_of(value) for key,value in owner.transformer.state_dict().items()}
            before=deepcopy(owner.controlnet.state_dict())
            from core.training.losses.regularization import setup_regularization_losses
            from core.models.iris_3b.training_contract import CROP_LOSS_KEYS
            setup_regularization_losses(owner,owner.config)
            kwargs.update({key:owner.config[key] for key in CROP_LOSS_KEYS if key in owner.config})
            result=train(*args,**kwargs)
            for key,value in owner.transformer.state_dict().items():assert torch.equal(bytes_of(value),frozen[key]),key
            assert any(not torch.equal(value,owner.controlnet.state_dict()[key]) for key,value in before.items())
            from core.models.iris_3b.loader import load_model
            from core.models.iris_3b.control_artifacts import load_control
            states={module:module.training for model in (owner.transformer,owner.controlnet) for module in model.modules()}
            try:
                with torch.random.fork_rng(devices=[]),torch.no_grad():
                    owner.transformer.eval();owner.controlnet.eval()
                    image=torch.randn(1,3,16,24);condition=torch.rand_like(image);time=torch.tensor([200.])
                    encoding=owner.iris_3b_encoder.encode(['red fox'])
                    expected=owner.transformer(image,time,encoding.embeddings,y_mask=encoding.mask,
                        control_context=owner.controlnet.context(condition,strength=.7)).x
                    generated,_=load_model(owner.model_path,dtype=torch.float32);generated.eval()
                    checkpoint=owner.output_dir/f"public_step_{kwargs['total_steps']:06d}.safetensors"
                    control,_=load_control(checkpoint,generated,device='cpu',dtype=torch.float32);control.eval()
                    actual=generated(image,time,encoding.embeddings,y_mask=encoding.mask,
                        control_context=control.context(condition,strength=.7)).x
                    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
                    for key,value in generated.state_dict().items():assert torch.equal(bytes_of(value),frozen[key]),key
            finally:
                for module,training in states.items():module.training=training
            return result
        owner.train=run
        return owner,forwarded
    monkeypatch.setattr(runner,'runner_constructor',constructor)
    return owners


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('profile,folded',[('native',False),('native',True),('residual',False)])
def test_public_packed_control_region_repa_swap_resume(tmp_path,monkeypatch,format,kind,profile,folded):
    import iris_3b_control_runner_test as runner
    from iris_3b_partition_repa_test import test_actual_public_control_region_projector_resume as actual
    from iris_3b_partition_crop_loss_test import spy_actual_crop
    from iris_3b_partition_regularization_test import spy_regularizers
    crop_calls=spy_actual_crop(monkeypatch);regularizer_calls=spy_regularizers(monkeypatch,(32,32))
    sources(monkeypatch,format);owners=observe(monkeypatch,format)
    active=emulate_cuda_contract(monkeypatch);prepare=runner.prepare
    def swapped(*args,**kwargs):
        settings=dict(kwargs,blocks_to_swap=6,block_swap_h2d_only=False,gradient_checkpointing=True,
            regularization_type='both',snr_penalty_mode='abs',energy_penalty_mode='abs',crop_decode_loss_enable=True,crop_decode_loss_weight=.2,
            crop_decode_loss_metric='mse',crop_decode_loss_out_cells=8,crop_decode_loss_snr_range='')
        if folded:settings.update(blockskip_enable=True,blockskip_front=1,blockskip_back=0,repa_align_depth=1)
        return prepare(*args,**settings)
    monkeypatch.setattr(runner,'prepare',swapped)
    actual(tmp_path,monkeypatch,kind,profile)
    assert crop_calls and any(value>0 for value in crop_calls)
    assert all(values and any(value>0 for value in values) for values in regularizer_calls.values())
    assert len(owners)==2 and len(active)==(4 if kind=='standard' else 2)
    dtype=torch.int8 if format.startswith('int8') else torch.float8_e4m3fn if format=='fp8' else torch.float8_e5m2
    packed=[conductor for conductor in active if any(tensor.dtype==dtype for index in conductor.swappable
        for _,_,tensor in conductor._owned_tensors(conductor.layers[index]))]
    assert len(packed)==2
    assert all(conductor.blocks_to_swap==6 and conductor.engine.stats().acquire_misses>0 for conductor in active)
    assert all(not conductor.engine.active and not conductor._backward_seen for conductor in active)
    if kind=='standard':assert any(conductor.engine.stats().d2h_bytes>0 for conductor in active)
    else:assert all(conductor.engine.stats().d2h_bytes==0 for conductor in active)
    assert not torch.cuda.is_initialized()

"""Native clean heads share generation/training coordinates without an output R."""
import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from backend.tests.target_channel_io_test import make_model
from core.models.anima.clean_io_conversion import convert
from core.models.components.target_channel_io import predicts_clean,velocity_from_clean


class TextOnly(torch.nn.Module):
    def forward(self, source_hidden_states, target_input_ids=None, **kwargs):
        return source_hidden_states.clone()


def clean_model():
    model,_,_ = make_model(3,7,True)
    coefficient = torch.randn(28,128)*.02
    before = {name:p for name,p in model.named_parameters() if name.startswith('blocks.')}
    receipt = convert(model,coefficient)
    assert receipt['from_channels']==10 and receipt['to_channels']==7
    assert all(dict(model.named_parameters())[name] is p for name,p in before.items())
    model.llm_adapter = TextOnly()
    return model,coefficient


def arguments(batch=2):
    return dict(x=torch.randn(batch,7,1,8,12),timesteps=torch.tensor([.25,.75])[:batch],
                context=torch.randn(batch,3,32),padding_mask=torch.zeros(batch,1,8,12))


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_clean_head_matches_fitted_prototype_and_velocity_conversion(dtype):
    model,coefficient = clean_model()
    assert predicts_clean(model) and not hasattr(model.vae_latent_bridge,'output_noise')
    args = arguments()
    captured = {}
    hook = model.final_layer.linear.register_forward_pre_hook(lambda m,a:captured.update(hidden=a[0]))
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16,enabled=dtype!=torch.float32):
        raw = model(**args,return_clean_prediction=True)
        h = captured['hidden']
        expected = model.unpatchify(F.linear(h,coefficient[:,:64])).float()
        expected = expected+args['timesteps'].reshape(-1,1,1,1,1)*model.unpatchify(F.linear(h,coefficient[:,64:])).float()
        actual = model(**args)
    hook.remove()
    torch.testing.assert_close(raw,expected,atol=0,rtol=0)
    torch.testing.assert_close(actual,velocity_from_clean(raw,args['x'],args['timesteps']),atol=0,rtol=0)


def test_real_checkpoint_restores_clean_contract_and_rejects_output_R(tmp_path):
    from safetensors.torch import save_file
    from core.models.components.spatial_swap import artifact_metadata
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.anima.residual_unet import native_config
    model,_ = clean_model()
    args = arguments()
    with torch.no_grad():expected = model(**args)
    md = dict(artifact_metadata(model),transformer_config=json.dumps(native_config(model)))
    sd = {'net.'+name:value.detach().contiguous() for name,value in model.state_dict().items()}
    path = tmp_path/'clean.safetensors'
    save_file(sd,str(path),metadata=md)
    restored = load_anima_dit(str(path),dtype=torch.float32)
    assert predicts_clean(restored) and not hasattr(restored.vae_latent_bridge,'output_noise')
    assert all(torch.equal(value,restored.state_dict()[name]) for name,value in model.state_dict().items())
    with torch.no_grad():torch.testing.assert_close(restored(**args),expected,atol=5e-6,rtol=1e-5)
    sd['net.vae_latent_bridge.output_noise'] = torch.zeros(7,7,3,3)
    save_file(sd,str(path),metadata=md)
    with pytest.raises(ValueError,match='Codec-bound'):
        load_anima_dit(str(path),dtype=torch.float32)


@pytest.mark.parametrize('key,value',[('output_prediction','velocity'),('output_noise_disabled',False),('channel_io',None)])
def test_clean_declaration_rejects_ambiguous_output_contract(key,value):
    from core.models.components.latent_adapter import validate_declaration
    model,_ = clean_model()
    declaration = dict(model.vae_latent_bridge.declaration)
    declaration[key] = value
    with pytest.raises(ValueError):validate_declaration(declaration)


def test_clean_checkpoint_reswap_refuses_before_mutating_parameters():
    from core.models.anima.vae_alignment import initialize_swap
    model,_=clean_model()
    before=dict(model.named_parameters())
    with pytest.raises(ValueError,match='explicit clean-head recalibration'):
        initialize_swap(SimpleNamespace(transformer=model),object(),handler=object())
    assert all(dict(model.named_parameters())[name] is value for name,value in before.items())


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointed',[False,True])
def test_training_uses_clean_MSE_and_remains_finite_at_sigma_zero(dtype,checkpointed):
    from core.training.ops.anima_ops import train_step
    model,_ = clean_model()
    model.train()
    if checkpointed:model.enable_gradient_checkpointing()
    owner = SimpleNamespace(transformer=model,transformer_original=model,device=torch.device('cpu'),
        training_dtype=dtype,mixed_precision=dtype!=torch.float32,timestep_sampler=None,repa_enable=False,
        reconstruction_loss_weight=0.,config=dict(guidance_loss_weight=0.,crop_decode_loss_enable=False))
    clean = torch.randn(2,7,8,12).to(dtype)
    text = torch.randn(2,3,32)
    aux = dict(source_mask=torch.ones(2,3,dtype=torch.bool),t5_input_ids=torch.ones(2,3,dtype=torch.long),
               t5_attn_mask=torch.ones(2,3,dtype=torch.bool))
    observed = {}
    hook = model.register_forward_hook(lambda m,a,k,y:observed.update(prediction=y,kwargs=k),with_kwargs=True)
    loss,prediction_loss,reconstruction = train_step(owner,clean,text,aux,timesteps=torch.tensor([0.,.75]))
    hook.remove()
    assert observed['kwargs']['return_clean_prediction'] is True
    errors = (observed['prediction'].squeeze(2).float()-clean.float()).square()
    expected = errors.mean((1,2,3)).mean()
    torch.testing.assert_close(loss,expected,atol=0,rtol=0)
    torch.testing.assert_close(prediction_loss,expected.detach(),atol=0,rtol=0)
    torch.testing.assert_close(reconstruction,errors.mean().detach(),atol=0,rtol=0)
    loss.backward()
    assert model.vae_latent_bridge.output_time.grad.abs().sum()>0
    assert model.final_layer.linear.weight.grad.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    with pytest.raises(ValueError,match='positive sigma'):
        model(**dict(arguments(),timesteps=torch.tensor([0.,.75])))


def test_clean_training_never_consumes_teacher_decomposition():
    from core.training.ops.anima_ops import train_step
    model,_ = clean_model()
    owner = SimpleNamespace(transformer=model,transformer_original=model,device=torch.device('cpu'),
        training_dtype=torch.float32,mixed_precision=False,timestep_sampler=None,repa_enable=False,
        reconstruction_loss_weight=0.,config=dict(guidance_loss_weight=0.,crop_decode_loss_enable=False))
    clean = torch.randint(-4,5,(2,7,8,12)).float()/8
    noise = torch.randint(-4,5,clean.shape).float()/8
    sigma = torch.tensor([.25,.5]);level = sigma[:,None,None,None]
    delta = torch.ones_like(clean)/8
    text = torch.randn(2,3,32)
    aux = dict(source_mask=torch.ones(2,3,dtype=torch.bool),t5_input_ids=torch.ones(2,3,dtype=torch.long),
               t5_attn_mask=torch.ones(2,3,dtype=torch.bool))
    outputs=[];inputs=[];losses=[]
    def capture(m,a,k,y):
        outputs.append(y.detach().clone())
        inputs.append({key:value.detach().clone() if torch.is_tensor(value) else value for key,value in k.items()})
    hook=model.register_forward_hook(capture,with_kwargs=True)
    for x0,eps in ((clean,noise),(clean+delta,noise-(1-level)/level*delta)):
        owner._active_mnt_noise = eps
        loss,_,_=train_step(owner,x0,text,aux,timesteps=sigma)
        losses.append(float(loss.detach()))
    hook.remove()
    torch.testing.assert_close(inputs[0]['x'],inputs[1]['x'],atol=0,rtol=0)
    torch.testing.assert_close(outputs[0],outputs[1],atol=0,rtol=0)
    assert losses[0]!=losses[1]
    assert not {'clean','target','teacher','alignment_noise'} & inputs[0].keys()


def test_partitioned_clean_training_and_debug_use_native_clean_target(tmp_path,monkeypatch):
    from core.models.anima.partition_training import backward_regions,training_plan
    from core.models.anima import training_debug
    monkeypatch.setattr(training_debug,'queue_debug_previews',lambda *a,**k:None)
    model,_=clean_model();model.train()
    owner=SimpleNamespace(transformer=model,device=torch.device('cpu'),training_dtype=torch.float32,
        mixed_precision=False,reconstruction_loss_weight=0.,_current_epoch=0,_current_batch_position=0,
        config=dict(dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=2,
            dit_partition_halo_tokens=2,guidance_loss_weight=0.,crop_decode_loss_enable=False))
    clean=torch.randn(2,7,8,12);noise=torch.randn_like(clean);sigma=torch.tensor([0.,.75])
    text=torch.randn(2,3,32)
    aux=dict(source_mask=torch.ones(2,3,dtype=torch.bool),t5_input_ids=torch.ones(2,3,dtype=torch.long),
             t5_attn_mask=torch.ones(2,3,dtype=torch.bool))
    predictions=[]
    hook=model.register_forward_hook(lambda m,a,k,y:predictions.append((k['partition_box'],y.detach(),k['return_clean_prediction'])),with_kwargs=True)
    plan=training_plan(owner,clean)
    result=backward_regions(owner,clean=clean,noise=noise,sigma=sigma,prompt_embeds=text,anima_aux=aux,
                            plan=plan,backward_scale=1.,debug_save_path=tmp_path)
    hook.remove()
    expected=0.
    for region,(box,prediction,raw) in zip(plan.regions,predictions):
        assert raw is True and box==region.input
        core=region.core_in_input
        actual=prediction[:,:,0,2*core.top:2*core.bottom,2*core.left:2*core.right]
        target=clean[...,2*region.core.top:2*region.core.bottom,2*region.core.left:2*region.core.right]
        expected+=(actual-target).square().mean()*region.core.tokens/plan.full_tokens
    assert result[0]==pytest.approx(float(expected),rel=1e-6)
    assert model.vae_latent_bridge.output_time.grad.abs().sum()>0
    debug=torch.load(next(tmp_path.glob('*.pt')),weights_only=True)
    assert debug['prediction_target']=='sample' and torch.isfinite(debug['predicted_latent']).all()
    assert torch.count_nonzero(debug['predicted_velocity'])==0


def test_partitioned_generation_preserves_native_codec_geometry():
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    model,_=clean_model()
    context=dict(prompt_embeds=torch.randn(1,3,32),t5_input_ids=None,t5_attn_mask=None,source_mask=None)
    options=dict(anima_partition=dict(mode='manual',halo_tokens=2,layout=dict(axis='x',ratio=.5,first=None,second=None)))
    with torch.no_grad():
        result=ops.sample_txt2img(model,AnimaFlowMatchScheduler(),context,context,128,192,2,3.,
            torch.Generator().manual_seed(7),'cpu',torch.float32,spectrum_params=options)
    assert result.shape==(1,7,1,8,12) and torch.isfinite(result).all()
    assert options['anima_partition_actual']['regions']

"""One full-image teacher grid versus independently stitched core features."""
from copy import deepcopy
import pytest
import torch
import torch.nn.functional as F
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_repa_test import Teacher,targets
from iris_3b_training_test import fixture
from iris_3b_control_network_test import models
from core.models.iris_3b.partition import IrisPartitionInput
from core.models.iris_3b.partition_training import training_plan,backward_regions
from core.training.repa import RepaProjector
from core.training.ops.iris_3b_ops import prepare_training_pair


@pytest.mark.parametrize('profile',['native','residual','hybrid'])
@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('depth',[0,3])
@pytest.mark.parametrize('auxiliary',[False,True])
@pytest.mark.parametrize('scaled',[False,True])
def test_full_teacher_core_loss_and_all_gradients(profile,count,depth,auxiliary,scaled,kind=None):
    owner,ctx,_,_=fixture()
    owner.transformer=models(profile,True).requires_grad_(True).train()
    owner.iris_3b_config.model=owner.transformer.cfg
    owner.transformer._repa_tap_depth=depth
    owner.config=dict(dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=count,
        dit_partition_halo_tokens=2,dit_partition_gradient_checkpointing_blocks=1)
    owner.transformer.activation_checkpointing='full'
    owner.reconstruction_loss_weight=.35
    owner.repa_enable=True;owner.repa_weight=.6;owner.repa_size=16
    owner.repa_encoder=Teacher();owner.repa_projector=RepaProjector(owner.transformer.cfg.hidden_size,3,hidden=16)
    ensured=[];teacher_calls=[];metrics=[]
    owner._ensure_repa_on_device=lambda:ensured.append(True)
    handle=owner.repa_encoder.register_forward_hook(lambda *args:teacher_calls.append(True))
    owner.log_extra_metric=lambda name,value:metrics.append((name,value))
    owner.use_grad_scaler=scaled;owner._collect_concept_sample_loss=True
    class Scaler:
        def scale(self,value):return value*8
    owner.grad_scaler=Scaler()
    ctx.latents=torch.randn(2,3,16,24).requires_grad_()
    ctx.text_embeddings=ctx.text_embeddings.detach().requires_grad_()
    ctx.repa_pixels=ctx.latents.detach().clone()
    owner._active_mnt_noise=torch.randn_like(ctx.latents)
    if auxiliary:
        from core.training.losses.regularization import setup_regularization_losses
        owner.log_prefix='[REPA oracle]'
        setup_regularization_losses(owner,dict(regularization_type='both'))
    network=None
    if kind is not None:
        from core.models.iris_3b.standard_control import IrisStandardControl
        from core.models.iris_3b.control_network import IrisLLLiteControl
        owner.transformer.requires_grad_(False).eval()
        cls=IrisStandardControl if kind=='standard' else IrisLLLiteControl
        options=dict(init_from_base=True) if kind=='standard' else dict(rank=3)
        network=cls(owner.transformer,input_channels=4,conditioning_channels=5,**options)
        with torch.no_grad():
            for parameter in network.parameters():
                if parameter.requires_grad:parameter.add_(torch.randn_like(parameter)*.03)
        owner.controlnet=network
        from core.training.adapters.iris_3b_control_adapter import Iris3BControlAdapter
        owner.adapter=Iris3BControlAdapter(owner,kind,4)
        owner.config['training_method']='controlnet'
        ctx.condition_images=torch.rand(2,4,16,24,requires_grad=True);ctx.use_condition_images=True
    reference=deepcopy(owner.transformer);projector=deepcopy(owner.repa_projector)
    reference_network=deepcopy(network) if network is not None else None
    condition=ctx.condition_images.detach().clone().requires_grad_() if network is not None else None
    pixels=ctx.latents.detach().clone().requires_grad_();text=ctx.text_embeddings.detach().clone().requires_grad_()
    plan=training_plan(owner,ctx.latents);p=owner.transformer.cfg.patch_size
    noisy,time,noise,sigma=prepare_training_pair(owner,pixels,ctx.timesteps)
    crop=lambda x,box:x[...,p*box.top:p*box.bottom,p*box.left:p*box.right]
    canvas=torch.zeros_like(pixels)
    feature_canvas=torch.zeros(2,plan.full_height,plan.full_width,owner.transformer.cfg.hidden_size)
    for region in plan.regions:
        control=reference_network.context(condition,strength=1.) if network is not None else None
        output=reference(crop(noisy,region.input),time,text,y_mask=ctx.attention_mask,
            partition_input=IrisPartitionInput(plan.full_height,plan.full_width,region.input),
            capture=(depth+1,),control_context=control)
        box=region.core
        canvas[...,p*box.top:p*box.bottom,p*box.left:p*box.right]=crop(output.x,region.core_in_input)
        h,w=region.input.bottom-region.input.top,region.input.right-region.input.left
        tap=output.features[depth+1].reshape(2,h,w,-1);local=region.core_in_input
        feature_canvas[:,box.top:box.bottom,box.left:box.right]=tap[:,local.top:local.bottom,local.left:local.right]
    prediction_loss=(canvas-(noise-pixels)).square().mean()
    recon=(noisy-sigma*canvas-pixels).square().mean()
    alignment=1-(F.normalize(projector(feature_canvas.flatten(1,2)).float(),dim=-1)*
        F.normalize(targets(2,plan.full_height,plan.full_width),dim=-1)).sum(-1).mean()
    total=.65*prediction_loss+.35*recon+.6*alignment
    if auxiliary:
        for name in ['snr_regularization_loss','energy_regularization_loss']:
            total=total+getattr(owner,name)(noisy-sigma*canvas,pixels,sigma.flatten())
    scale=.37/2
    (total*scale*(8 if scaled else 1)).backward()
    actual=backward_regions(owner,ctx,plan=plan,backward_scale=scale)
    handle.remove()
    torch.testing.assert_close(torch.tensor(actual),torch.stack((total,prediction_loss,recon)).detach(),rtol=2e-5,atol=1e-7)
    torch.testing.assert_close(ctx.latents.grad,pixels.grad,rtol=3e-5,atol=2e-7)
    torch.testing.assert_close(ctx.text_embeddings.grad,text.grad,rtol=3e-5,atol=2e-7)
    pairs=[(owner.transformer,reference),(owner.repa_projector,projector)]
    if network is not None:
        pairs.append((network,reference_network))
        torch.testing.assert_close(ctx.condition_images.grad,condition.grad,rtol=3e-5,atol=2e-7)
    for left,right in pairs:
        for (name,a),(other,b) in zip(left.named_parameters(),right.named_parameters()):
            assert name==other and (a.grad is None)==(b.grad is None),name
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,rtol=3e-5,atol=2e-7,msg=name)
    assert ensured==teacher_calls==[True]
    assert all(p.grad is None for p in owner.repa_encoder.parameters())
    repa_metrics=[value for name,value in metrics if name=='repa_loss']
    assert repa_metrics==pytest.approx([float(alignment.detach())],abs=2e-7)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('profile',['native','residual','hybrid'])
@pytest.mark.parametrize('auxiliary',[False,True])
@pytest.mark.parametrize('scaled',[False,True])
def test_control_teacher_core_and_branch_gradients(kind,profile,auxiliary,scaled):
    test_full_teacher_core_loss_and_all_gradients(profile,4,0,auxiliary,scaled,kind=kind)


@pytest.mark.parametrize('method',['full','lora'])
@pytest.mark.parametrize('profile',['native','residual','hybrid'])
@pytest.mark.parametrize('depth',[0,3])
def test_actual_region_projector_owned_group_sidecar_and_resume(tmp_path,monkeypatch,method,profile,depth):
    from iris_3b_repa_test import test_shared_train_projector_group_sidecar_and_optimizer_resume as actual
    native_options=dict(dit_rewiring_mode='inherit',dit_rewiring_spec=None) if profile=='native' else {}
    actual(tmp_path,monkeypatch,method,profile=='hybrid',depth,'latest',partition_options=dict(
        dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=4,
        dit_partition_halo_tokens=2,regularization_type='both',crop_decode_loss_enable=True,
        crop_decode_loss_weight=.2,crop_decode_loss_metric='mse',crop_decode_loss_out_cells=8,**native_options))


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('profile',['native','residual','hybrid'])
def test_actual_public_control_region_projector_resume(tmp_path,monkeypatch,kind,profile):
    from iris_3b_full_trainer_test import setup
    from iris_3b_control_public_topology_test import saved_base
    from iris_3b_control_runner_test import prepare,runner_constructor
    from core.training import repa
    monkeypatch.setattr(repa,'assert_repa_teacher_fixed_resolution',lambda *a,**k:16)
    monkeypatch.setattr(repa,'load_repa_encoder',lambda *a,**k:(Teacher(),3,16))
    if profile=='native':
        donor,data,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    else:
        root,data,_=saved_base(tmp_path,monkeypatch,profile)
    output=tmp_path/'public'
    settings=dict(repa_enable=True,repa_encoder_source='siglip2',repa_siglip2_repo='tiny-test',
        repa_align_depth=0,repa_encoder_resolution=16,repa_weight=.6,repa_proj_lr_factor=2.,
        dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=4,
        dit_partition_halo_tokens=2,regularization_type='both',snr_penalty_mode='abs',energy_penalty_mode='abs',
        crop_decode_loss_enable=True,crop_decode_loss_weight=.2,crop_decode_loss_metric='mse',
        crop_decode_loss_out_cells=8,crop_decode_loss_snr_range='')
    from iris_3b_partition_crop_loss_test import spy_actual_crop
    from iris_3b_partition_regularization_test import spy_regularizers
    crop_calls=spy_actual_crop(monkeypatch);regularizer_calls=spy_regularizers(monkeypatch,(32,32))
    def run(trainer,steps):
        from core.training.losses.regularization import setup_regularization_losses
        from core.models.iris_3b.training_contract import CROP_LOSS_KEYS
        setup_regularization_losses(trainer,trainer.config)
        crop={key:trainer.config[key] for key in CROP_LOSS_KEYS if key in trainer.config}
        trainer.train([data],total_steps=steps,**options,**crop)
    process,train,network=prepare(root,output,'preprocessor','cpu_prefetch',control_type=kind,**settings)
    owner,_=runner_constructor(process,train,network,root,output)
    data.items[0]['reference_images']=[data.items[0]['image_path']]
    options=dict(num_epochs=4,batch_size=1,multi_noise_timesteps=2,gradient_accumulation_steps=2,
        save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode='cpu_prefetch',latent_encoding_mode='onthefly_gpu')
    before=deepcopy(owner.repa_projector.state_dict())
    try:
        run(owner,2)
        saved=deepcopy(owner.repa_projector.state_dict())
        saved_optimizer=deepcopy(owner.optimizer.state_dict())
        assert any(not torch.equal(before[key],value) for key,value in saved.items())
        groups=[group for group in owner.optimizer.param_groups if group.get('component')=='repa_projector']
        assert len(groups)==1
        assert {id(p) for p in groups[0]['params']}=={id(p) for p in owner.repa_projector.parameters()}
        checkpoint=output/'public_step_000002.safetensors'
        assert owner._is_complete_controlnet_checkpoint(checkpoint)
        process2,train2,network2=prepare(root,output,'preprocessor','cpu_prefetch',resume='latest',control_type=kind,**settings)
        resumed,_=runner_constructor(process2,train2,network2,root,output,resume='latest')
        loaded=[];original_load=resumed.load_optimizer_state
        def load(*args,**kwargs):
            result=original_load(*args,**kwargs)
            from iris_3b_control_text_training_test import close
            close(resumed.optimizer.state_dict(),saved_optimizer)
            loaded.append(result)
            return result
        monkeypatch.setattr(resumed,'load_optimizer_state',load)
        try:
            assert all(torch.equal(value,resumed.repa_projector.state_dict()[key]) for key,value in saved.items())
            run(resumed,4)
            assert loaded==[True]
            assert resumed._is_complete_controlnet_checkpoint(output/'public_step_000004.safetensors')
            assert crop_calls and any(value>0 for value in crop_calls)
            assert all(values and any(value>0 for value in values) for values in regularizer_calls.values())
        finally:resumed.cleanup()
    finally:owner.cleanup()


def test_profile_sums_projector_regions_without_losing_teacher_time(monkeypatch):
    from types import SimpleNamespace
    from core.training.base_trainer import BaseTrainer
    class Event:
        def __init__(self,ms):self.ms=ms
        def synchronize(self):pass
        def elapsed_time(self,end):return end.ms-self.ms
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda *a:0)
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda *a:0)
    metrics=[]
    owner=SimpleNamespace(_repa_profile_events=dict(teacher_forward=(Event(0),Event(7)),
        projector_region_0=(Event(10),Event(12)),projector_region_1=(Event(20),Event(23))),
        device='cpu',repa_profile_steps=2,log_prefix='[Profile]',
        log_extra_metric=lambda key,value:metrics.append((key,value)))
    BaseTrainer._finish_repa_profile_call(owner,0.,0.)
    assert dict(metrics)['repa_profile_projector_s']==pytest.approx(.005)
    assert dict(metrics)['repa_profile_teacher_forward_s']==pytest.approx(.007)


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('source',['canonical','legacy'])
def test_public_region_repa_settings_retained(tmp_path,monkeypatch,method,source):
    from iris_3b_partition_training_test import test_public_api_yaml_runner_contract_and_restore as public
    public(tmp_path,monkeypatch,method,source,stochastic_options=dict(repa_enable=True,
        repa_encoder_source='siglip2',repa_align_depth=0,repa_weight=.6,repa_proj_lr_factor=2.))

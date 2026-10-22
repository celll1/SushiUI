"""MOSS partition positions and replay gradients against independent tile graphs."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from core.models.moss_image.partition import Coordinates,MossPartitionAdapter,execute,training_plan
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.attention import install_attention
from moss_image_native_test import CONFIG

OPTIONS=dict(dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=2,
    dit_partition_halo_tokens=0,dit_partition_split_ratio_min=.35,dit_partition_split_ratio_max=.65,dit_partition_seed=91)


def owner(model,config):
    return SimpleNamespace(transformer=model,config=dict(OPTIONS,**config),device='cpu',use_fused_backward=False,
        fused_optimizer_groups=None,_current_epoch=2,_current_batch_position=3,_repa_tap_module=model)


def independent(model,states,times,text,mask,plan,*,repa=False):
    from core.models.moss_image.repa import capture
    result=torch.zeros_like(states);features=None
    for region in plan.regions:
        box,local=region.core,region.core_in_input;window=region.input
        with capture(model,len(states),repa):
            prediction=model(states[...,window.top:window.bottom,window.left:window.right],times,text,mask,
                partition=Coordinates(plan.full_height,plan.full_width,window)).sample
        core=prediction[...,local.top:local.bottom,local.left:local.right]
        result=result+F.pad(core,(box.left,plan.full_width-box.right,box.top,plan.full_height-box.bottom))
        if repa:
            feature=model._repa_tap_out.reshape(len(states),window.height,window.width,-1)
            core=feature[:,local.top:local.bottom,local.left:local.right].permute(0,3,1,2)
            current=F.pad(core,(box.left,plan.full_width-box.right,box.top,plan.full_height-box.bottom))
            features=current if features is None else features+current
            model._repa_tap_out=None
    return result,None if features is None else features.permute(0,2,3,1).flatten(1,2)


@pytest.mark.parametrize('height,width',[(4,6),(5,7),(3,8)])
@pytest.mark.parametrize('length',[1,5])
def test_partition_rope_is_exact_global_slice(height,width,length):
    from core.training.partition import PartitionBox
    model=MOSSImageTransformer(**CONFIG)
    full=model.rope(height,width,length,'cpu');box=PartitionBox(1,1,height,width-1)
    local=model.rope(box.height,box.width,length,'cpu',partition=Coordinates(height,width,box))
    image=full[:,:height*width].reshape(1,height,width,-1)[:,box.top:box.bottom,box.left:box.right].reshape(1,-1,full.shape[-1])
    torch.testing.assert_close(local,torch.cat((image,full[:,height*width:]),1),atol=0,rtol=0)


class DropLinear(torch.nn.Linear):
    def forward(self,x):return F.linear(F.dropout(x,.25,self.training),self.weight,self.bias)


@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('halo',[0,8])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('dropout',[False,True])
def test_partition_prediction_and_all_gradients_match_tile_graph(count,halo,checkpointing,dropout):
    torch.manual_seed(32);model=MOSSImageTransformer(**CONFIG).train()
    if dropout:
        current=model.layers[0].proj.ffn_up_gate
        replacement=DropLinear(current.in_features,current.out_features,bias=current.bias is not None)
        replacement.load_state_dict(current.state_dict());model.layers[0].proj.ffn_up_gate=replacement
    model.gradient_checkpointing=checkpointing;reference=deepcopy(model)
    install_attention(model,'native',training=True);install_attention(reference,'native',training=True)
    trainer=owner(model,dict(dit_partition_fixed_count=count,dit_partition_halo_tokens=halo,dit_partition_gradient_checkpointing_blocks=1))
    states=torch.randn(2,8,4,6,requires_grad=True);text=torch.randn(2,5,16,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    other=[value.detach().clone().requires_grad_() for value in (states,times,text)]
    mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    saved=[]
    def keep(value):saved.append(value);return value
    rng=torch.get_rng_state()
    with torch.autograd.graph.saved_tensors_hooks(keep,lambda value:value):actual=execute(trainer,states,times,text,mask)
    after=torch.get_rng_state();roots={value.data_ptr() for value in (states,times,text,mask)}
    assert saved and all(value.numel()==0 or value.data_ptr() in roots for value in saved)
    objective=lambda value:value.square().mean()+value.float().mean().square()+value.float().var(unbiased=False)*.3
    objective(actual).backward();assert torch.equal(after,torch.get_rng_state())
    torch.set_rng_state(rng);expected,_=independent(reference,other[0],other[1],other[2],mask,training_plan(trainer,states))
    objective(expected).backward()
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=1e-5)
    for left,right in zip((states,times,text),other):torch.testing.assert_close(left.grad,right.grad,atol=2e-6,rtol=1e-4)
    for (name,left),(other_name,right) in zip(model.named_parameters(),reference.named_parameters()):
        assert name==other_name
        torch.testing.assert_close(left.grad,right.grad,atol=2e-6,rtol=1e-4,msg=name)
    if halo==8 and not dropout:
        with torch.no_grad():torch.testing.assert_close(actual,reference(states.detach(),times.detach(),text.detach(),mask).sample,atol=2e-6,rtol=1e-5)
    assert not hasattr(model,'_training_gradient_checkpointing_blocks')


@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('halo',[0,8])
def test_partition_repa_feature_and_gradient_match_global_feature_objective(count,halo):
    from core.models.moss_image.repa import capture
    torch.manual_seed(43);model=MOSSImageTransformer(**CONFIG).train();reference=deepcopy(model)
    for current in (model,reference):current._repa_tap_depth=0;install_attention(current,'native',training=True)
    trainer=owner(model,dict(dit_partition_fixed_count=count,dit_partition_halo_tokens=halo))
    image=torch.randn(2,8,4,6);text=torch.randn(2,5,16);times=torch.tensor([200.,600.]);mask=torch.ones(2,5,dtype=torch.bool)
    with capture(model,2,True) as state:actual=execute(trainer,image,times,text,mask)
    feature=model._repa_tap_out;model._repa_tap_out=None
    assert state.grid==(4,6)
    loss=lambda prediction,tap:prediction.square().mean()+tap.float().var(1,unbiased=False).mean()*.1
    loss(actual,feature).backward()
    expected,target=independent(reference,image,times,text,mask,training_plan(trainer,image),repa=True)
    loss(expected,target).backward()
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=1e-5);torch.testing.assert_close(feature,target,atol=2e-6,rtol=1e-5)
    for (name,left),(_,right) in zip(model.named_parameters(),reference.named_parameters()):
        torch.testing.assert_close(left.grad,right.grad,atol=2e-6,rtol=1e-4,msg=name)


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('role',['dit','bridge','text','joint'])
@pytest.mark.parametrize('count',[2,4])
def test_partition_actual_relora_continuation(tmp_path,monkeypatch,packed,role,count):
    import moss_image_relora_accumulation_test as shared
    from moss_image_frozen_caption_relora_test import source
    monkeypatch.setattr(shared,'saved_components',lambda root:source(root,'native',packed=packed))
    if count==4:
        original_train=shared.train
        monkeypatch.setattr(shared,'train',lambda *args,**kwargs:original_train(*args,**dict(kwargs,base_resolutions=[64])))
    shared.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,role,2,3,4,
        extra=dict(OPTIONS,dit_partition_fixed_count=count,dit_partition_halo_tokens=1,
            dit_partition_gradient_checkpointing_blocks=1,full_finetune_dequantize_int8_base=packed))


@pytest.mark.parametrize('method',['lora','full'])
@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,3,1),(2,4,8,2)])
def test_partition_shared_trainer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint,
        regularization_options=dict(OPTIONS,dit_partition_fixed_count=4,dit_partition_gradient_checkpointing_blocks=1))


def test_partition_full_qwen_language_continuation(tmp_path,monkeypatch):
    import moss_image_full_text_test as shared
    original=shared.owner
    monkeypatch.setattr(shared,'owner',lambda *args,**kwargs:original(*args,**dict(OPTIONS,**kwargs)))
    shared.test_full_text_optimizer_and_weights_continue(tmp_path,True,2,4,8,4)


def test_partition_control_continuation(tmp_path,monkeypatch):
    from moss_image_control_training_test import test_control_shared_dataset_and_continuation
    test_control_shared_dataset_and_continuation(tmp_path,monkeypatch,2,4,8,2,regularization_options=OPTIONS)


@pytest.mark.parametrize('metric',['mse','l1','ycbcr_dc'])
@pytest.mark.parametrize('guidance_mode',['blend','stochastic'])
@pytest.mark.parametrize('repa',[False,True])
def test_partition_global_auxiliary_loss_and_gradients_match_independent_graph(tmp_path,monkeypatch,metric,guidance_mode,repa):
    from moss_image_crop_decode_test import fixture
    from core.training.ops.moss_image_ops import train_step
    from core.models.moss_image.regularization import configure as configure_regularization
    from moss_image_repa_test import configure as configure_repa
    import core.models.moss_image.partition as partition
    from core.models.moss_image.repa import current_capture,accept_partition_capture
    actual,ctx,noise=fixture(tmp_path/'actual');reference,_,_=fixture(tmp_path/'reference')
    reference.transformer.load_state_dict(actual.transformer.state_dict());reference.vae.load_state_dict(actual.vae.state_dict())
    for trainer in (actual,reference):
        trainer.config.update(OPTIONS,dit_partition_fixed_count=4,guidance_loss_weight=.5,guidance_loss_scale=2.5,
            guidance_loss_mix_mode=guidance_mode,regularization_type='both',snr_regularization_weight=.02,energy_regularization_weight=.03)
        trainer.reconstruction_loss_weight=.3;trainer.crop_decode_loss_metric=metric;trainer._active_mnt_noise=noise
        trainer._guidance_null_encoding=(torch.zeros(5,256),torch.ones(5,dtype=torch.bool))
        configure_regularization(trainer,trainer.config)
        if repa:configure_repa(trainer)
    if repa:
        reference.repa_projector.load_state_dict(actual.repa_projector.state_dict());ctx.repa_pixels=torch.rand(3,3,16,24)*2-1
    rng=torch.get_rng_state();loss,pred,recon=train_step(actual,ctx);loss.backward()
    def graph(trainer,states,times,text,mask,**kwargs):
        enabled=current_capture(trainer.transformer) is not None
        prediction,features=independent(trainer.transformer,states,times,text,mask,training_plan(trainer,states),repa=enabled)
        if enabled:accept_partition_capture(trainer.transformer,features,*states.shape[-2:])
        return prediction.float()
    monkeypatch.setattr(partition,'execute',graph)
    torch.set_rng_state(rng);expected,wanted_pred,wanted_recon=train_step(reference,ctx);expected.backward()
    torch.testing.assert_close(loss,expected,atol=3e-6,rtol=1e-5)
    torch.testing.assert_close(pred,wanted_pred,atol=3e-6,rtol=1e-5);torch.testing.assert_close(recon,wanted_recon,atol=3e-6,rtol=1e-5)
    for (name,left),(_,right) in zip(actual.transformer.named_parameters(),reference.transformer.named_parameters()):
        torch.testing.assert_close(left.grad,right.grad,atol=4e-6,rtol=2e-4,msg=name)
    if repa:
        for left,right in zip(actual.repa_projector.parameters(),reference.repa_projector.parameters()):
            torch.testing.assert_close(left.grad,right.grad,atol=4e-6,rtol=2e-4)
    assert all(parameter.grad is None for parameter in actual.vae.parameters())


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('mode',['fixed','token_threshold'])
@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_partition_create_edit_yaml(tmp_path,monkeypatch,packed,mode,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_frozen_caption_relora_test import source
    root=tmp_path/'source';source(root,'native',packed=packed)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,model_path_override=str(root/'base'),
        extra_training_options=dict(OPTIONS,dit_partition_mode=mode,dit_partition_fixed_count=4,
            dit_partition_halo_tokens=1,dit_partition_full_frame_max_tokens=3,dit_partition_profile=True,
            dit_partition_gradient_checkpointing_blocks=1,full_finetune_dequantize_int8_base=packed if method in ('full_finetune','relora') else False))


@pytest.mark.parametrize('method',['lora','full'])
def test_partition_real_repa_projector_continuation(tmp_path,monkeypatch,method):
    from moss_image_repa_test import stub_teacher,OPTIONS as REPA
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    stub_teacher(monkeypatch)
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,2,4,8,2,
        regularization_options=dict(OPTIONS,**REPA))
    from safetensors.torch import load_file
    expected=load_file(str(next((tmp_path/'baseline/run').glob('*step_000008.repa.safetensors'))))
    actual=load_file(str(next((tmp_path/'resumed/run').glob('*step_000008.repa.safetensors'))))
    for key,value in expected.items():torch.testing.assert_close(actual[key],value,atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('kind',['snr','energy','both'])
def test_partition_regularization_continuation(tmp_path,monkeypatch,kind):
    from moss_image_regularization_test import OPTIONS as REG,capture_metrics,assert_metrics
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    capture_metrics(monkeypatch)
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'lora',2,4,8,2,
        regularization_options=dict(OPTIONS,**dict(REG,regularization_type=kind)))


@pytest.mark.parametrize('profile',['parent','parent_hybrid'])
def test_partition_parent_source_passes_header_preflight(tmp_path,monkeypatch,profile):
    from moss_image_frozen_caption_relora_test import source
    from core.models.moss_image import loader
    from core.training.lora_trainer import LoRATrainer
    source(tmp_path,profile)
    def forbidden(*args,**kwargs):raise RuntimeError('Parent partition header accepted before weight load')
    monkeypatch.setattr(loader,'load_components',forbidden)
    with pytest.raises(RuntimeError,match='Parent partition header accepted'):
        LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',mixed_precision=False,train_config=OPTIONS)


@pytest.mark.parametrize('change',[dict(dit_partition_training_enabled=1),dict(dit_partition_mode='bad'),
    dict(dit_partition_fixed_count=3),dict(dit_rewiring_spec={}),dict(dit_rewiring_mode='configure'),dict(dit_partition_halo_tokens=-1),dict(dit_partition_split_ratio_min=.6),
    dict(dit_partition_split_ratio_max=float('nan')),dict(dit_partition_seed=True),dict(dit_partition_profile='true'),
    dict(blocks_to_swap=1),dict(tread_enable=True,tread_drop_ratio=1),dict(blockskip_enable=True,blockskip_front=-1),dict(block_skip_rate=.5),
    dict(dit_partition_global_adapter_enabled=1),dict(dit_partition_gradient_checkpointing_blocks=True),
    dict(dit_partition_gradient_checkpointing_blocks=3)])
def test_invalid_partition_contract_refused(change):
    from core.models.moss_image.partition import validate
    from core.models.moss_image.training_options import preflight_training
    config=dict(OPTIONS,**change)
    with pytest.raises(ValueError):
        validate(config,depth=2)
        preflight_training(config,method='lora')


@pytest.mark.parametrize('shape,count',[( (1,1),1),((1,4),2),((2,2),4),((2,3),4)])
def test_threshold_respects_minimum_grid(shape,count):
    from core.models.moss_image.partition import region_count
    trainer=owner(MOSSImageTransformer(**CONFIG),dict(dit_partition_mode='token_threshold',dit_partition_full_frame_max_tokens=1))
    assert region_count(trainer,torch.zeros(1,8,*shape))==count
    if count>1:assert len(training_plan(trainer,torch.zeros(1,8,*shape)).regions)==count


@pytest.mark.parametrize('halo',[0,1,3])
def test_odd_packed_grid_plan_has_exact_coverage_and_halo(halo):
    adapter=MossPartitionAdapter();plan=adapter.build_fixed_plan(5,7,count=4,halo=halo,seed=17)
    owner=torch.zeros(5,7,dtype=torch.int)
    for region in plan.regions:
        box=region.core;owner[box.top:box.bottom,box.left:box.right]+=1
        assert region.input==box.expand(halo,full_height=5,full_width=7)
    assert torch.equal(owner,torch.ones_like(owner))
    assert plan==adapter.build_fixed_plan(5,7,count=4,halo=halo,seed=17)


@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,3,1),(2,4,8,2)])
def test_partition_outpaint_continuation_and_native_previews(tmp_path,monkeypatch,mnt,gas,total,checkpoint):
    import moss_image_control_outpaint_training_test as shared
    original=shared.owner
    def owner(*args,**kwargs):
        config=dict(OPTIONS,**kwargs.pop('train_config',{}))
        return original(*args,**kwargs,train_config=config)
    monkeypatch.setattr(shared,'owner',owner)
    shared.test_real_outpaint_training_resume_and_preview(tmp_path,mnt,gas,total,checkpoint,True,'native')


@pytest.mark.parametrize('legacy',[False,True])
def test_partition_aliases_and_other_architecture_halo_contract(tmp_path,legacy):
    from moss_image_loader_test import saved_components
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import _build_train_section
    from api.param_defaults import TRAINING_DEFAULTS as D
    saved_components(tmp_path)
    fields={('qwen_partition_'+key.removeprefix('dit_partition_')) if legacy else key:value for key,value in dict(OPTIONS,dit_partition_halo_tokens=1).items()}
    request=TrainingRunCreateRequest(base_model_path=str(tmp_path/'base'),training_method='lora',dataset_configs=[dict(dataset_id=1)],**fields)
    assert request.dit_partition_halo_tokens==1 and request.dit_partition_training_enabled
    with pytest.raises(ValueError,match='conflicts'):
        TrainingRunCreateRequest(base_model_path=str(tmp_path/'base'),training_method='lora',dataset_configs=[dict(dataset_id=1)],
            dit_partition_training_enabled=False,qwen_partition_training_enabled=True)
    config=_build_train_section(request.model_dump(),total_steps=request.total_steps,epochs=request.epochs,
        train_unet=request.train_unet,train_text_encoder=request.train_text_encoder)
    assert config['dit_partition_halo_tokens']==1
    with pytest.raises(ValueError,match='must be even'):
        TrainingRunCreateRequest(base_model_path='anima.safetensors',training_method='lora',dataset_configs=[dict(dataset_id=1)],dit_partition_halo_tokens=1)


@pytest.mark.parametrize('role',['dit','bridge','text','joint'])
@pytest.mark.parametrize('count',[2,4])
def test_packed_partition_replay_matches_independent_factor_gradients(tmp_path,role,count):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_relora_accumulation_test import owner as make_owner
    source(tmp_path,'native',packed=True)
    extra=dict(OPTIONS,dit_partition_fixed_count=count,dit_partition_halo_tokens=1,full_finetune_dequantize_int8_base=True)
    actor=make_owner(tmp_path,tmp_path/'actual',role,gas=1,extra=extra)
    reference=make_owner(tmp_path,tmp_path/'reference',role,gas=1,extra=extra)
    with torch.no_grad():
        for layer in actor.lora_layers.values():layer.lora_up.weight.normal_(std=.02)
    reference.transformer.load_state_dict(actor.transformer.state_dict())
    image=torch.randn(2,8,2,3);times=torch.tensor([200.,600.]);text=torch.randn(2,5,256,requires_grad=True)
    other=text.detach().clone().requires_grad_();mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    actual=execute(actor,image,times,text,mask);actual.square().mean().backward()
    expected,_=independent(reference.transformer,image,times,other,mask,training_plan(actor,image));expected.square().mean().backward()
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=1e-5)
    torch.testing.assert_close(text.grad,other.grad,atol=3e-6,rtol=1e-4)
    for (name,left),(_,right) in zip(actor.transformer.named_parameters(),reference.transformer.named_parameters()):
        torch.testing.assert_close(left.grad,right.grad,atol=3e-6,rtol=1e-4,msg=name)


@pytest.mark.parametrize('method',['lora','full'])
@pytest.mark.parametrize('text',[False,True])
def test_bf16_partition_per_mnt_cfg_and_resume(tmp_path,monkeypatch,method,text):
    from moss_image_cfg_mnt_test import test_actual_per_mnt_conditioning_and_resume
    test_actual_per_mnt_conditioning_and_resume(tmp_path,monkeypatch,method,text,'onthefly_gpu' if text else 'swap_onthefly',
        dtype='bf16',config_changes=OPTIONS)


def test_partition_concept_exposures_and_live_text_resume(tmp_path,monkeypatch):
    from moss_image_concept_training_test import test_real_concept_exposures_and_resume
    test_real_concept_exposures_and_resume(tmp_path,monkeypatch,'lora','onthefly_gpu',True,text=True,config_changes=OPTIONS)


@pytest.mark.parametrize('damage',[None,'halo','seed','count','checkpoint','recipe'])
@pytest.mark.parametrize('checkpoint',[1,4])
def test_partition_resume_recipe_binds_execution(tmp_path,monkeypatch,damage,checkpoint):
    import shutil
    from moss_image_loader_test import saved_components
    from moss_image_relora_accumulation_test import owner as make_owner
    from moss_image_control_training_test import dataset,train
    from core.training.ops import moss_image_ops
    from core.training.checkpoint_runtime import RUNTIME_KEY
    saved_components(tmp_path);extra=dict(OPTIONS,dit_partition_gradient_checkpointing_blocks=1)
    baseline=make_owner(tmp_path,tmp_path/'baseline'/'run','joint',gas=3,every=2,extra=extra)
    data=dataset(tmp_path);options=dict(total_steps=9,num_epochs=6,multi_noise_timesteps=1,gradient_accumulation_steps=3,
        save_every_n_steps=1,max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20,text_encoding_mode=baseline.config['text_encoding_mode'])
    train(baseline,data,**options)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    files=list(baseline.output_dir.glob(f'*step_{checkpoint:06d}*'));assert files
    for file in files:shutil.copy2(file,folder/file.name)
    if damage=='recipe':
        path=next(folder.glob('*_optimizer.pt'));state=torch.load(path,map_location='cpu',weights_only=False)
        state[RUNTIME_KEY]['recipe'].pop('partition_training');torch.save(state,path)
    elif damage:
        key,value={'halo':('dit_partition_halo_tokens',2),'seed':('dit_partition_seed',12),
            'count':('dit_partition_fixed_count',4),'checkpoint':('dit_partition_gradient_checkpointing_blocks',2)}[damage]
        extra[key]=value
    if damage:
        def forbidden(*args,**kwargs):raise AssertionError('Changed partition recipe reached training')
        monkeypatch.setattr(moss_image_ops,'train_step',forbidden)
        with pytest.raises(ValueError):
            restored=make_owner(tmp_path,folder,'joint',gas=3,every=2,extra=extra,resume='latest')
            train(restored,data,'latest',**options)
    else:
        restored=make_owner(tmp_path,folder,'joint',gas=3,every=2,extra=extra,resume='latest')
        train(restored,data,'latest',**options)
        for module in ('transformer','text_encoder'):
            for key,value in getattr(baseline,module).state_dict().items():
                torch.testing.assert_close(value,getattr(restored,module).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
        expected,actual=baseline.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state']
        assert expected.keys()==actual.keys()
        for slot,items in expected.items():
            for key,value in items.items():
                if torch.is_tensor(value):torch.testing.assert_close(value,actual[slot][key],atol=1e-6,rtol=1e-6)
                else:assert value==actual[slot][key]


@pytest.mark.parametrize('phase',['forward','backward'])
def test_partition_failure_restores_capture_checkpoint_scope_and_replay_rng(phase):
    from core.models.moss_image.repa import capture,current_capture
    model=MOSSImageTransformer(**CONFIG).train();model._repa_tap_depth=0;model._training_gradient_checkpointing_blocks=2
    trainer=owner(model,dict(dit_partition_gradient_checkpointing_blocks=1))
    image=torch.randn(2,8,4,6);text=torch.randn(2,5,16);times=torch.tensor([200.,600.]);mask=torch.ones(2,5,dtype=torch.bool)
    failed={'enabled':phase=='forward'}
    def hook(*args):
        if failed['enabled']:raise RuntimeError('partition test failure')
    handle=model.layers[0].register_forward_hook(hook)
    before={key:value.clone() for key,value in model.state_dict().items()}
    try:
        if phase=='forward':
            with pytest.raises(RuntimeError,match='partition test failure'),capture(model,2,True):execute(trainer,image,times,text,mask)
        else:
            with capture(model,2,True):prediction=execute(trainer,image,times,text,mask)
            feature=model._repa_tap_out;model._repa_tap_out=None;failed['enabled']=True
            rng=torch.get_rng_state()
            with pytest.raises(RuntimeError,match='partition test failure'):(prediction.square().mean()+feature.square().mean()).backward()
            assert torch.equal(rng,torch.get_rng_state())
        assert model._training_gradient_checkpointing_blocks==2 and current_capture(model) is None
        assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
        model.zero_grad(set_to_none=True);failed['enabled']=False
        with capture(model,2,True):prediction=execute(trainer,image,times,text,mask)
        feature=model._repa_tap_out;model._repa_tap_out=None
        (prediction.square().mean()+feature.square().mean()).backward()
        assert model._training_gradient_checkpointing_blocks==2 and current_capture(model) is None
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    finally:handle.remove()


@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('method',['grad','backward'])
def test_partition_preserves_whole_objective_parameter_hooks_and_grad_api(count,method):
    torch.manual_seed(19);model=MOSSImageTransformer(**CONFIG).train();model.enable_gradient_checkpointing()
    reference=deepcopy(model)
    for current in (model,reference):install_attention(current,'native',training=True)
    trainer=owner(model,dict(dit_partition_fixed_count=count))
    image=torch.randn(2,8,4,6);text=torch.randn(2,5,16);times=torch.tensor([300.,700.]);mask=torch.ones(2,5,dtype=torch.bool)
    calls=[0,0]
    def hook(index):
        def apply(gradient):calls[index]+=1;return gradient.clamp(-1e-4,1e-4)
        return apply
    handles=[model.video_embedder.weight.register_hook(hook(0)),reference.video_embedder.weight.register_hook(hook(1))]
    try:
        actual=execute(trainer,image,times,text,mask)
        expected,_=independent(reference,image,times,text,mask,training_plan(trainer,image))
        if method=='grad':
            observed=torch.autograd.grad(actual.square().mean(),tuple(model.parameters()),allow_unused=True)
            wanted=torch.autograd.grad(expected.square().mean(),tuple(reference.parameters()),allow_unused=True)
        else:
            actual.square().mean().backward();expected.square().mean().backward()
            observed=[p.grad for p in model.parameters()];wanted=[p.grad for p in reference.parameters()]
        assert calls==[1,1]
        for left,right in zip(observed,wanted):torch.testing.assert_close(left,right,atol=2e-6,rtol=1e-4)
    finally:
        for handle in handles:handle.remove()


@pytest.mark.parametrize('profile',['refiner','alignment'])
def test_saved_codec_header_checks_partition_before_component_load(tmp_path,monkeypatch,profile):
    if profile=='refiner':
        from moss_image_local_refiner_test import saved
        _,path,_,_=saved(tmp_path)
    else:
        from moss_image_training_public_test import package
        from moss_image_vae_swap_test import target_codec,dataset
        from moss_image_control_training_test import train
        from core.training.full_parameter_trainer import FullParameterTrainer
        from core.models.moss_image.training_options import artifact_topology
        package(tmp_path);target=target_codec(tmp_path,16,3)
        trainer=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'alignment'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,train_config=dict(seed=17,bundle_vae=True,
                vae_swap_source='file:'+str(target),vae_swap_token_policy='target_native',
                vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128))
        train(trainer,dataset(tmp_path),total_steps=1,multi_noise_timesteps=1,save_every_n_steps=1)
        path=next(trainer.output_dir.glob('*step_000001.safetensors'))
        assert artifact_topology(path) is None
    from core.models.moss_image import loader
    from core.training.lora_trainer import LoRATrainer
    def forbidden(*args,**kwargs):raise RuntimeError('Saved codec header accepted before component loading')
    monkeypatch.setattr(loader,'load_components',forbidden)
    with pytest.raises(ValueError if profile=='refiner' else RuntimeError,match='local refiner' if profile=='refiner' else 'Saved codec header accepted'):
        LoRATrainer(model_path=str(path),output_dir=str(tmp_path/'refused'),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',lora_dtype='fp32',mixed_precision=False,train_config=dict(OPTIONS,bundle_vae=True))


def test_partition_debug_receipt_tracks_tiles_and_clears_full_frame_fallback(tmp_path):
    from dataclasses import replace
    from moss_image_crop_decode_test import fixture
    from core.training.ops.moss_image_ops import train_step
    from core.models.moss_image.training_debug import flush
    owner,ctx,noise=fixture(tmp_path/'source');owner.crop_decode_loss_enable=False
    owner.config.update(OPTIONS,dit_partition_mode='token_threshold',dit_partition_full_frame_max_tokens=2)
    first=replace(ctx,debug_save_path=tmp_path/'tiled')
    train_step(owner,first)[0].backward();flush(owner)
    saved=torch.load(next((tmp_path/'tiled').glob('*.pt')),map_location='cpu',weights_only=True)
    receipt=saved['partition_training']
    assert receipt['format']=='moss-partition-receipt-v1' and receipt['attention_scope']=='tile_joint_caption'
    assert receipt['full_shape']==[2,2] and len(receipt['regions'])==2
    owner.transformer.zero_grad(set_to_none=True);owner._active_mnt_noise=noise[...,:1,:]
    second=replace(ctx,latents=ctx.latents[...,:1,:],debug_save_path=tmp_path/'full')
    train_step(owner,second)[0].backward();flush(owner)
    saved=torch.load(next((tmp_path/'full').glob('*.pt')),map_location='cpu',weights_only=True)
    assert 'partition_training' not in saved and owner._moss_partition_last_receipt is None

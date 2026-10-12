"""Iris region objective oracle and actual shared-trainer continuation."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_training_test import fixture
from core.models.iris_3b.partition_training import training_plan,backward_regions,region_count,config_value
from core.models.iris_3b.partition import IrisPartitionInput
from core.models.iris_3b.vendor.flow.transport import RectifiedFlow
from core.training.arch.base_arch import TrainStepContext


@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('halo',[0,2])
@pytest.mark.parametrize('weight',[0.,.35,1.])
def test_core_weighted_loss_all_parameter_and_bridge_gradients(count,halo,weight,monkeypatch,skip_kwargs=None,regularization_options=None,crop_options=None,crop_oracle=None,canvas_shape=None):
    owner,ctx,_,_=fixture()
    owner.config=dict(dit_partition_training_enabled=True,dit_partition_mode='fixed',
        dit_partition_fixed_count=count,dit_partition_halo_tokens=halo,dit_partition_profile=True,
        dit_partition_gradient_checkpointing_blocks=0)
    if skip_kwargs and 'tread_config' in skip_kwargs:
        owner.tread_config=skip_kwargs['tread_config']
        owner.config.update(tread_enable=True,tread_drop_ratio=owner.tread_config['drop_ratio'],
            tread_start_block=owner.tread_config['start_block'],tread_end_block=owner.tread_config['end_block'])
    if skip_kwargs and 'blockskip_config' in skip_kwargs:
        owner.blockskip_config=skip_kwargs['blockskip_config']
        owner.config.update(owner.blockskip_config)
    if skip_kwargs and 'block_skip_config' in skip_kwargs:
        owner.block_skip_config=skip_kwargs['block_skip_config']
        owner.config.update(block_skip_rate=owner.block_skip_config['skip_rate'],
            block_skip_protect_start=owner.block_skip_config['protect_start'],
            block_skip_protect_end=owner.block_skip_config['protect_end'])
    owner.transformer._training_gradient_checkpointing_blocks=1
    if regularization_options:
        from core.training.losses.regularization import setup_regularization_losses
        owner.config.update(regularization_options);owner.log_prefix='[Oracle]'
        setup_regularization_losses(owner,owner.config)
    owner.reconstruction_loss_weight=weight
    owner.mixed_precision=False;owner.use_grad_scaler=False;owner._collect_concept_sample_loss=True
    ctx.latents=torch.randn(2,3,*(canvas_shape or (16,24))).clamp(-1,1)
    if crop_options:
        owner.config.update(crop_options);owner.vae=None
        for key,value in crop_options.items():setattr(owner,key,value)
        owner._crop_metrics={};owner.log_extra_metric=lambda key,value:owner._crop_metrics.__setitem__(key,value)
    ctx.text_embeddings=ctx.text_embeddings.detach().clone().requires_grad_()
    ctx.timesteps=torch.tensor([.2,.7])
    reference=deepcopy(owner.transformer);other_text=ctx.text_embeddings.detach().clone().requires_grad_()
    noise=torch.randn_like(ctx.latents);calls=[]
    def noise_once(trainer,images):
        calls.append(tuple(images.shape));return noise.clone()
    monkeypatch.setattr('core.training.ops.iris_3b_ops.training_noise_like',noise_once)
    plan=training_plan(owner,ctx.latents)
    patch=owner.iris_3b_config.model.patch_size
    flow=RectifiedFlow(owner.iris_3b_config.flow,tokens=ctx.latents.shape[-2]*ctx.latents.shape[-1]//patch**2)
    indices=(ctx.timesteps*owner.iris_3b_config.flow.num_train_timesteps).long()
    noisy,time=flow.schedule.add_noise(ctx.latents,noise,indices)
    sigma=flow.schedule.sigma_at(indices).view(-1,1,1,1);target=noise-ctx.latents
    totals=torch.zeros(3);pred_items=torch.zeros(2);combined_items=torch.zeros(2);objective=0.
    p=owner.iris_3b_config.model.patch_size
    crop=lambda value,box:value[...,p*box.top:p*box.bottom,p*box.left:p*box.right]
    stitched=torch.zeros_like(ctx.latents) if regularization_options or crop_options else None
    rng_start=torch.random.get_rng_state()
    for region in plan.regions:
        output=reference(crop(noisy,region.input),time,other_text,y_mask=ctx.attention_mask,
            partition_input=IrisPartitionInput(plan.full_height,plan.full_width,region.input,noisy),
            **(skip_kwargs or {})).x
        prediction=crop(output,region.core_in_input)
        if stitched is not None:
            box=region.core;stitched[...,p*box.top:p*box.bottom,p*box.left:p*box.right]=prediction
        error=(prediction-crop(target,region.core)).square().mean((1,2,3))
        x0=crop(noisy,region.core)-sigma*prediction
        reconstruction=(x0-crop(ctx.latents,region.core)).square().mean((1,2,3))
        combined=(1-weight)*error+weight*reconstruction;fraction=region.core.tokens/plan.full_tokens
        totals+=fraction*torch.stack((combined.mean(),error.mean(),reconstruction.mean())).detach()
        pred_items+=fraction*error.detach();combined_items+=fraction*combined.detach()
        objective=objective+fraction*combined.mean()
    crop_main=None
    if crop_options:
        crop_main=(1-weight)*(stitched-target).square().mean()+weight*(noisy-sigma*stitched-ctx.latents).square().mean()
    if stitched is not None:
        for loss in (getattr(owner,'snr_regularization_loss',None),getattr(owner,'energy_regularization_loss',None)):
            if loss is not None:
                aux=loss(noisy-sigma*stitched,ctx.latents,sigma.flatten())
                objective=objective+aux;totals[0]+=aux.detach()
                if crop_main is not None:crop_main=crop_main+aux
    if crop_options:
        aux=crop_oracle(owner,stitched,noisy,sigma,ctx.latents,crop_main)
        if aux is not None:objective=objective+aux;totals[0]+=aux.detach()
    rng_end=torch.random.get_rng_state()
    scale=.37/2
    (objective*scale).backward()
    if crop_options:torch.random.set_rng_state(rng_start)
    result=backward_regions(owner,ctx,plan=plan,backward_scale=scale)
    assert calls==[tuple(ctx.latents.shape)]
    if crop_options:
        assert torch.equal(torch.random.get_rng_state(),rng_end)
        for key,value in owner._expected_crop_metrics.items():
            torch.testing.assert_close(torch.as_tensor(owner._crop_metrics[key]),value,rtol=1e-4,atol=1e-7)
    torch.testing.assert_close(torch.tensor(result),totals,rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(owner._last_loss_per_sample,pred_items,rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(owner._pending_concept_sample_loss,combined_items,rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(ctx.text_embeddings.grad,other_text.grad,rtol=1e-5,atol=1e-7)
    for (name,a),(ref_name,b) in zip(owner.transformer.named_parameters(),reference.named_parameters()):
        assert name==ref_name and (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,rtol=1e-5,atol=1e-7)
    assert owner.transformer._training_gradient_checkpointing_blocks==1
    assert owner._iris_partition_profile['count']==count
    assert owner._iris_partition_profile['wall_ms']>=0
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('profile',['native','residual','hybrid'])
@pytest.mark.parametrize('count',[2,4])
def test_real_iris_partition_updates_checkpoint_and_optimizer_resume(tmp_path,monkeypatch,method,profile,count,fp8=None,global_options=None,extra_options=None):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    topology={}
    if profile!='native' or global_options:
        from iris_3b_rewiring_test import fixture as rewired_fixture
        from core.models.iris_3b.loader import save_model
        from core.models.iris_3b.residual_unet import restore_topology,stream_widths
        from core.rewiring.hybrid_spec import default_hybrid_spec
        model,cfg,spec=rewired_fixture()
        if profile=='residual':restore_topology(model,spec)
        elif profile=='hybrid':topology=dict(dit_rewiring_mode='configure',dit_rewiring_spec=default_hybrid_spec(spec,stream_widths(cfg.model)))
        root=save_model(model,cfg,tmp_path/'profile.safetensors')
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    args=dict(model_path=str(root),output_dir=str(tmp_path/'partition'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',
        train_config=dict(seed=17,dit_partition_training_enabled=True,dit_partition_mode='fixed',
            dit_partition_fixed_count=count,dit_partition_halo_tokens=2,dit_partition_gradient_checkpointing_blocks=1,
            dit_partition_profile=True,gradient_checkpointing=True,**topology))
    if fp8 is not None:args["train_config"]["fp8_base_dtype"]=fp8
    args["train_config"].update(global_options or {})
    args["train_config"].update(extra_options or {})
    owner=cls(**args)
    if extra_options and extra_options.get('block_skip_rate'):
        assert owner.block_skip_config['skip_rate']==min(extra_options['block_skip_rate'],.35)
    def run(trainer,steps):
        if (extra_options or {}).get('regularization_type'):
            from core.training.losses.regularization import setup_regularization_losses
            setup_regularization_losses(trainer,trainer.config)
        from core.models.iris_3b.training_contract import CROP_LOSS_KEYS
        crop_options={key:value for key,value in (extra_options or {}).items() if key in CROP_LOSS_KEYS}
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,optimizer_type='adamw',
            multi_noise_timesteps=2,gradient_accumulation_steps=2,save_every_n_steps=2,sample_every_n_steps=0,
            enable_bucketing=False,base_resolutions=[32],text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu',**crop_options)
    try:
        before=deepcopy(owner.transformer.state_dict())
        run(owner,2)
        assert any(not torch.equal(value,owner.transformer.state_dict()[name]) for name,value in before.items() if value.dtype not in (torch.float8_e4m3fn,torch.float8_e5m2))
        checkpoint=next(owner.output_dir.glob('*step_000002.safetensors'))
        if global_options:
            from core.models.iris_3b.partition_global import NAME, DELTA_NAME, METADATA_KEY, BASE_KEY, base_identity
            from safetensors import safe_open
            module=getattr(owner.transformer,DELTA_NAME,None)
            additive=module is not None
            if module is None:module=getattr(owner.transformer,NAME)
            assert module.out.weight.abs().sum()>0
            global_ids={id(parameter) for parameter in module.parameters()}
            optimizer_ids=[id(parameter) for group in owner.optimizer.param_groups for parameter in group['params']]
            assert all(optimizer_ids.count(identifier)==1 for identifier in global_ids)
            if additive:
                frozen=getattr(owner.transformer,NAME)
                assert all(not parameter.requires_grad and id(parameter) not in optimizer_ids for parameter in frozen.parameters())
                assert all(value.dtype==before[NAME+'.'+key].dtype and
                    torch.equal(value.view(torch.uint8),before[NAME+'.'+key].view(torch.uint8))
                    for key,value in frozen.state_dict().items())
            with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:
                assert METADATA_KEY in handle.metadata()
                if additive:assert handle.metadata()[BASE_KEY]==base_identity(owner.transformer)
                prefix=('transformer.' if method=='full_finetune' else '')+NAME+'.'
                assert {key.removeprefix(prefix) for key in handle.keys() if key.startswith(prefix)}==set(module.state_dict())
            from core.models.iris_3b.loader import load_model
            from core.models.iris_3b.lora import generation_adapters
            from contextlib import nullcontext
            pixels=torch.randn(1,3,16,16);time=torch.tensor([200.]);text=torch.randn(1,8,2,32);mask=torch.ones(1,8,dtype=torch.long)
            owner.transformer.eval()
            expected=owner.transformer(pixels,time,text,y_mask=mask).x.detach()
            base_path=getattr(owner,'iris_runtime_fp8_base_path',None) or root
            inference,_=load_model(checkpoint if method=='full_finetune' else base_path,dtype=torch.float32)
            inference.eval();snapshot=deepcopy(inference.state_dict())
            for cancel in (False,True):
                try:
                    scope=generation_adapters(inference,[dict(path=str(checkpoint),strength=1.)],resolve_path=str) if method=='lora' else nullcontext()
                    with scope:
                        torch.testing.assert_close(inference(pixels,time,text,y_mask=mask).x,expected,rtol=1e-5,atol=1e-6)
                        if cancel:raise RuntimeError('cancelled')
                except RuntimeError as error:assert str(error)=='cancelled'
                assert set(inference.state_dict())==set(snapshot)
                for key,value in snapshot.items():
                    restored=inference.state_dict()[key]
                    if value.dtype in (torch.float8_e4m3fn,torch.float8_e5m2):assert torch.equal(value.view(torch.uint8),restored.view(torch.uint8))
                    else:assert torch.equal(value,restored)
                assert not hasattr(inference,'_iris_global_generation')
        if not owner.config.get('dit_partition_training_enabled') or owner.config.get('dit_partition_mode')=='token_threshold':assert not hasattr(owner,'_iris_partition_profile')
        else:assert owner._iris_partition_profile['count']==count
    finally:owner.cleanup()
    resumed=cls(**dict(args,resume_from_checkpoint=str(checkpoint)))
    try:
        loaded=[];original=resumed.load_optimizer_state
        def restore(*a,**kw):
            result=original(*a,**kw);loaded.append(result);return result
        monkeypatch.setattr(resumed,'load_optimizer_state',restore)
        run(resumed,4);assert loaded==[True]
        final=deepcopy(resumed.transformer.state_dict())
    finally:resumed.cleanup()
    reference=cls(**dict(args,output_dir=str(tmp_path/'reference')))
    try:
        run(reference,4)
        for name,value in reference.transformer.state_dict().items():
            if value.dtype in (torch.float8_e4m3fn,torch.float8_e5m2):assert torch.equal(value.view(torch.uint8),final[name].view(torch.uint8))
            else:torch.testing.assert_close(value,final[name],rtol=0,atol=3e-7,msg=name)
    finally:reference.cleanup()
    assert not torch.cuda.is_initialized()


def test_stop_between_regions_restores_checkpoint_prefix():
    owner,ctx,_,_=fixture();ctx.latents=torch.randn(2,3,16,24).clamp(-1,1)
    owner._active_mnt_noise=torch.randn_like(ctx.latents)
    owner.config=dict(dit_partition_training_enabled=True,dit_partition_mode='fixed')
    owner.mixed_precision=False;owner.use_grad_scaler=False
    owner.transformer._training_gradient_checkpointing_blocks=1
    owner.config['dit_partition_gradient_checkpointing_blocks']=0
    checked=[]
    def stop():
        checked.append(True)
        if len(checked)==2:raise KeyboardInterrupt('stop between regions')
    owner._check_stop_requested=stop
    with pytest.raises(KeyboardInterrupt):backward_regions(owner,ctx,plan=training_plan(owner,ctx.latents),backward_scale=1.)
    assert len(checked)==2 and owner.transformer._training_gradient_checkpointing_blocks==1


def test_threshold_alias_conflict_and_depth_contract():
    owner,ctx,_,_=fixture();ctx.latents=torch.randn(2,3,16,16).clamp(-1,1)
    owner.config={'qwen_partition_training_enabled':True,'qwen_partition_mode':'token_threshold'}
    owner.config['dit_partition_full_frame_max_tokens']=16
    assert region_count(owner,ctx.latents)==1
    owner.config['dit_partition_full_frame_max_tokens']=8
    assert region_count(owner,ctx.latents)==2
    owner.config['dit_partition_full_frame_max_tokens']=4
    assert region_count(owner,ctx.latents)==4
    with pytest.raises(ValueError,match='conflicts'):
        config_value(dict(dit_partition_mode='fixed',qwen_partition_mode='token_threshold'),'mode')


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('source',['canonical','legacy'])
def test_public_api_yaml_runner_contract_and_restore(tmp_path,monkeypatch,method,source,stochastic_options=None):
    import yaml
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _apply_dit_checkpoint_contract
    from core.training.arch import ARCH_REGISTRY
    initial,_,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    prefix='dit_partition_' if source=='canonical' else 'qwen_partition_'
    settings={'training_enabled':True,'mode':'fixed','fixed_count':4,'halo_tokens':2,
        'split_ratio_min':.4,'split_ratio_max':.6,'seed':19,'profile':True,'gradient_checkpointing_blocks':1}
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,total_steps=4,
        **{prefix+key:value for key,value in settings.items()},**(stochastic_options or {}))
    generate=getattr(TrainingConfigGenerator,'generate_'+method+'_config')
    process=yaml.safe_load(generate(request.model_dump(),run_name='public',base_model_path=str(root),output_dir=str(tmp_path)))['config']['process'][0]
    _apply_dit_checkpoint_contract(str(root),process['train'])
    restored=_extract_request_params_from_yaml(process,job=method)
    for key,value in (stochastic_options or {}).items():
        assert process['train'][key]==value and restored[key]==value
    for key,value in settings.items():
        assert process['train']['dit_partition_'+key]==value
        assert restored['dit_partition_'+key]==value
    assert ARCH_REGISTRY['iris_3b'].supports_dit_partition_training
    assert ARCH_REGISTRY['iris_3b']().dit_partition_adapter().topology.prefix_attends_target


@pytest.mark.parametrize('setting,value',[('dit_partition_training_enabled','wrong'),
    ('dit_partition_halo_tokens',1),('dit_partition_split_ratio_min',float('nan')),
    ('dit_partition_fixed_count',3),('dit_partition_gradient_checkpointing_blocks',99),
    ('dit_partition_global_rank',513)])
def test_public_or_raw_bad_partition_options_refuse_before_weights(tmp_path,monkeypatch,setting,value):
    from core.training.lora_trainer import LoRATrainer
    initial,_,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    def forbidden(*a,**kw):pytest.fail('invalid partition options reached weights')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',forbidden)
    options=dict(dit_partition_training_enabled=True)
    options[setting]=value
    with pytest.raises(ValueError,match='Iris'):
        LoRATrainer(model_path=str(root),output_dir=str(tmp_path/'bad'),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',mixed_precision=False,train_config=options)


@pytest.mark.parametrize('fp8',['fp8_e4m3fn','fp8_e5m2'])
def test_native_fp8_partition_real_lora_resume(tmp_path,monkeypatch,fp8):
    test_real_iris_partition_updates_checkpoint_and_optimizer_resume(tmp_path,monkeypatch,'lora','native',2,fp8=fp8)


def test_literal_none_regularization_is_disabled_for_public_and_raw(tmp_path,monkeypatch):
    from api.routes import TrainingRunCreateRequest
    from core.models.iris_3b.partition_training import validate_options
    initial,_,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    options=dict(dit_partition_training_enabled=True,regularization_type='none')
    validate_options(options)
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method='lora',**options)
    assert request.regularization_type=='none'

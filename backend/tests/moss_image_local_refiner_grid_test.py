"""Refiner features after real MOSS U-Net restoration and external codec bridges."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.residual_unet import restore_topology
from core.models.moss_image.local_refiner import make_spec,PREFIX,training_codec
from core.models.components.local_refiner import create_refiner,make_manifest,manifest_entry
from moss_image_native_test import CONFIG
from moss_image_local_refiner_test import codec,unpack,pack
from core.models.moss_image.codec_artifact import native_metadata
from core.models.common.vae_source import read_vae_declaration


def equip(model,declaration):
    spec=make_spec(model.config,declaration,'image_p2_l4',width=6,
        alignment=getattr(getattr(model,'vae_latent_bridge',None),'declaration',None),
        topology=getattr(model,'_residual_unet_spec',None))
    branch=create_refiner(spec,seed=23)
    model.add_module('latent_detail_refiner',branch)
    model._moss_refiner_codec=declaration
    model.local_refiner_manifest=make_manifest([manifest_entry(spec,prefix=PREFIX,seed=23)])
    return branch


def topology(model,kind):
    if kind=='native':return None
    from moss_image_training_public_test import topology as residual
    from moss_image_parent_grid_test import parent_spec
    from moss_image_hybrid_test import graph
    if kind=='residual':return residual(model,preserve=False)
    if kind=='gated':return residual(model,preserve=True)
    if kind=='parent':return parent_spec(model)
    return graph(model,kind=='parent_hybrid',storage='recompute' if kind=='hybrid_recompute' else 'gpu')


@pytest.mark.parametrize('kind',['residual','gated','parent','hybrid','hybrid_recompute','parent_hybrid'])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_restored_grid_zero_and_nonzero_feature_oracle(kind,checkpointing,dtype):
    torch.manual_seed(44)
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).to(dtype).train()
    restore_topology(model,topology(model,kind));model.gradient_checkpointing=checkpointing
    image=torch.randn(2,8,4,6,dtype=dtype);text=torch.randn(2,5,16,dtype=dtype);times=torch.tensor([200.,700.])
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    baseline=model(image,times,text,mask).sample
    branch=equip(model,read_vae_declaration(native_metadata(codec())))
    assert branch.spec.feature_tap.startswith('restored_joint_image_before_final_norm:')
    assert torch.equal(model(image,times,text,mask).sample,baseline)
    with torch.no_grad():branch.out.weight.normal_(std=.01)
    features=[]
    hook=model.final_norm_video.register_forward_pre_hook(lambda m,args:features.append(args[0]))
    # Parent IO establishes its call context on Module.__call__.
    delattr(model,'latent_detail_refiner')
    try:base=model(image,times,text,mask).sample
    finally:
        model.add_module('latent_detail_refiner',branch)
        hook.remove()
    hidden=torch.cat([value.reshape(1,4,6,CONFIG['dim']) for value in features])
    expected=pack(branch.predict(unpack(image),unpack(base),hidden,(times/1000).reshape(2,1),
        checkpoint_blocks=checkpointing))
    actual=model(image,times,text,mask).sample
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    actual.float().square().mean().backward()
    assert branch.context_proj.weight.grad.abs().sum()>0
    assert any(p.grad is not None for p in model.layers.parameters())


@pytest.mark.parametrize('scale,channels',[(2,1),(16,3)])
@pytest.mark.parametrize('kind',['residual','parent_hybrid'])
def test_actual_swap_refiner_train_export_and_resume(tmp_path,monkeypatch,scale,channels,kind):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.loader import load_components
    from moss_image_training_public_test import package
    from moss_image_vae_swap_test import target_codec,dataset
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    base=package(tmp_path)
    target=target_codec(tmp_path,scale,channels)
    options=dict(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
        train_config=dict(seed=17,latent_refiner='attach',latent_refiner_width=6,bundle_vae=True,
            vae_swap_source='file:'+str(target),vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128,
            dit_rewiring_mode='configure',dit_rewiring_spec=topology(base,kind)))
    trainer=FullParameterTrainer(**options)
    spec=trainer.transformer.latent_detail_refiner.spec
    assert spec.grid.channels==channels and spec.grid.grid_policy==f'target_native_image_scale_{scale}'
    assert spec.grid.source_identity!=spec.grid.target_identity
    for key,invalid in (('hash',None),('config','invalid-config')):
        broken=deepcopy(trainer.transformer._moss_refiner_codec);broken[key]=invalid
        with pytest.raises(ValueError,match='target codec'):
            make_spec(trainer.transformer.config,broken,spec.profile,width=spec.width,
                alignment=trainer.transformer.vae_latent_bridge.declaration,
                topology=trainer.transformer._residual_unet_spec)
    args=dict(num_epochs=4,total_steps=2,batch_size=1,save_every_n_steps=1,sample_every_n_steps=1,
        sample_image_format='png',sample_prompts=[dict(positive='a cat')],sample_width=64,sample_height=32,
        sample_steps=2,sample_guidance_scale=3.,enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    trainer.train([dataset(tmp_path)],**args)
    checkpoint=trainer.output_dir/'run_step_000002.safetensors'
    restored=load_components(checkpoint,torch_dtype=torch.float32)
    assert restored['transformer'].latent_detail_refiner.spec==spec
    for name,value in trainer.transformer.state_dict().items():
        assert torch.equal(value,restored['transformer'].state_dict()[name]),name
    assert list(trainer.output_dir.rglob('*.png'))
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(restored,model_id='refined-swap',source_type='checkpoint',source=str(checkpoint))
    images,_,_=manager.generate_txt2img(params(width=64,height=32,cfg_scale=3.))
    assert images[0].size==(64,32)
    options=deepcopy(options)
    options['train_config']['latent_refiner_training_mode']='refiner_only'
    options['train_config'].update(dit_rewiring_mode='inherit',dit_rewiring_spec=None)
    resumed=FullParameterTrainer(resume_from_checkpoint='latest',**options)
    assert resumed.transformer._residual_unet_spec==restored['transformer']._residual_unet_spec
    resumed.train([dataset(tmp_path)],**dict(args,total_steps=3,resume_from_checkpoint='latest'))
    assert resumed._optimizer_update_step==3
    for name,value in trainer.transformer.named_parameters():
        if not name.startswith('latent_detail_refiner.'):
            assert torch.equal(value,dict(resumed.transformer.named_parameters())[name]),name


@pytest.mark.parametrize('parent,swap',[(True,False),(False,True)])
@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,4,2),(2,4,8,2)])
def test_grid_uninterrupted_and_resumed_weights_moments(tmp_path,monkeypatch,parent,swap,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    from moss_image_local_refiner_training_test import OPTIONS
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'full',mnt,gas,total,checkpoint,
        parent=parent,swap=swap,refiner_options=OPTIONS,numerical_tolerance=3e-6 if parent else 1e-6)


@pytest.mark.parametrize('kind',['residual','gated','parent','hybrid','hybrid_recompute','parent_hybrid'])
def test_native_codec_restored_topology_actual_training_and_reload(tmp_path,monkeypatch,kind):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.loader import load_components
    from moss_image_training_public_test import package
    from moss_image_vae_swap_test import dataset
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    base=package(tmp_path)
    trainer=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
        train_config=dict(seed=17,latent_refiner='attach',latent_refiner_width=6,bundle_vae=True,
            dit_rewiring_mode='configure',dit_rewiring_spec=topology(base,kind)))
    trainer.train([dataset(tmp_path)],num_epochs=3,total_steps=2,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=1,sample_image_format='png',sample_prompts=[dict(positive='a cat')],
        sample_width=64,sample_height=32,sample_steps=2,sample_guidance_scale=3.,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    restored=load_components(trainer.output_dir/'run_step_000002.safetensors',torch_dtype=torch.float32)
    assert restored['transformer'].latent_detail_refiner.spec==trainer.transformer.latent_detail_refiner.spec
    assert list(trainer.output_dir.rglob('*.png'))
    for name,value in trainer.transformer.state_dict().items():
        assert torch.equal(value,restored['transformer'].state_dict()[name]),name


def test_topology_change_after_attach_is_refused_before_base_call():
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4))
    restore_topology(model,topology(model,'residual'))
    equip(model,read_vae_declaration(native_metadata(codec())))
    restore_topology(model,topology(model,'gated'))
    called=[]
    hook=model.video_embedder.register_forward_pre_hook(lambda *a:called.append(1))
    with pytest.raises(ValueError,match='codec/topology changed'):
        model(torch.randn(1,8,4,6),torch.tensor([300.]),torch.randn(1,5,16))
    hook.remove();assert not called


@pytest.mark.parametrize('unet,parent,scale',[(True,False,None),(True,True,None),(False,False,2),(False,False,16)])
def test_grid_public_create_edit_yaml(tmp_path,monkeypatch,unet,parent,scale):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_local_refiner_training_test import OPTIONS
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',unet=unet,parent=parent,
        vae_scale=scale,extra_training_options=OPTIONS)



def test_parent_context_cleans_up_after_codec_contract_failure():
    from core.rewiring.parent_grid import _calls
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4))
    restore_topology(model,topology(model,'parent'))
    declaration=read_vae_declaration(native_metadata(codec()))
    equip(model,declaration)
    original=declaration['hash'];declaration['hash']='other-codec'
    args=(torch.randn(1,8,4,6),torch.tensor([300.]),torch.randn(1,5,16))
    with pytest.raises(ValueError,match='codec/topology changed'):model(*args)
    assert not _calls.get()
    declaration['hash']=original
    assert model(*args).sample.shape==args[0].shape
    assert not _calls.get()

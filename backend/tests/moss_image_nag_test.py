"""Independent attention-output NAG oracles and real native/U-Net/Control execution."""
import pytest
import torch
from torch.nn import functional as F
from core.models.moss_image.nag import JointNAG
from core.models.moss_image.vendor.pipeline_moss_image import _attention,_rotate


def independent_nag(positive,negative,scale,tau,alpha):
    guided=positive.float()*scale-negative.float()*(scale-1)
    ratio=guided.norm(dim=-1,keepdim=True)/(positive.float().norm(dim=-1,keepdim=True)+1e-8)
    guided=guided*ratio.clamp_max(tau)/(ratio+1e-8)
    return (alpha*guided+(1-alpha)*positive.float()).to(positive.dtype)


@pytest.mark.parametrize('lengths',[(2,5),(5,2),(3,3)])
def test_attention_pair_matches_independent_true_length_queries(lengths,device='cpu'):
    from moss_image_runtime_test import fixture
    model,_,_=fixture();model=model.to(device)
    context=JointNAG(lengths,5.,3.5,.25)
    torch.manual_seed(17);count=6;total=count+max(lengths)
    q,k,v=[torch.randn(2,total,32,device=device) for _ in range(3)]
    rope=context.rope(model,2,3,device,q.dtype)
    expected=[]
    for index,length in enumerate(lengths):
        n=count+length
        true_rope=model.rope(2,3,length,device).to(q.dtype)
        assert torch.equal(rope[index:index+1,:n],true_rope)
        qr=_rotate(q[index:index+1,:n].reshape(1,n,2,16),true_rope).transpose(1,2)
        kr=_rotate(k[index:index+1,:n].reshape(1,n,2,16),true_rope).transpose(1,2)
        vr=v[index:index+1,:n].reshape(1,n,2,16).transpose(1,2)
        expected.append(F.scaled_dot_product_attention(qr,kr,vr).transpose(1,2).flatten(2))
    guided=independent_nag(expected[0][:,:count],expected[1][:,:count],5.,3.5,.25)
    actual=_attention(q,k,v,rope,2,context=context)
    for index,length in enumerate(lengths):
        torch.testing.assert_close(actual[index:index+1,:count],guided,atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(actual[index:index+1,count:count+length],expected[index][:,count:],atol=2e-6,rtol=2e-6)
    changed_v=v.clone()
    for index,length in enumerate(lengths):changed_v[index,count+length:]=9000
    changed=_attention(q,k,changed_v,rope,2,context=context)
    torch.testing.assert_close(changed[:,:count],actual[:,:count],atol=0,rtol=0)


@pytest.mark.parametrize('profile',['native','packed','parent','hybrid','parent_hybrid'])
@pytest.mark.parametrize('controlled',[False,True])
def test_model_nag_variable_text_lengths_and_restoration(tmp_path,monkeypatch,profile,controlled,cuda=False):
    from moss_image_generation_offload_test import install,cpu_transfers
    if not cuda:cpu_transfers(monkeypatch)
    owner=install(tmp_path,profile);model=owner.moss_image_components['transformer'].eval()
    device='cuda' if cuda else 'cpu';model.to(device)
    channels=model.config.latent_channels;dim=model.config.text_dim
    image=torch.randn(2,channels,4,4,device=device)
    positive=torch.randn(2,5,dim,device=device);negative=torch.randn(2,7,dim,device=device)
    posmask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],device=device,dtype=torch.bool)
    negmask=torch.tensor([[1,1,1,1,1,1,1],[1,1,0,0,0,0,0]],device=device,dtype=torch.bool)
    extra={}
    if controlled:
        from core.models.moss_image.control import MossImageControl
        control=MossImageControl(model.config,rank=2,conditioning_channels=4,topology=getattr(model,'_residual_unet_spec',None)).to(device)
        with torch.no_grad():
            for value in control.parameters():value.normal_(std=.01)
        extra=dict(control=control,control_images=torch.ones(2,3,64,64,device=device)*.5)
    options=dict(scale=5.,tau=3.5,alpha=.25)
    nag=dict(negative=negative,mask=negmask,options=options)
    before={key:value.detach().clone() for key,value in model.state_dict().items()}
    with torch.no_grad():
        baseline=model(image,torch.tensor([500.,300.],device=device),positive,posmask,**extra).sample
        actual=model(image,torch.tensor([500.,300.],device=device),positive,posmask,nag=nag,**extra).sample
        padded=negative.clone();padded[~negmask]=9000
        padded_positive=positive.clone();padded_positive[~posmask]=-9000
        masked=model(image,torch.tensor([500.,300.],device=device),padded_positive,posmask,nag=dict(nag,negative=padded),**extra).sample
        after=model(image,torch.tensor([500.,300.],device=device),positive,posmask,**extra).sample
    assert actual.shape==baseline.shape and torch.isfinite(actual).all() and not torch.equal(actual,baseline)
    torch.testing.assert_close(actual,masked,atol=0,rtol=0)
    assert torch.equal(baseline,after)
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('sampler',['euler','heun','dpmpp_2m','lms','dpm2','dpm2_a','ddim','ddpm','pndm'])
@pytest.mark.parametrize('cutoff',[0.,3.])
def test_native_stage_cutoff_and_disabled_identity(sampler,cutoff,device='cpu'):
    from moss_image_runtime_test import fixture,arguments
    from core.models.moss_image.runtime import sample_latents
    model,positive,negative=fixture();model=model.to(device);positive=positive.to(device);negative=negative.to(device)
    values=arguments(model,positive,negative);values.update(sampler=sampler,cfg=3.,slg_layers=[0],slg_scale=1.2)
    nag=dict(nag_enable=True,nag_scale=5.,nag_tau=3.5,nag_alpha=.25,nag_sigma_end=cutoff)
    def run(**changes):return sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)),**changes)
    receipt={};actual=run(nag=nag,nag_negative=negative,nag_negative_mask=None,receipt=receipt)
    assert torch.isfinite(actual).all() and receipt['nag']['paired_evaluations']>0
    expected=sum(2 for row in receipt['guidance_trace'] if row['sigma']>=cutoff/(1+cutoff))
    assert expected==receipt['nag']['paired_evaluations']
    assert all(row['nag_active']==(row['sigma']>=cutoff/(1+cutoff)) for row in receipt['guidance_trace'])
    base=run()
    for change in (dict(nag_enable=False),dict(nag_scale=1.),dict(nag_alpha=0.)):
        disabled=run(nag={**nag,**change})
        assert torch.equal(disabled,base)


@pytest.mark.parametrize('profile',['native','gated','packed','parent','hybrid','parent_hybrid'])
@pytest.mark.parametrize('operation',['txt','img','mask','out'])
def test_nag_adapted_production_streaming(tmp_path,monkeypatch,profile,operation,cuda=False):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    recipe=dict(nag_enable=True,nag_scale=5.,nag_tau=3.5,nag_alpha=.25,nag_sigma_end=0.,nag_negative_prompt='bad quality',
        cfg_schedule_type='linear',cfg_schedule_min=.5,cfg_schedule_max=3.,dynamic_threshold_percentile=99.,
        sampler='heun',schedule_type='karras')
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,profile,operation,False,
        cuda=cuda,guidance_override=recipe)


from moss_image_results_test import manager,store

@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_nag_real_route_receipt(manager,store,monkeypatch,mode):
    from moss_image_results_test import test_real_routes_save_every_image
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override=dict(
        nag_enable=True,nag_scale=5.,nag_tau=3.5,nag_alpha=.25,nag_sigma_end=0.,nag_negative_prompt='bad quality'))


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_nag_public_training_roundtrip(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,preview_guidance=dict(
        sample_nag_enable=True,sample_nag_scale=4.,sample_nag_tau=2.,sample_nag_alpha=.5,
        sample_nag_sigma_end=3.,sample_nag_negative_prompt='bad quality'))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual CUDA training preview integration')
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_cuda_nag_mutable_preview_resume(tmp_path,profile):
    from moss_image_block_offload_test import test_cuda_shared_training_preview_save_and_resume
    test_cuda_shared_training_preview_save_and_resume(tmp_path,'full',profile,preview_sampler='heun',preview_schedule='karras',
        preview_guidance=dict(sample_nag_enable=True,sample_nag_scale=5.,sample_nag_tau=3.5,sample_nag_alpha=.25,
                              sample_nag_sigma_end=0.,sample_nag_negative_prompt='bad quality'))


@pytest.mark.parametrize('change',[dict(nag_tau=0.),dict(nag_alpha=1.1),dict(nag_scale=True),
    dict(nag_scale=float('nan')),dict(nag_sigma_end=-1.),dict(nag_enable=1),dict(nag_negative_prompt=None)])
def test_nag_raw_validation_and_yaml_preload(tmp_path,change):
    import yaml
    from core.models.moss_image.nag import normalize_nag
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _prepare_training_process_config
    from moss_image_loader_test import saved_components
    with pytest.raises(ValueError,match='NAG|nag_'):normalize_nag(change)
    saved_components(tmp_path)
    source=str(tmp_path/'base')
    config=yaml.safe_load(TrainingConfigGenerator.generate_lora_config(
        dict(training_method='lora',sample_every=1,total_steps=2,epochs=None),run_name='nag-preflight',base_model_path=source,
        output_dir=str(tmp_path/'run'),dataset_path=str(tmp_path)))
    config['config']['process'][0]['sample'].update(change)
    with pytest.raises(ValueError,match='NAG|nag_'):_prepare_training_process_config(config,source)


def test_nag_cutoff_coordinate_and_parent_prefix_contract():
    from core.models.moss_image.nag import normalize_nag,native_cutoff
    assert native_cutoff(normalize_nag())==.75
    assert native_cutoff(normalize_nag(dict(nag_sigma_end=0.)))==0.
    assert native_cutoff(normalize_nag(dict(nag_sigma_end=1e-12)))==pytest.approx(1e-12,rel=1e-10)
    context=JointNAG((2,5),5.,3.5,.25)
    expanded=context.at_prefix(20)
    assert expanded.lengths==(8,20) and expanded.text_length==20
    with pytest.raises(ValueError):context.at_prefix(7)



def test_cpu_nag_preview_rng_modes_devices_and_cancel(tmp_path):
    from moss_image_training_public_test import test_native_preview_restores_rng_modes_devices_on_success_and_cancel
    test_native_preview_restores_rng_modes_devices_on_success_and_cancel(tmp_path,nag=dict(
        nag_enable=True,nag_scale=5.,nag_tau=3.5,nag_alpha=.25,nag_sigma_end=0.,nag_negative_prompt='bad quality'))


@pytest.mark.parametrize('method',['lora','full'])
def test_cpu_nag_trainer_preview_save_and_restore(tmp_path,method):
    from moss_image_training_public_test import test_shared_unet_updates_samples_and_reload
    test_shared_unet_updates_samples_and_reload(tmp_path,method,preview_nag=dict(
        sample_nag_enable=True,sample_nag_scale=5.,sample_nag_tau=3.5,sample_nag_alpha=.25,
        sample_nag_sigma_end=3.,sample_nag_negative_prompt='bad quality'))



def test_cfg_null_is_unguided_and_slg_uses_paired_attention(monkeypatch):
    from moss_image_runtime_test import fixture,arguments
    from core.models.moss_image.runtime import sample_latents
    model,positive,negative=fixture();original=model.forward;calls=[]
    def recorded(*args,**kwargs):
        calls.append((args[2].shape[1],kwargs.get('nag') is not None))
        return original(*args,**kwargs)
    monkeypatch.setattr(model,'forward',recorded)
    values=arguments(model,positive,negative);values.update(slg_layers=[0],slg_scale=1.2)
    sample_latents(**values,nag=dict(nag_enable=True,nag_sigma_end=0.),nag_negative=negative)
    assert calls==[(5,True),(3,False),(5,True)]*4

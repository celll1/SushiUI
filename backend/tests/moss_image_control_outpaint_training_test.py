"""Outpaint physical-grid objective oracle and real shared-trainer continuation."""
import json
import random
import shutil
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image
from api.param_defaults import TRAINING_DEFAULTS as D
from core.models.components.vae_registry import _pack_2x2
from core.models.moss_image import control_outpaint as outpaint
from moss_image_control_training_test import owner,dataset,train
from moss_image_loader_test import saved_components


def settings(**changes):
    return SimpleNamespace(**{key:D[key] for key in outpaint.KEYS}|changes)


@pytest.mark.parametrize('normalize',[False,True])
@pytest.mark.parametrize('strength',[0.,.7])
def test_weighted_objective_and_gradient_match_raw_oracle(normalize,strength):
    trainer=settings(outpaint_loss_normalize=normalize,outpaint_seam_grad_lambda=strength)
    raw=torch.randn(2,3,4,6,generator=torch.Generator().manual_seed(4),requires_grad=True)
    known=torch.zeros(2,1,4,6);known[:,:,:2,:3]=1
    weights=torch.linspace(.1,2,48).reshape(2,1,4,6)
    maps=torch.cat((weights,known),1)
    actual=outpaint.reduce_error(trainer,_pack_2x2(raw),torch.zeros(2,12,2,3),maps)
    expected=[]
    for batch in range(2):
        value=raw.new_zeros(())
        seam=raw.new_zeros(());pairs=0
        for y in range(4):
            for x in range(6):
                value=value+raw[batch,:,y,x].square().sum()*weights[batch,0,y,x]
                for ny,nx in ((y+1,x),(y,x+1)):
                    if ny<4 and nx<6 and known[batch,0,y,x]!=known[batch,0,ny,nx]:
                        seam=seam+(raw[batch,:,y,x]-raw[batch,:,ny,nx]).square().sum();pairs+=3
        value=value/raw[batch].numel()
        if normalize:value=value/weights[batch].mean()
        expected.append(value+strength*seam/(pairs+1e-8))
    expected=torch.stack(expected)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(),raw,retain_graph=True)[0],torch.autograd.grad(expected.sum(),raw)[0])


@pytest.mark.parametrize('ring',[1,2])
def test_area_coverage_and_seam_rings(ring):
    values=outpaint.options(settings(outpaint_seam_ring_width=ring,outpaint_known_loss_weight=.1,outpaint_seam_loss_boost=.7))
    gate=np.ones((32,48),np.float32);gate[3:21,9:25]=0
    maps=outpaint.weight_map(gate,(4,6),values)
    coverage=(1-gate).reshape(4,8,6,8).mean((1,3))
    known=coverage>.5
    expected=.1+.9*(1-coverage)
    for y in range(4):
        for x in range(6):
            if known[y,x]:continue
            distance=min(max(abs(y-ky),abs(x-kx)) for ky,kx in zip(*np.where(known)))
            if distance==1:expected[y,x]+=.7
            elif distance==2 and ring==2:expected[y,x]+=.35
    np.testing.assert_allclose(maps[0,0].numpy(),expected,rtol=1e-6)
    np.testing.assert_array_equal(maps[0,1].numpy(),known)


def test_crop_is_deterministic_and_does_not_consume_global_rng(tmp_path):
    trainer=settings();trainer.run_seed=17;trainer.transformer=SimpleNamespace(config=SimpleNamespace(latent_channels=8))
    image=Image.fromarray(np.arange(32*48*3,dtype=np.uint8).reshape(32,48,3))
    before=(torch.get_rng_state().clone(),random.getstate(),np.random.get_state())
    details={};first,maps=outpaint.build_condition(trainer,image,48,32,2,'target',details)
    second,again=outpaint.build_condition(trainer,image,48,32,2,'target')
    assert first.shape==(1,4,32,48) and maps.shape==(1,2,4,6)
    assert details['mask_policy']==outpaint.POLICY
    torch.testing.assert_close(first,second,atol=0,rtol=0);torch.testing.assert_close(maps,again,atol=0,rtol=0)
    assert torch.equal(before[0],torch.get_rng_state()) and before[1]==random.getstate()
    assert all(np.array_equal(a,b) for a,b in zip(before[2],np.random.get_state()))
    trainer.outpaint_mask_channel=False
    ablated,_=outpaint.build_condition(trainer,image,48,32,2,'target')
    torch.testing.assert_close(ablated,first[:,:3])


@pytest.mark.parametrize('topology',['native','unet','parent'])
@pytest.mark.parametrize('mnt,gas,total,checkpoint,mask',[(1,1,3,1,True),(2,4,8,2,True),(1,1,2,1,False)])
def test_real_outpaint_training_resume_and_preview(tmp_path,mnt,gas,total,checkpoint,mask,topology):
    from safetensors import safe_open
    if topology=='native':saved_components(tmp_path)
    else:
        from moss_image_control_training_test import equip_unet
        equip_unet(tmp_path,parent=topology=='parent')
    data=dataset(tmp_path)
    for item in data.items:item.pop('reference_images')
    args=dict(conditioning_mode='outpaint',outpaint_mask_channel=mask,outpaint_seam_grad_lambda=.2,reconstruction_loss_weight=.3,
        outpaint_edge_feather_min_px=1.,outpaint_edge_feather_max_px=3.)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',**args)
    frozen={key:value.clone() for key,value in baseline.transformer.state_dict().items()}
    before={key:value.clone() for key,value in baseline.controlnet.state_dict().items()}
    opts=dict(total_steps=total,save_every_n_steps=checkpoint,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas)
    if mnt==1:opts.update(sample_every_n_steps=1,sample_width=32,sample_height=32,sample_steps=2,sample_guidance_scale=1.,sample_prompts=[dict(positive='a cat')],sample_image_format='png')
    train(baseline,data,**opts)
    if mnt==1:assert list((baseline.output_dir/'samples').glob('*.png'))
    assert baseline.controlnet.input_channels==(4 if mask else 3)
    assert all(torch.equal(value,baseline.transformer.state_dict()[key]) for key,value in frozen.items())
    assert any(not torch.equal(value,baseline.controlnet.state_dict()[key]) for key,value in before.items())
    artifact=next(baseline.output_dir.glob(f'run_lllite_step_{checkpoint:06d}.safetensors'))
    with safe_open(str(artifact),framework='pt') as file:assert file.metadata()['format']=='moss-image-control-outpaint-v1'
    rows=[json.loads(line) for line in (baseline.output_dir/'loss_vs_t.jsonl').read_text().splitlines()]
    assert rows and all(row['prediction_space']=='flow_velocity' and row['mask_grid']=='raw_codec' for row in rows)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for pattern in (f'run_step_{checkpoint:06d}*',f'run_lllite_step_{checkpoint:06d}*'):
        for file in baseline.output_dir.glob(pattern):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,'latest',**args)
    train(resumed,data,'latest',**opts)
    assert resumed._optimizer_update_step==baseline._optimizer_update_step==total//gas
    for key,value in baseline.controlnet.state_dict().items():
        torch.testing.assert_close(value,resumed.controlnet.state_dict()[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected and expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]
    modes=[(module,module.training) for root in (resumed.transformer,resumed.text_encoder,resumed.vae,resumed.controlnet) for module in root.modules()]
    rng=torch.get_rng_state().clone()
    for source in (None,data.items[0]['image_path']):
        image=resumed.generate_sample(prompt='a cat',width=48,height=32,num_inference_steps=2,guidance_scale=1,seed=17,condition_image_path=source)
        assert image.size==((64 if topology=='unet' else 48),32) and image._moss_sampling_actual['control_condition']['conditioning_mode']=='outpaint'
    assert torch.equal(rng,torch.get_rng_state()) and all(module.training==mode for module,mode in modes)
    def cancel(*args):raise RuntimeError('cancel preview')
    with pytest.raises(RuntimeError,match='cancel preview'):
        resumed.generate_sample(prompt='a cat',width=48,height=32,num_inference_steps=2,guidance_scale=1,seed=17,step_progress_callback=cancel)
    assert torch.equal(rng,torch.get_rng_state()) and all(module.training==mode for module,mode in modes)
    with pytest.raises(ValueError,match='condition'):
        owner(tmp_path,destination,'latest',**{**args,'outpaint_seam_grad_lambda':.3})


@pytest.mark.parametrize('mask',[True,False])
def test_manager_automatic_outpaint_canvas_control(tmp_path,mask):
    from moss_image_generation_backend_test import params
    from api.param_defaults import OUTPAINT_DEFAULTS
    from core.pipeline import DiffusionPipelineManager
    from core.models.moss_image.control import MossImageControl
    components=saved_components(tmp_path)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(components,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    control=MossImageControl(components['transformer'].config,rank=2,conditioning_channels=4,
        input_channels=4 if mask else 3,conditioning_mode='outpaint')
    with torch.no_grad():
        for block in control.blocks:block.up.weight.normal_(std=.1)
    path=tmp_path/'outpaint.safetensors';control.save(path)
    original=Image.new('RGB',(16,16),(250,3,100))
    values=params(OUTPAINT_DEFAULTS,canvas_width=48,canvas_height=32,place_x=16,place_y=0,
        place_width=16,place_height=16,mask_blur=0,outpaint_paste_feather_px=0,outpaint_controlnet_enable=True,
        outpaint_controlnet_model=str(path),outpaint_controlnet_mode='crop_mask',
        outpaint_controlnet_edge_feather_px=2.,outpaint_controlnet_corner_radius_px=3.,
        outpaint_controlnet_corner_gate_radius_px=4.,outpaint_controlnet_corner_gate_min=.2)
    images,_,_=manager.generate_outpaint(values,original)
    assert images[0].size==(48,32) and images[0].crop((16,0,32,16)).tobytes()==original.tobytes()
    receipt=values['moss_image_actual']['outpaint_control']
    assert receipt['input_channels']==(4 if mask else 3) and receipt['corner_gate_min']==.2
    assert values['moss_image_actual']['controls'][0]['format']=='moss-image-control-outpaint-v1'
    with pytest.raises(ValueError,match='native RGB'):
        manager.generate_outpaint({**values,'outpaint_controlnet_mode':'edge_extrapolate'},original)


def test_guidance_objective_uses_same_weighted_reduction():
    from core.training.guidance_loss import objective
    trainer=settings(outpaint_seam_grad_lambda=.4)
    prediction=torch.randn(2,8,2,3,generator=torch.Generator().manual_seed(5),requires_grad=True)
    target=torch.ones_like(prediction);null=torch.zeros_like(prediction)
    maps=torch.ones(2,2,4,6);maps[:,0,:,:3]=.1;maps[:,1,:,3:]=0
    sigma=torch.tensor([.3,.7]);condition=(2.,'constant',torch.tensor([True,False]),.5,'blend',None)
    mix=torch.tensor([.5,0.])
    fn=lambda value,truth:outpaint.reduce_error(trainer,value,truth,maps)
    actual,_,_=objective(prediction,target,null,sigma,condition,mix=mix,guide_scale_override=torch.tensor([2.,2.]),reduction='none',sample_mse=fn)
    expected=(1-mix)*fn(prediction,target)+mix*fn(prediction,2*target)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(),prediction,retain_graph=True)[0],torch.autograd.grad(expected.sum(),prediction)[0])


@pytest.mark.parametrize('change',[{'outpaint_crop_min_area':0.},{'outpaint_crop_max_area':float('nan')},
    {'outpaint_mask_channel':1},{'outpaint_loss_normalize':'true'},{'outpaint_seam_ring_width':3},
    {'outpaint_known_loss_weight':.5},{'outpaint_edge_feather_min_px':5.,'outpaint_edge_feather_max_px':1.}])
def test_public_preflight_refuses_invalid_outpaint_options(change):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(dict(controlnet_type='lllite',conditioning_mode='outpaint',**change),method='controlnet')


def test_public_http_outpaint_create_edit_and_yaml(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    values=outpaint.options(settings(outpaint_crop_min_area=.2,outpaint_crop_max_area=.7,
        outpaint_edge_anchor_prob=.2,outpaint_corner_anchor_prob=.3,outpaint_known_loss_weight=.2,
        outpaint_seam_loss_boost=.4,outpaint_seam_ring_width=2,outpaint_seam_grad_lambda=.3,
        outpaint_loss_normalize=True,outpaint_edge_feather_min_px=1.,outpaint_edge_feather_max_px=5.))
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'controlnet',
        extra_training_options=dict(conditioning_mode='outpaint',**values))


def test_inline_source_survives_consumption_for_preview():
    from io import BytesIO
    trainer=settings();trainer.run_seed=17;trainer.transformer=SimpleNamespace(config=SimpleNamespace(latent_channels=8))
    trainer.controlnet=SimpleNamespace(input_channels=4)
    stream=BytesIO();Image.new('RGB',(48,32),(120,30,5)).save(stream,format='PNG')
    item=dict(image_path='danbooru://7',_danbooru_image_bytes=stream.getvalue())
    condition,maps=outpaint.training_condition(trainer,item,48,32,0)
    assert item['_danbooru_image_bytes'] is None
    trainer._training_datasets=[SimpleNamespace(items=[item])]
    preview,receipt=outpaint.preview_condition(trainer,SimpleNamespace(condition_image_path=None),48,32)
    torch.testing.assert_close(preview,condition,atol=0,rtol=0)
    assert receipt['source']=='danbooru://7' and maps.shape==(1,2,4,6)


def test_corner_spatial_gate_scales_image_residual_without_touching_text():
    from core.models.moss_image.control import MossImageControl,MossControlStack
    from moss_image_native_test import CONFIG
    from core.models.moss_image.model import MOSSImageTransformer
    model=MOSSImageTransformer(**CONFIG);control=MossImageControl(model.config,rank=2,conditioning_channels=4,conditioning_mode='outpaint',input_channels=4)
    with torch.no_grad():control.blocks[0].up.weight.fill_(.2)
    tokens=torch.randn(1,8,model.config.dim);feature=torch.randn(1,4,2,3)
    gate=torch.ones(1,1,32,48);gate[:,:,:,:16]=0
    entry=dict(control=control,start=0,end=1000,strength=.7,weights={})
    stack=MossControlStack([entry]);ordinary=stack.apply_block(tokens,[feature],0,2,3,1)
    stack.spatial_gate_0=gate
    gated=stack.apply_block(tokens,[feature],0,2,3,1)
    torch.testing.assert_close(gated[:,[0,3]],tokens[:,[0,3]],atol=0,rtol=0)
    torch.testing.assert_close(gated[:,[1,2,4,5]],ordinary[:,[1,2,4,5]],atol=0,rtol=0)
    torch.testing.assert_close(gated[:,6:],tokens[:,6:],atol=0,rtol=0)


@pytest.mark.parametrize('scale,channels',[(2,1),(16,3)])
def test_outpaint_training_uses_restored_target_codec_grid(tmp_path,monkeypatch,scale,channels):
    from moss_image_vae_swap_test import test_full_swap_train_save_restore_and_resume,dataset as swap_dataset
    from core.training.controlnet_trainer import ControlNetTrainer
    from core.models.moss_image.control import MossImageControl
    from core.models.moss_image.vae_alignment import codec_contract
    test_full_swap_train_save_restore_and_resume(tmp_path,scale,channels,True)
    source=tmp_path/'run'/'run_step_000002.safetensors'
    trainer=ControlNetTrainer(model_path=str(source),output_dir=str(tmp_path/'outpaint'),device='cpu',
        controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,conditioning_mode='outpaint',
        outpaint_loss_normalize=True,outpaint_seam_grad_lambda=.2,
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=17,controlnet_type='lllite',bucket_strategy='resize',
            latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    seen=[];reduce=outpaint.reduce_error
    def record(owner,prediction,target,maps):
        assert maps.shape==(prediction.shape[0],2,prediction.shape[2]*2,prediction.shape[3]*2)
        seen.append(tuple(maps.shape[-2:]))
        return reduce(owner,prediction,target,maps)
    monkeypatch.setattr(outpaint,'reduce_error',record)
    train(trainer,swap_dataset(tmp_path),total_steps=2)
    assert seen and seen[0]==(32//scale,32//scale)
    artifact=next(trainer.output_dir.glob('*lllite_step_000002.safetensors'))
    restored=MossImageControl.load(artifact,trainer.transformer.config,
        topology=trainer.transformer._residual_unet_spec,codec_geometry=codec_contract(trainer.transformer))
    assert restored.conditioning_mode=='outpaint' and restored.codec_geometry is not None
    assert trainer.generate_sample(prompt='a cat',width=64,height=32,num_inference_steps=2,guidance_scale=1,seed=17).size==(64,32)

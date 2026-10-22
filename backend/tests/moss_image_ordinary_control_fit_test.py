"""Ordinary Control crop pixels, priority order and pending continuation."""
import shutil
import numpy as np
from PIL import Image
import pytest
import torch
from core.training.checkpoint_runtime import RUNTIME_KEY,parameters
from core.training.ops import moss_image_ops as ops
from moss_image_crop_augmentation_test import dataset,PRIORITY
from moss_image_frozen_caption_relora_test import source
from moss_image_learning_rates_test import make_owner
from moss_image_learning_rates_continuation_test import compare
from moss_image_control_training_test import train
from moss_image_online_resolution_test import trace_regular_encoding


@pytest.mark.parametrize('strategy',['crop','random_crop'])
@pytest.mark.parametrize('latent_mode',['onthefly_gpu','swap_onthefly'])
@pytest.mark.parametrize('conditioning',['paired','generated','outpaint'])
@pytest.mark.parametrize('priority',[False,True])
def test_actual_ordinary_crop_and_priority_pending_resume(tmp_path,monkeypatch,strategy,latent_mode,conditioning,priority,*,damage=None,repa=False):
    source(tmp_path,'parent_hybrid',packed=True);trace_regular_encoding(monkeypatch)
    from core.models.moss_image import control_conditions
    class Processor:
        def to(self,device):assert device=='cpu'
        def __call__(self,image,**kwargs):return image.copy()
    if conditioning=='generated':monkeypatch.setattr(control_conditions,'_load_processor',lambda name:Processor())
    constructor=(dict(conditioning_mode='outpaint') if conditioning=='outpaint' else
        dict(condition_preprocessors=['canny'],condition_cache_mode='pre_generate') if conditioning=='generated' else {})
    config=dict(constructor,crop_augment_enable=False,danbooru_aug_enable=False,bucket_strategy=strategy,
        latent_encoding_mode=latent_mode,text_encoding_mode='onthefly_gpu')
    if priority:config['priority_training']=PRIORITY
    if repa:
        from moss_image_repa_test import OPTIONS,stub_teacher
        config.update(OPTIONS);stub_teacher(monkeypatch)
        from moss_image_control_repa_pixels_test import teacher_oracle
        teacher_records=teacher_oracle(monkeypatch)
    def data():
        value=dataset(tmp_path);items=value.items
        for item,caption in zip(items,['focus first','focus second','background']):
            item.update(caption=caption,raw_caption=caption)
            if conditioning!='paired':item['reference_images']=[]
        value.reload_for_epoch=lambda **kwargs:[dict(item) for item in items]
        return value
    rows={};native=ops.train_step
    def observed(owner,ctx):
        values={key:getattr(ctx,key).detach().clone() for key in ('latents','text_embeddings','attention_mask','timesteps','condition_images')}
        if ctx.loss_weight_map is not None:values['loss_map']=ctx.loss_weight_map.detach().clone()
        if repa:
            assert ctx.repa_pixels is not None
            values['repa_pixels']=ctx.repa_pixels.detach().clone()
        rows.setdefault(id(owner),[]).append(values)
        return native(owner,ctx)
    monkeypatch.setattr(ops,'train_step',observed)
    def create(folder,resume=None):return make_owner(tmp_path,folder,'controlnet',resume=resume,extra=config,constructor_options=constructor)
    args=dict(total_steps=10,num_epochs=8,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        save_every_n_steps=2,max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20,
        enable_bucketing=True,base_resolutions=[64],bucket_strategy=strategy,
        text_encoding_mode='onthefly_gpu',latent_encoding_mode=latent_mode,latent_encoding_swap_interval=2)
    if priority:args['priority_training']=PRIORITY
    baseline=create(tmp_path/'baseline'/'run')
    if repa:initial_projector={key:value.detach().clone() for key,value in baseline.repa_projector.state_dict().items()}
    train(baseline,data(),**args)
    if repa:assert any(not torch.equal(value,baseline.repa_projector.state_dict()[key]) for key,value in initial_projector.items())
    saved=torch.load(baseline.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)[RUNTIME_KEY]
    if latent_mode=='pre_encoded_cache':assert saved['recipe']['control_disk_latents']['strategy']==strategy
    else:assert saved['recipe']['control_pixel_fit']['strategy']==strategy
    assert saved['gradients']
    if strategy=='random_crop':
        proof=saved['architecture_state']['dynamic_pixel_fit']['buffer']
        assert (proof is None)==(latent_mode=='onthefly_gpu')
        if proof is not None:assert proof.keys()==saved['latent_buffer'].keys() and proof
    folder=tmp_path/'moved'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    if damage:
        path=folder/'run_step_000002_optimizer.pt';payload=torch.load(path,map_location='cpu',weights_only=True)
        runtime=payload[RUNTIME_KEY]
        if damage=='missing_proof':runtime['architecture_state']=None
        elif damage=='missing_recipe':runtime['recipe'].pop('control_pixel_fit')
        elif damage=='box':next(iter(runtime['architecture_state']['dynamic_pixel_fit']['buffer'].values()))['box'][0]=-1
        elif damage=='buffer_keys':runtime['architecture_state']['dynamic_pixel_fit']['buffer']={}
        elif damage=='repa_transport':runtime['recipe']['repa_pixel_transport']='moss-shared-pixels-v1'
        else:config['bucket_strategy']='crop';args['bucket_strategy']='crop'
        torch.save(payload,path)
        invalid=create(folder,'latest')
        with pytest.raises(ValueError,match='runtime|recipe|crop|pixel|geometry'):
            train(invalid,data(),'latest',**args)
        assert invalid._optimizer_update_step==0 and not torch.cuda.is_initialized()
        return
    restored=create(folder,'latest');train(restored,data(),'latest',**args)
    assert len(rows[id(baseline)])==10 and len(rows[id(restored)])==8
    for left,right in zip(rows[id(baseline)][2:],rows[id(restored)]):
        for key in left:torch.testing.assert_close(left[key],right[key],atol=0,rtol=0,msg=key)
    compare(baseline,restored)
    if repa:
        assert len(teacher_records)==9
        for name,value in baseline.repa_projector.state_dict().items():
            torch.testing.assert_close(value,restored.repa_projector.state_dict()[name],atol=0,rtol=0)
    for name,param in parameters(baseline).items():
        other=parameters(restored)[name]
        if param.grad is None:assert other.grad is None
        else:torch.testing.assert_close(param.grad,other.grad,atol=0,rtol=0)
    assert not list(baseline.output_dir.glob('.moss-online/epoch-*.json'))
    assert baseline._optimizer_update_step==restored._optimizer_update_step==3
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('strategy',['crop','random_crop'])
def test_public_priority_crop_worker(tmp_path,monkeypatch,strategy):
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch as worker
    worker(tmp_path,monkeypatch,'controlnet',True,'priority',pixel_strategy=strategy)


@pytest.mark.parametrize('damage',['missing_proof','missing_recipe','box','buffer_keys','strategy'])
def test_invalid_standalone_crop_runtime_refuses_before_updates(tmp_path,monkeypatch,damage):
    test_actual_ordinary_crop_and_priority_pending_resume(tmp_path,monkeypatch,'random_crop','swap_onthefly','outpaint',True,damage=damage)

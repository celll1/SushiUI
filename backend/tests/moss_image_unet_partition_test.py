"""Aligned U-Net partitions retain global coarse positions and replay gradients."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from core.models.moss_image.partition import Coordinates,MossPartitionAdapter,coarse_coordinates,training_plan,execute
from core.training.partition import PartitionBox
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.residual_unet import restore_topology
from core.models.moss_image.partition_global import configure_training,NAME
from core.models.moss_image.repa import capture
from moss_image_native_test import CONFIG
from moss_image_partition_test import OPTIONS,owner


def model(profile,global_summary=False):
    from moss_image_local_refiner_grid_test import topology
    value=MOSSImageTransformer(**dict(CONFIG,num_layers=8 if profile=='nested' else 4))
    if profile in ('nested','anisotropic'):
        from core.rewiring.spec import build_spec,OPERATORS
        from core.models.moss_image.residual_unet import native_config
        regions=[dict(id='outer',stream='main',parent=None,start_block=1,end_block=7 if profile=='nested' else 3,down_factor=[2,2] if profile=='nested' else [2,1],**OPERATORS)]
        if profile=='nested':regions.append(dict(id='inner',stream='main',parent='outer',start_block=3,end_block=5,down_factor=[2,2],**OPERATORS))
        spec=build_spec('moss_image',[dict(name='main',block_count=len(value.layers))],regions,native_config(value))
    else:spec=topology(value,profile)
    restore_topology(value,spec)
    if global_summary:
        from moss_image_partition_global_test import OPTIONS as GLOBAL
        configure_training(SimpleNamespace(transformer=value,config=GLOBAL))
        with torch.no_grad():getattr(value,NAME).out.weight.normal_(std=.1)
    if getattr(value,'rewiring_preservation',None) is not None:
        with torch.no_grad():
            for p in value.rewiring_preservation.parameters():p.fill_(.25)
    value.requires_grad_(True).train()
    return value


@pytest.mark.parametrize('factor',[(2,2),(2,1),(4,2)])
def test_coarse_positions_are_exact_global_slices(factor):
    value=model('residual');fh,fw=factor
    box=PartitionBox(fh,fw,fh*4,fw*5)
    coordinates=Coordinates(fh*6,fw*8,box)
    coarse=coarse_coordinates(coordinates,box.height,box.width,3,4)
    actual=value.rope(3,4,5,'cpu',partition=coarse)
    full=value.rope(6,8,5,'cpu');image=full[:,:48].reshape(1,6,8,-1)[:,1:4,1:5].flatten(1,2)
    torch.testing.assert_close(actual,torch.cat((image,full[:,48:]),1),atol=0,rtol=0)


@pytest.mark.parametrize('alignment',[(1,1),(2,2),(4,2)])
@pytest.mark.parametrize('halo',[0,1,3])
def test_aligned_plan_preserves_coverage_and_rounds_halo_outward(alignment,halo):
    ah,aw=alignment;plan=MossPartitionAdapter(alignment).build_fixed_plan(6*ah,8*aw,count=4,halo=halo,seed=23)
    counts=torch.zeros(6*ah,8*aw,dtype=torch.int)
    for region in plan.regions:
        core,window=region.core,region.input;counts[core.top:core.bottom,core.left:core.right]+=1
        for box in (core,window):assert all(value%factor==0 for value,factor in ((box.top,ah),(box.bottom,ah),(box.left,aw),(box.right,aw)))
        assert window.top<=max(0,core.top-halo) and window.bottom>=min(6*ah,core.bottom+halo)
        assert window.left<=max(0,core.left-halo) and window.right>=min(8*aw,core.right+halo)
    assert torch.equal(counts,torch.ones_like(counts))


def independent(value,states,times,text,mask,plan,*,repa=False,global_summary=False):
    output=torch.zeros_like(states);features=None
    for region in plan.regions:
        window,core,local=region.input,region.core,region.core_in_input
        with capture(value,len(states),repa) as tap:
            prediction=value(states[...,window.top:window.bottom,window.left:window.right],times,text,mask,
                partition=Coordinates(plan.full_height,plan.full_width,window),**(dict(full_canvas=states) if global_summary else {})).sample
        cropped=prediction[...,local.top:local.bottom,local.left:local.right]
        output=output+F.pad(cropped,(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom))
        if repa:
            h,w=tap.grid
            y=lambda n:n*h//window.height
            x=lambda n:n*w//window.width
            grid=value._repa_tap_out.reshape(len(states),h,w,-1).permute(0,3,1,2);value._repa_tap_out=None
            cropped=grid[...,y(local.top):y(local.bottom),x(local.left):x(local.right)]
            added=F.pad(cropped,(x(core.left),x(plan.full_width)-x(core.right),y(core.top),y(plan.full_height)-y(core.bottom)))
            features=added if features is None else features+added
    return output,None if features is None else features.flatten(2).transpose(1,2)


@pytest.mark.parametrize('profile',['residual','gated','hybrid','hybrid_cpu','hybrid_recompute'])
@pytest.mark.parametrize('summary',[False,True])
@pytest.mark.parametrize('depth',[0,2])
def test_replay_and_all_gradients_match_independent_tile_graph(profile,summary,depth,*,shape=(8,12)):
    torch.manual_seed(91);value=model(profile,summary);value.gradient_checkpointing=True
    value._repa_tap_depth=depth
    if value._residual_unet_spec.get('parent_grid'):
        reference=model(profile,summary);reference.load_state_dict(value.state_dict());reference._repa_tap_depth=depth
    else:reference=deepcopy(value)
    config=dict(dit_partition_fixed_count=4,dit_partition_halo_tokens=1,dit_partition_gradient_checkpointing_blocks=1)
    trainer=owner(value,config)
    states=torch.randn(2,8,*shape,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,16,requires_grad=True);mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    others=[v.detach().clone().requires_grad_() for v in (states,times,text)]
    rng=torch.get_rng_state()
    with capture(value,2,True):actual=execute(trainer,states,times,text,mask)
    feature=value._repa_tap_out;value._repa_tap_out=None
    objective=lambda prediction,features:prediction.square().mean()+features.float().square().mean()*.1
    objective(actual,feature).backward();torch.set_rng_state(rng)
    expected,wanted=independent(reference,*others,mask,training_plan(trainer,states),repa=True,global_summary=summary)
    objective(expected,wanted).backward()
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=1e-5)
    torch.testing.assert_close(feature,wanted,atol=3e-6,rtol=1e-5)
    for left,right in zip((states,times,text),others):torch.testing.assert_close(left.grad,right.grad,atol=3e-6,rtol=1e-4)
    for (name,p),(other,q) in zip(value.named_parameters(),reference.named_parameters()):
        assert name==other;torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=1e-4,msg=name)
    height,width=shape
    spec=value._residual_unet_spec
    if spec.get('parent_grid'):
        from core.models.components.parent_grid import ParentGrid
        height,width=ParentGrid.read(spec['parent_grid']).shape(height,width)
    for region in spec['regions']:
        if region['start_block']<=depth<region['end_block'] and region['id'] not in spec.get('phase_regions',()):
            height//=region['down_factor'][0];width//=region['down_factor'][1]
    expected_grid=[height,width]
    assert trainer._moss_partition_last_receipt['repa_grid']==expected_grid


METHODS=['full','lora','relora','controlnet']


def training_owner(root,folder,method,*,packed=False,text=False,resume=None,summary=True,extra=None,model_path=None,optimizer_options=None):
    from moss_image_partition_global_test import OPTIONS as GLOBAL
    config=dict(GLOBAL,seed=17,gradient_checkpointing=True,dit_partition_halo_tokens=0,
        dit_partition_global_adapter_enabled=summary,full_finetune_dequantize_int8_base=packed if method in ('full','relora') else False,
        text_encoding_mode='onthefly_gpu' if text else 'swap_onthefly')
    config.update(extra or {})
    if method=='controlnet':
        from moss_image_control_training_test import owner as control_owner
        config.update(train_text_encoder=text,lora_rank=2,lora_alpha=2,lora_dtype='fp32')
        return control_owner(root,folder,resume,train_config=config)
    if method=='relora':
        from moss_image_relora_accumulation_test import owner as relora_owner
        return relora_owner(root,folder,'joint' if text else 'dit',gas=2,every=2,resume=resume,extra=config)
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    cls=FullParameterTrainer if method=='full' else LoRATrainer
    return cls(model_path=str(model_path or root/'base'),output_dir=str(folder),device='cpu',weight_dtype='fp32',training_dtype='fp32',
        vae_dtype='fp32',mixed_precision=False,train_text_encoder=text,resume_from_checkpoint=resume,train_config=config,
        **(optimizer_options or {}),**({} if method=='full' else dict(lora_rank=2,lora_alpha=2,lora_dtype='fp32')))


def data(root):
    from PIL import Image
    items=[]
    for index in range(2):
        target=root/f'target{index}.png';condition=root/f'condition{index}.png'
        Image.new('RGB',(64,64),(80+index*40,60,40)).save(target)
        Image.new('RGB',(64,64),(40,80+index*40,60)).save(condition)
        items.append(dict(image_path=str(target),caption='a cat',width=64,height=64,reference_images=[str(condition)]))
    return SimpleNamespace(unique_id='unet-partition',dataset_root=root,items=items,reload_for_epoch=lambda **kwargs:None)


def train(trainer,items,resume=None,**changes):
    from moss_image_control_training_test import train as shared
    shared(trainer,items,resume,num_epochs=5,total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=2,
        save_every_n_steps=2,text_encoding_mode=trainer.config['text_encoding_mode'],base_resolutions=changes.pop('base_resolutions',[64]),**changes)


@pytest.mark.parametrize('profile',['residual','gated','hybrid'])
@pytest.mark.parametrize('method',METHODS)
@pytest.mark.parametrize('packed',[False,True])
def test_actual_unet_summary_continuation(tmp_path,profile,method,packed,*,text=False):
    import shutil
    from moss_image_frozen_caption_relora_test import source
    source(tmp_path,profile,packed=packed);items=data(tmp_path)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run',method,packed=packed,text=text)
    train(baseline,items)
    if 'hybrid' not in profile and baseline._moss_partition_last_receipt['halo_resolved']==0:assert any(row['input'][0]>0 or row['input'][1]>0 for row in baseline._moss_partition_last_receipt['regions'])
    recipe=baseline.arch.training_runtime_recipe(baseline)['partition_training']
    assert recipe['format']==('moss-partition-parent-v1' if profile.startswith('parent') else 'moss-partition-unet-v1')
    from core.models.moss_image.residual_unet import spatial_alignment
    assert recipe['alignment']==list(spatial_alignment(baseline.transformer))
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    restored=training_owner(tmp_path,folder,method,packed=packed,text=text,resume='latest');train(restored,items,'latest')
    for name in ['transformer','text_encoder']+(['controlnet'] if method=='controlnet' else []):
        for key,value in getattr(baseline,name).state_dict().items():torch.testing.assert_close(value,getattr(restored,name).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    expected=baseline.optimizer.state_dict()['state'];actual=restored.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for slot,state in expected.items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,actual[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[slot][key]


@pytest.mark.parametrize('method',METHODS)
def test_live_qwen_unet_summary_continuation(tmp_path,method):
    test_actual_unet_summary_continuation(tmp_path,'gated',method,True,text=True)


@pytest.mark.parametrize('profile',['residual','gated','hybrid'])
@pytest.mark.parametrize('method',METHODS)
def test_trained_unet_summary_restores_in_generation(tmp_path,profile,method):
    from moss_image_frozen_caption_relora_test import source
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.control import MossImageControl
    source(tmp_path,profile,packed=True)
    trainer=training_owner(tmp_path,tmp_path/'run',method,packed=True);train(trainer,data(tmp_path))
    pattern='*lllite_step_000006.safetensors' if method=='controlnet' else '*step_000006.safetensors'
    path=next(trainer.output_dir.glob(pattern))
    parts=load_components(path if method=='full' else tmp_path/'base',torch_dtype=torch.float32)
    current=parts['transformer'].eval();trainer.transformer.eval()
    before=deepcopy(current.state_dict());session=make_session(lambda value:value,lambda *args:None);port=component(current)
    control=None
    if method in ('lora','relora'):load_session(session,[dict(path=str(path),strength=1.)],current,port)
    elif method=='controlnet':control=MossImageControl.load(path,current.config,topology=current._residual_unet_spec).eval()
    image=torch.randn(1,8,4,4);time=torch.tensor([400.]);pixels=torch.rand(1,3,64,64)
    with torch.no_grad():
        text,mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
        expected=trainer.transformer(image,time,text,mask,**(dict(control=trainer.controlnet,control_images=pixels) if method=='controlnet' else {})).sample
        actual=current(image,time,text,mask,**(dict(control=control,control_images=pixels) if method=='controlnet' else {})).sample
        torch.testing.assert_close(actual,expected,atol=4e-4,rtol=1e-3)
    session.unload([port])
    for key,value in before.items():assert torch.equal(value,current.state_dict()[key])


@pytest.mark.parametrize('profile,depth',[('nested',4),('anisotropic',2)])
def test_nested_and_anisotropic_unet_global_summary_gradients(profile,depth):
    test_replay_and_all_gradients_match_independent_tile_graph(profile,True,depth)


@pytest.mark.parametrize('method',['full','lora','controlnet'])
@pytest.mark.parametrize('mixed',[False,True])
def test_bf16_gated_partition_keeps_global_masters_fp32(tmp_path,method,mixed):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_partition_global_test import OPTIONS as GLOBAL
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    source(tmp_path,'gated',packed=True)
    config=dict(GLOBAL,seed=17,gradient_checkpointing=True,full_finetune_dequantize_int8_base=method=='full',text_encoding_mode='swap_onthefly')
    cls={'full':FullParameterTrainer,'lora':LoRATrainer,'controlnet':ControlNetTrainer}[method]
    extras=dict(controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4) if method=='controlnet' else dict(lora_rank=2,lora_alpha=2,lora_dtype='fp32') if method=='lora' else {}
    if method=='controlnet':config.update(controlnet_type='lllite',bucket_strategy='resize')
    trainer=cls(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',weight_dtype='bf16',training_dtype='bf16',vae_dtype='fp32',mixed_precision=mixed,train_config=config,**extras)
    train(trainer,data(tmp_path))
    module=getattr(trainer.transformer,NAME)
    assert all(p.dtype==torch.float32 for p in module.parameters()) and module.out.weight.count_nonzero()>0


@pytest.mark.parametrize('method',METHODS)
def test_actual_coarse_grid_repa_projector_updates(tmp_path,monkeypatch,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_repa_test import stub_teacher,OPTIONS as REPA
    stub_teacher(monkeypatch);source(tmp_path,'gated')
    trainer=training_owner(tmp_path,tmp_path/'run',method,extra=dict(REPA,repa_align_depth=2))
    train(trainer,data(tmp_path))
    assert trainer._moss_partition_last_receipt['repa_grid']==[2,2]
    assert list(trainer.output_dir.glob('*.repa.safetensors'))


@pytest.mark.parametrize('profile',['gated','hybrid'])
@pytest.mark.parametrize('method',METHODS)
def test_public_unet_global_partition_create_edit_yaml(tmp_path,monkeypatch,profile,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_partition_global_test import OPTIONS as GLOBAL
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';source(root,profile)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune' if method=='full' else method,
        model_path_override=str(root/'base'),extra_training_options=GLOBAL)


@pytest.mark.parametrize('method',METHODS)
def test_changed_unet_partition_recipe_refuses_before_update(tmp_path,method):
    import shutil
    from moss_image_frozen_caption_relora_test import source
    source(tmp_path,'gated');items=data(tmp_path)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run',method);train(baseline,items)
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    restored=None;before=None
    with pytest.raises(ValueError):
        restored=training_owner(tmp_path,folder,method,resume='latest',extra=dict(dit_partition_halo_tokens=1))
        before=deepcopy(restored.transformer.state_dict());train(restored,items,'latest')
    if before is not None:
        for key,value in before.items():assert torch.equal(value,restored.transformer.state_dict()[key])


def test_default_preset_partition_resolves_from_header_and_trains(tmp_path,monkeypatch):
    from api.param_defaults import DIT_REWIRING_PRESETS
    from moss_image_frozen_caption_relora_test import source
    source(tmp_path,'native')
    monkeypatch.setitem(DIT_REWIRING_PRESETS,'moss_image',dict(block_count=4,preserve_output='gated_teacher_v1',regions=[dict(id='middle',stream='main',parent=None,start_block=1,end_block=3,down_factor=[2,2])]))
    trainer=training_owner(tmp_path,tmp_path/'run','full',extra=dict(dit_rewiring_mode='configure',dit_rewiring_spec=None))
    assert trainer.transformer._residual_unet_spec['preserve_output']=='gated_teacher_v1'
    train(trainer,data(tmp_path))
    assert trainer.arch.training_runtime_recipe(trainer)['partition_training']['format']=='moss-partition-unet-v1'


def test_hybrid_convolution_halo_is_resolved_and_large_grid_gradients_match():
    from core.models.moss_image.partition import effective_halo
    from core.rewiring.hybrid_partition import resolved_partition_halo
    value=model('hybrid',True);trainer=owner(value,dict(dit_partition_halo_tokens=0,dit_partition_fixed_count=4))
    wanted=resolved_partition_halo(value._residual_unet_spec,'main',0)
    assert effective_halo(trainer.config,value)==wanted and wanted>0
    plan=training_plan(trainer,torch.zeros(1,8,32,48))
    assert any(region.input.top>0 or region.input.left>0 for region in plan.regions)
    for region in plan.regions:
        assert region.input.top<=max(0,region.core.top-wanted) and region.input.left<=max(0,region.core.left-wanted)
    test_replay_and_all_gradients_match_independent_tile_graph('hybrid',True,2,shape=(32,48))

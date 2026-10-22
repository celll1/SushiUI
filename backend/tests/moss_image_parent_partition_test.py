"""Parent-grid partitions retain root positions, physical REPA and training state."""
from copy import deepcopy
from fractions import Fraction
import pytest
import torch
from core.models.components.parent_grid import ParentGrid
from core.rewiring.parent_grid import resize_prefix,transport_context
import moss_image_unet_partition_test as unet


_small_data=unet.data


def large_data(root):
    from PIL import Image
    result=_small_data(root)
    for item in result.items:
        for path in [item['image_path'],*item['reference_images']]:
            with Image.open(path) as image:resized=image.resize((128,128))
            resized.save(path)
        item.update(width=128,height=128)
    return result


@pytest.mark.parametrize('before,after',[(9,2),(2,9),(9,4),(4,9)])
@pytest.mark.parametrize('tokens',[1,5])
def test_fractional_prefix_copies_preserve_each_token_and_gradients(before,after,tokens):
    value=torch.arange(tokens*before,dtype=torch.float64).reshape(1,tokens*before,1).requires_grad_()
    result=resize_prefix(value,tokens*after,token_count=tokens)
    expected=[]
    for token in range(tokens):
        for target in range(after):
            lo,hi=Fraction(target*before,after),Fraction((target+1)*before,after)
            weights=[max(Fraction(0),min(Fraction(source+1),hi)-max(Fraction(source),lo))/(hi-lo) for source in range(before)]
            expected.append(sum(float(weight)*value[0,token*before+source,0] for source,weight in enumerate(weights)))
    wanted=torch.stack(expected).reshape_as(result)
    torch.testing.assert_close(result,wanted,atol=3e-6,rtol=1e-6)
    torch.testing.assert_close(result.reshape(tokens,after).mean(1),value.reshape(tokens,before).mean(1),atol=3e-6,rtol=1e-6)
    result.sum().backward()
    torch.testing.assert_close(value.grad,torch.full_like(value,after/before),atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('before,after',[(1,9),(9,1),(4,2),(2,4),(3,3)])
def test_prefix_existing_integral_paths_are_unchanged(before,after):
    value=torch.randn(2,5*before,8)
    assert torch.equal(resize_prefix(value,5*after),resize_prefix(value,5*after,token_count=5))


@pytest.mark.parametrize('count,tokens',[(10,None),(10,4),(11,5)])
def test_fractional_prefix_requires_original_token_boundaries(count,tokens):
    with pytest.raises(ValueError,match='Condition copies'):
        resize_prefix(torch.randn(1,45,8),count,token_count=tokens)


@pytest.mark.parametrize('up,down',[(2,1),(3,1),(3,2),(1,2),(3,4)])
@pytest.mark.parametrize('factor',[1,2])
@pytest.mark.parametrize('prefix',[1,5])
def test_transported_root_rope_is_exact_full_canvas_slice(up,down,factor,prefix):
    from core.models.moss_image.partition import Coordinates
    from core.training.partition import PartitionBox
    value=unet.model('residual');unit=down*factor
    height,width=6*unit,8*unit
    box=PartitionBox(unit,2*unit,4*unit,6*unit)
    ph,pw=height*up//down//factor,width*up//down//factor
    lh,lw=box.height*up//down//factor,box.width*up//down//factor
    copies=max(1,up*up//(factor*factor)) if down==1 else 1
    root=value.rope(height,width,prefix,'cpu')
    full=transport_context(root,height,width,prefix,ph,pw,prefix*copies,image_first=True,sequence_axis=1)
    local=value.rope(box.height,box.width,prefix,'cpu',partition=Coordinates(height,width,box))
    actual=transport_context(local,box.height,box.width,prefix,lh,lw,prefix*copies,image_first=True,sequence_axis=1)
    y,x=box.top*up//down//factor,box.left*up//down//factor
    image=full[:,:ph*pw].reshape(1,ph,pw,-1)[:,y:y+lh,x:x+lw].flatten(1,2)
    torch.testing.assert_close(actual,torch.cat((image,full[:,ph*pw:]),1),atol=0,rtol=0)


@pytest.mark.parametrize('up,down',[(2,1),(3,1),(3,2),(1,2),(3,4)])
@pytest.mark.parametrize('hybrid',[False,True])
@pytest.mark.parametrize('summary',[False,True])
@pytest.mark.parametrize('depth',[0,2])
def test_parent_replay_matches_independent_predictions_repa_and_all_gradients(monkeypatch,up,down,hybrid,summary,depth):
    original=unet.model
    def make(profile,global_summary=False):
        from core.models.moss_image.residual_unet import restore_topology
        value=original('residual')
        spec=deepcopy(value._residual_unet_spec)
        spec['parent_grid']=ParentGrid(down*16,up*16).declaration()
        restore_topology(value,None)
        if hybrid:
            from core.rewiring.hybrid_spec import default_hybrid_spec
            spec=default_hybrid_spec(spec,{'main':value.config.dim})
        restore_topology(value,spec)
        if global_summary:
            from types import SimpleNamespace
            from core.models.moss_image.partition_global import configure_training,NAME
            from moss_image_partition_global_test import OPTIONS
            configure_training(SimpleNamespace(transformer=value,config=OPTIONS))
            with torch.no_grad():getattr(value,NAME).out.weight.normal_(std=.1)
        with torch.no_grad():
            value.parent_token_io.features.fine_input.weight.normal_(std=.01)
            value.parent_token_io.features.phase.normal_(std=.01)
        return value
    monkeypatch.setattr(unet,'model',make)
    unet.test_replay_and_all_gradients_match_independent_tile_graph('parent',summary,depth,shape=(8*down,12*down))
    from core.rewiring.parent_grid import _calls
    assert not _calls.get()


@pytest.mark.parametrize('profile',['parent','parent_hybrid'])
@pytest.mark.parametrize('method',unet.METHODS)
@pytest.mark.parametrize('packed',[False,True])
def test_parent_actual_summary_continuation(tmp_path,profile,method,packed):
    unet.test_actual_unet_summary_continuation(tmp_path,profile,method,packed)


@pytest.mark.parametrize('profile',['parent','parent_hybrid'])
@pytest.mark.parametrize('method',unet.METHODS)
def test_parent_trained_summary_restores_in_generation(tmp_path,profile,method):
    unet.test_trained_unet_summary_restores_in_generation(tmp_path,profile,method)


@pytest.mark.parametrize('up,down',[(3,1),(3,2)])
@pytest.mark.parametrize('method',unet.METHODS)
def test_fractional_and_threefold_parent_actual_continuation(tmp_path,monkeypatch,up,down,method):
    from moss_image_local_refiner_grid_test import topology
    import moss_image_local_refiner_grid_test as factory
    def replaced(value,kind):
        spec=topology(value,kind)
        if kind=='parent':spec['parent_grid']=ParentGrid(down*16,up*16).declaration()
        return spec
    monkeypatch.setattr(factory,'topology',replaced)
    monkeypatch.setattr(unet,'data',large_data)
    original=unet.train
    monkeypatch.setattr(unet,'train',lambda *a,**kw:original(*a,base_resolutions=[128],**kw))
    unet.test_actual_unet_summary_continuation(tmp_path,'parent',method,False)


@pytest.mark.parametrize('method',unet.METHODS)
def test_parent_live_qwen_actual_continuation(tmp_path,method):
    unet.test_actual_unet_summary_continuation(tmp_path,'parent',method,True,text=True)


@pytest.mark.parametrize('mixed',[False,True])
@pytest.mark.parametrize('method',['full','lora','controlnet'])
def test_parent_bf16_summary_masters_stay_fp32(tmp_path,monkeypatch,method,mixed):
    import moss_image_frozen_caption_relora_test as fixture
    original=fixture.source
    monkeypatch.setattr(fixture,'source',lambda root,profile,**kw:original(root,'parent',**kw))
    unet.test_bf16_gated_partition_keeps_global_masters_fp32(tmp_path,method,mixed)


@pytest.mark.parametrize('depth',[0,2])
@pytest.mark.parametrize('method',unet.METHODS)
def test_rational_parent_actual_repa_updates(tmp_path,monkeypatch,method,depth):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_repa_test import stub_teacher,OPTIONS
    import moss_image_local_refiner_grid_test as fixture
    original=fixture.topology
    def topology(value,profile):
        spec=original(value,profile);spec['parent_grid']=ParentGrid(32,48).declaration();return spec
    monkeypatch.setattr(fixture,'topology',topology)
    stub_teacher(monkeypatch);source(tmp_path,'parent')
    trainer=unet.training_owner(tmp_path,tmp_path/'run',method,extra=dict(OPTIONS,repa_align_depth=depth))
    unet.train(trainer,large_data(tmp_path),base_resolutions=[128])
    assert trainer._moss_partition_last_receipt['repa_grid']==([12,12] if depth==0 else [6,6])
    assert list(trainer.output_dir.glob('*.repa.safetensors'))
    assert trainer.repa_projector is not None


@pytest.mark.parametrize('present',[False,True])
def test_parent_source_digest_owns_original_summary_only(present):
    from core.models.moss_image.relora import parent_source_digest
    from core.models.moss_image.partition_global import NAME,identity
    value=unet.model('parent',True);module=getattr(value,NAME)
    value._moss_global_source_identity=identity(module) if present else 'none'
    before=parent_source_digest(value)
    with torch.no_grad():module.out.weight.add_(.1)
    assert (parent_source_digest(value)!=before)==present
    changed=parent_source_digest(value)
    with torch.no_grad():value.parent_token_io.features.phase.add_(.1)
    assert parent_source_digest(value)!=changed


@pytest.mark.parametrize('up,down,expected',[(3,1,4),(3,2,2),(1,2,1),(3,4,1)])
def test_threshold_counts_parent_tokens_and_binds_recipe(up,down,expected):
    from core.models.moss_image.partition import region_count,recipe
    value=unet.model('parent');value._residual_unet_spec['parent_grid']=ParentGrid(down*16,up*16).declaration()
    trainer=unet.owner(value,dict(dit_partition_mode='token_threshold',dit_partition_full_frame_max_tokens=100))
    assert region_count(trainer,torch.zeros(1,8,8,8))==expected
    declaration=recipe(trainer.config,value)
    assert declaration['format']=='moss-partition-parent-v1'
    assert declaration['prefix_policy']=='token-local-copy-area-v1'
    assert declaration['parent_grid']==value._residual_unet_spec['parent_grid']


def embed_source_summary(monkeypatch):
    from types import SimpleNamespace
    from safetensors import safe_open
    from safetensors.torch import save_file
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.partition_global import configure_training,metadata_for,NAME
    from moss_image_partition_global_test import OPTIONS
    import moss_image_frozen_caption_relora_test as fixture
    original=fixture.source
    def source(root,profile,**kwargs):
        original(root,profile,**kwargs)
        path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        value=load_transformer(root/'base',dtype=torch.float32)
        configure_training(SimpleNamespace(transformer=value,config=OPTIONS))
        with torch.no_grad():getattr(value,NAME).out.weight.normal_(std=.1)
        save_file({key:tensor.contiguous() for key,tensor in value.state_dict().items()},str(path),metadata={**metadata,**metadata_for(value)})
    monkeypatch.setattr(fixture,'source',source)


@pytest.mark.parametrize('method',unet.METHODS)
@pytest.mark.parametrize('generation',[False,True])
def test_parent_existing_source_summary_continuation_and_generation(tmp_path,monkeypatch,method,generation):
    embed_source_summary(monkeypatch)
    if generation:unet.test_trained_unet_summary_restores_in_generation(tmp_path,'parent',method)
    else:unet.test_actual_unet_summary_continuation(tmp_path,'parent',method,True)


@pytest.mark.parametrize('profile',['parent','parent_hybrid'])
@pytest.mark.parametrize('method',unet.METHODS)
def test_parent_public_api_create_edit_yaml(tmp_path,monkeypatch,profile,method):
    unet.test_public_unet_global_partition_create_edit_yaml(tmp_path,monkeypatch,profile,method)


@pytest.mark.parametrize('method',unet.METHODS)
def test_parent_changed_partition_contract_refuses_before_update(tmp_path,monkeypatch,method):
    import moss_image_frozen_caption_relora_test as fixture
    original=fixture.source
    monkeypatch.setattr(fixture,'source',lambda root,profile,**kw:original(root,'parent',**kw))
    unet.test_changed_unet_partition_recipe_refuses_before_update(tmp_path,method)


@pytest.mark.parametrize('up,down',[(2,1),(3,1),(3,2),(1,2),(3,4)])
def test_parent_local_features_preserve_full_canvas_phase_and_sampling(up,down):
    from core.models.moss_image.residual_unet import restore_topology
    value=unet.model('parent').double();spec=deepcopy(value._residual_unet_spec)
    spec['parent_grid']=ParentGrid(down*16,up*16).declaration()
    restore_topology(value,None);restore_topology(value,spec)
    io=value.parent_token_io
    with torch.no_grad():
        io.features.fine_input.weight.normal_();io.features.phase.normal_()
    image=torch.randn(1,8,8*down,12*down,dtype=torch.float64)
    packed=lambda tensor:tensor.flatten(2).transpose(1,2)
    full=io.local_features([packed(image)],8*down,12*down,8*up,12*up).reshape(1,8*up,12*up,-1)
    tile=image[...,down:7*down,down:11*down]
    local=io.local_features([packed(tile)],6*down,10*down,6*up,10*up).reshape(1,6*up,10*up,-1)
    torch.testing.assert_close(local[:,up:5*up,up:9*up],full[:,2*up:6*up,2*up:10*up],atol=1e-10,rtol=1e-10)


@pytest.mark.parametrize('up,down,minimum',[(2,1,0),(3,1,1),(3,2,2),(1,2,0),(3,4,2)])
def test_parent_resampling_halo_covers_fine_features(up,down,minimum):
    from core.models.moss_image.partition import effective_halo
    value=unet.model('parent');value._residual_unet_spec['parent_grid']=ParentGrid(down*16,up*16).declaration()
    assert effective_halo(dict(dit_partition_halo_tokens=0),value)==minimum


@pytest.mark.parametrize('up,down',[(2,1),(3,1),(3,2),(1,2),(3,4)])
def test_parent_receipt_and_metrics_count_hidden_image_tokens(up,down):
    from core.models.moss_image.partition import Execution
    value=unet.model('parent');value._residual_unet_spec['parent_grid']=ParentGrid(down*16,up*16).declaration()
    trainer=unet.owner(value,dict(dit_partition_fixed_count=4));metrics={}
    trainer.log_extra_metric=lambda name,current:metrics.update({name:current})
    execution=Execution(trainer,torch.zeros(1,8,8*down,12*down),None,1.)
    assert trainer._moss_partition_last_receipt['parent_shape']==[8*up,12*up]
    assert trainer._moss_partition_last_receipt['token_scope']=='finest_hidden_image_grid'
    counts=[(r.input.height*up//down)*(r.input.width*up//down) for r in execution.plan.regions]
    assert metrics['moss_partition_largest_tokens']==max(counts)
    assert metrics['moss_partition_total_input_tokens']==sum(counts)

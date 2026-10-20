"""Fresh compact parameters join a carried Full optimizer with exact surviving state."""
from pathlib import Path
import pytest
import torch
from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
from core.depth.conversion import construct
from core.depth.artifacts import describe_source,load_exact,publish
from core.depth.resume import sidecar_writer
from core.models.moss_image.loader import load_components


def converted(root,path,operation='add',reset=True):
    parts=load_components(path,torch_dtype=torch.float32);description=describe_source(path,'moss_image')
    teacher=load_exact(parts['transformer'],'moss_image',description)
    topology=getattr(teacher,'_residual_unet_spec',None)
    declarations=[dict(region=r['id'],width=8) for r in topology['regions']] if topology else [dict(region='compact',width=8,start_block=1,end_block=3)]
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[],multiscale_regions=declarations))
    source_stem=path.name.removesuffix('.safetensors');stem=f"carried_step_{int(description['metadata']['step']):06d}"
    options=dict(DEPTH_CONVERSION_DEFAULTS,output_name=stem+'.safetensors',resume_reset_fitted=reset,
        resume_state=str(path.with_name(source_stem+'_state.json')),resume_optimizer=str(path.with_name(source_stem+'_optimizer.pt')))
    ema=path.with_name(source_stem+'_ema_state.pt')
    if ema.exists():options['resume_ema']=str(ema)
    writer=sidecar_writer(options,plan,student,stem,source=description,teacher=teacher)
    output=publish(student,teacher,description,plan,options['output_name'],sidecars=writer)
    return Path(output['model_path']),plan


@pytest.mark.parametrize('layout',['flat','hybrid','rich'])
def test_compact_full_carry_exact_moments_ema_rng_and_next_adamw(tmp_path,monkeypatch,layout):
    import moss_image_native_depth_resume_test as helper
    if layout=='flat':
        original=helper.dataset
        def aligned(root):
            from PIL import Image
            data=original(root)
            for item in data.items:
                with Image.open(item['image_path']) as image:image.resize((64,64)).save(item['image_path'])
                item.update(width=64,height=64)
            return data
        monkeypatch.setattr(helper,'dataset',aligned)
    monkeypatch.setattr(helper,'converted',converted)
    helper.test_full_carry_moments_ema_scheduler_rng_and_independent_next_adamw(tmp_path,monkeypatch,'add',layout,True)


def test_unaligned_saved_source_buffer_refuses_before_publish(tmp_path):
    from moss_image_native_depth_resume_test import source
    path,_,_=source(tmp_path,'flat')
    with pytest.raises(ValueError,match='saved latent buffer is not aligned'):converted(tmp_path,path)
    assert not list(path.parent.glob('carried*'))


def test_inserting_native_and_fine_steps_preserves_named_state(tmp_path,monkeypatch):
    import moss_image_native_depth_resume_test as helper
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    from core.rewiring.spec import validate_spec
    from safetensors.torch import save_file
    import json
    original=helper.package
    def package(root):
        model=original(root)
        from moss_image_training_public_test import topology
        spec=validate_spec(dict(topology(model,preserve=False),multiscale_regions=[dict(region='middle',width=8)]))
        restore_topology(model,spec)
        path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        save_file(model.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
        return model
    native_convert=helper.converted
    def verify(*args,**kwargs):
        output,plan=native_convert(*args,**kwargs)
        assert plan['source_topology']['multiscale_regions']
        assert any(name.startswith('rewiring_multiscale.') for name in plan['fresh_parameters'])
        return output,plan
    monkeypatch.setattr(helper,'converted',verify)
    monkeypatch.setattr(helper,'package',package)
    helper.test_full_carry_moments_ema_scheduler_rng_and_independent_next_adamw(tmp_path,monkeypatch,'add','flat',True)


@pytest.mark.parametrize('target',['flat','width'])
def test_immediate_carried_full_transition_and_ordinary_continuation(tmp_path,monkeypatch,target):
    from copy import deepcopy
    import shutil
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_native_depth_resume_test import source,arguments,train
    from moss_image_structure_transition_test import check_restored_slots,saved_slots
    path,data,config=source(tmp_path,'hybrid');output,plan=converted(tmp_path,path)
    destination=None if target=='flat' else deepcopy(plan['target_topology'])
    if destination is not None:
        for item in destination['multiscale_regions']:item['width']=4
    options=dict(config,dit_structure_transition=True,dit_rewiring_mode='configure',dit_rewiring_spec=destination,vae_swap_token_policy='target_native')
    changed=FullParameterTrainer(model_path=str(output),output_dir=str(output.parent),run_name='carried',resume_from_checkpoint='latest',**arguments(options))
    observed=check_restored_slots(changed,saved_slots(output.parent));train(changed,data,total=6,resume='latest')
    assert observed
    folder=tmp_path/'ordinary';folder.mkdir()
    for file in output.parent.glob('carried_step_000004*'):
        if file.is_file():shutil.copy2(file,folder/file.name)
    options=dict(config,dit_rewiring_mode='inherit',dit_rewiring_spec=destination)
    again=FullParameterTrainer(model_path=str(output),output_dir=str(folder),run_name='carried',resume_from_checkpoint='latest',**arguments(options))
    train(again,data,total=6,resume='latest')
    for name,value in changed.transformer.state_dict().items():torch.testing.assert_close(value,again.transformer.state_dict()[name],rtol=0,atol=0)
    assert again._ema_step_counter==changed._ema_step_counter
    for name,value in changed.ema_shadow.items():torch.testing.assert_close(value,again.ema_shadow[name],rtol=0,atol=0)


def compact_construction(function):
    def build(model,architecture,operations):
        topology=getattr(model,'_residual_unet_spec',None)
        declarations=[dict(region=r['id'],width=8) for r in topology['regions']] if topology else [dict(region='compact',width=8,start_block=1,end_block=3)]
        return function(model,architecture,dict(remove=[],insert=[],multiscale_regions=declarations))
    return build


@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
def test_grouped_compact_moment_repartition_and_replay(tmp_path,monkeypatch,algorithm):
    import moss_image_native_depth_resume_composition_test as helper
    original=helper.dataset
    def aligned(root):
        from PIL import Image
        data=original(root)
        for item in data.items:
            with Image.open(item['image_path']) as image:image.resize((64,64)).save(item['image_path'])
            item.update(width=64,height=64)
        return data
    monkeypatch.setattr(helper,'dataset',aligned);monkeypatch.setattr(helper,'construct',compact_construction(helper.construct))
    helper.test_grouped_source_run_repartitions_named_moments_and_continues(tmp_path,monkeypatch,algorithm)


def test_compact_schedule_free_preserves_group_average_and_update_oracle(tmp_path,monkeypatch):
    import moss_image_depth_schedule_free_test as helper
    monkeypatch.setattr(helper,'construct',compact_construction(helper.construct))
    helper.test_source_state_carry_and_independent_next_schedule_free_update(tmp_path,monkeypatch,'add','rich',True,False)


def test_bad_saved_latent_rank_refuses_before_publish(tmp_path):
    from moss_image_native_depth_resume_test import source
    path,_,_=source(tmp_path,'hybrid');saved=path.with_name('source_step_000002_optimizer.pt')
    payload=torch.load(saved,map_location='cpu',weights_only=True);buffer=payload['_sushi_training_runtime']['latent_buffer'];key=next(iter(buffer))
    buffer[key]=(torch.tensor(0.),buffer[key][1]);torch.save(payload,saved)
    with pytest.raises(ValueError,match='latent buffer tensor'):converted(tmp_path,path)
    assert not list(path.parent.glob('carried*'))


@pytest.mark.parametrize('damage',['nan','shape'])
def test_immediate_flatten_refuses_invalid_source_fine_ema(tmp_path,damage):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_native_depth_resume_test import source,arguments,train
    path,data,config=source(tmp_path,'hybrid');output,_=converted(tmp_path,path)
    ema_path=output.with_name('carried_step_000002_ema_state.pt');ema=torch.load(ema_path,map_location='cpu',weights_only=True)
    key=next(name for name in ema['shadow'] if 'rewiring_multiscale.' in name)
    if damage=='nan':ema['shadow'][key].fill_(float('nan'))
    else:ema['shadow'][key]=ema['shadow'][key].flatten()[:-1]
    torch.save(ema,ema_path)
    options=dict(config,dit_structure_transition=True,dit_rewiring_mode='configure',dit_rewiring_spec=None,vae_swap_token_policy='target_native')
    target=FullParameterTrainer(model_path=str(output),output_dir=str(output.parent),run_name='carried',resume_from_checkpoint='latest',**arguments(options))
    with pytest.raises(ValueError,match='MOSS depth EMA tensor differs'):train(target,data,total=6,resume='latest')

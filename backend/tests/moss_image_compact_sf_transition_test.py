"""Schedule-Free compact Full transitions preserve averaging clocks and next updates."""
from copy import deepcopy
from pathlib import Path
import math
import shutil
import pytest
import torch
from moss_image_depth_schedule_free_test import cpu_factory,options,owner,train
from moss_image_training_public_test import package,topology
from moss_image_vae_swap_test import dataset
from moss_image_compact_depth_carry_test import converted
from core.models.moss_image.schedule_free import GROUP_STATE


def update_oracle(optimizer):
    native=optimizer.step;seen=[]
    def step(*args,**kwargs):
        checks=[];averages=[];previous_k=optimizer.k;previous_step=optimizer.step_count
        for group in optimizer.param_groups:
            average=group[GROUP_STATE];k=optimizer.k;b1,b2=group['betas']
            multiplier=min(1.,(k+1)/max(group['warmup_steps'],1))
            if group['use_radam']:
                beta2t=b2**(k+1);rho_inf=2/(1-b2)-1;rho=rho_inf-2*(k+1)*beta2t/(1-beta2t)
                multiplier=math.sqrt((rho-4)*(rho-2)*rho_inf/((rho_inf-4)*(rho_inf-2)*rho)) if rho>4 else 0.
            rate=group['lr']*multiplier;maximum=max(rate,average['lr_max'])
            weight=(k+1)**group['r']*maximum**group['weight_lr_power'];denominator=average['weight_sum']+weight
            c=weight/denominator if denominator else 0.
            averages.append((group,denominator,maximum))
            for parameter in group['params']:
                if parameter.grad is None:continue
                state=optimizer.state.get(parameter,{});y=parameter.detach().double();z=state.get('z',parameter.detach()).double().clone()
                g=parameter.grad.detach().double();v=state.get('exp_avg_sq',torch.zeros_like(parameter)).double()*b2+(1-b2)*g.square()
                normalized=g/((v/(1-b2**(k+1))).sqrt()+group['eps'])+group['weight_decay']*y
                checks.append((parameter,(1-c)*y+c*z+rate*(b1*(1-c)-1)*normalized,z-rate*normalized,v))
        result=native(*args,**kwargs)
        for parameter,y,z,v in checks:
            torch.testing.assert_close(parameter.double(),y,rtol=5e-5,atol=3e-7)
            torch.testing.assert_close(optimizer.state[parameter]['z'].double(),z,rtol=5e-5,atol=3e-7)
            torch.testing.assert_close(optimizer.state[parameter]['exp_avg_sq'].double(),v,rtol=5e-5,atol=3e-7)
        assert optimizer.k==previous_k+1 and optimizer.step_count==previous_step+1
        for group,total,maximum in averages:
            assert math.isclose(group[GROUP_STATE]['weight_sum'],total,rel_tol=1e-12,abs_tol=1e-16)
            assert math.isclose(group[GROUP_STATE]['lr_max'],maximum,rel_tol=1e-12,abs_tol=1e-16)
        seen.append(True);return result
    optimizer.step=step;return seen


@pytest.mark.parametrize('carried',[False,True])
@pytest.mark.parametrize('target',['flat','width'])
@pytest.mark.parametrize('radam',[False,True])
def test_immediate_compact_sf_transition_exact_clocks_next_update_and_replay(tmp_path,monkeypatch,target,radam,carried,*,legacy=False):
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from moss_image_structure_transition_test import check_restored_slots,saved_slots
    cpu_factory(monkeypatch);model=package(tmp_path)
    spec=default_hybrid_spec(topology(model,preserve=False),{'main':model.config.dim})
    config=options(dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec,dit_partition_training_enabled=True,
        dit_partition_fixed_count=2,optimizer_use_radam=radam))
    if not carried:
        from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
        from core.rewiring.spec import validate_spec
        from safetensors.torch import save_file
        import json
        spec=validate_spec(dict(spec,multiscale_regions=[dict(region=r['id'],width=8) for r in spec['regions']]))
        restore_topology(model,spec);config['dit_rewiring_spec']=spec
        path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        save_file(model.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    before=owner(tmp_path/'base',tmp_path/'source',config);data=dataset(tmp_path);step=12 if radam else 2
    train(before,data,total=step)
    source=before.output_dir/f'source_step_{step:06d}.safetensors'
    if carried:output,plan=converted(tmp_path,source)
    else:
        folder=tmp_path/'raw';folder.mkdir()
        for file in source.parent.glob(f'source_step_{step:06d}*'):
            if file.is_file():shutil.copy2(file,folder/file.name.replace('source_step_','carried_step_',1))
        output=folder/f'carried_step_{step:06d}.safetensors';plan=dict(target_topology=spec)
    payload=torch.load(output.with_name(f'carried_step_{step:06d}_optimizer.pt'),map_location='cpu',weights_only=True)
    if legacy:
        from core.models.moss_image.depth_resume import KEY
        from core.rewiring.spec import digest
        from core.models.moss_image.model import load_transformer
        from core.models.moss_image.residual_unet import model_topology_metadata
        from safetensors import safe_open
        from safetensors.torch import save_file,load_file
        import json
        marker=payload['_sushi_training_runtime'][KEY];marker.pop('structural_shapes')
        model=load_transformer(output,dtype=torch.float32);model._depth_conversion['moss_resume']['marker_sha256']=digest(marker)
        with safe_open(str(output),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        metadata.update(model_topology_metadata(model));state_weights=load_file(str(output));save_file(state_weights,str(output),metadata=metadata)
        state_path=output.with_name(f'carried_step_{step:06d}_state.json');state=json.loads(state_path.read_text(encoding='utf-8'))
        state['dit_depth_conversion']=deepcopy(model._depth_conversion);state_path.write_text(json.dumps(state),encoding='utf-8')
        torch.save(payload,output.with_name(f'carried_step_{step:06d}_optimizer.pt'))

    destination=None if target=='flat' else deepcopy(plan['target_topology'])
    if destination is not None:
        for row in destination['multiscale_regions']:row['width']=4
    changed_config=dict(config,dit_structure_transition=True,dit_rewiring_mode='configure',dit_rewiring_spec=destination,vae_swap_token_policy='target_native')
    changed=owner(output,output.parent,changed_config,'latest','carried')
    moments=check_restored_slots(changed,saved_slots(output.parent,step));load=changed.load_optimizer_state;updates=[]
    def restore(position):
        result=load(position)
        assert changed.optimizer.k==payload['k'] and changed.optimizer.step_count==payload['step_count']
        assert [g[GROUP_STATE] for g in changed.optimizer.param_groups]==[g[GROUP_STATE] for g in payload['param_groups']]
        updates.append(update_oracle(changed.optimizer));return result
    monkeypatch.setattr(changed,'load_optimizer_state',restore)
    train(changed,data,total=step+4,resume='latest');assert moments and updates and len(updates[0])==2
    assert output.with_name(f'carried_step_{step+2:06d}_optimizer.pt').is_file()
    assert output.with_name(f'carried_step_{step+2:06d}_state.json').is_file()
    folder=tmp_path/'ordinary';folder.mkdir()
    for file in output.parent.glob(f'carried_step_{step+2:06d}*'):
        if file.is_file():shutil.copy2(file,folder/file.name)
    again=owner(output,folder,dict(config,dit_rewiring_mode='inherit',dit_rewiring_spec=destination),'latest','carried')
    train(again,data,total=step+4,resume='latest')
    for name,value in changed.transformer.state_dict().items():torch.testing.assert_close(value,again.transformer.state_dict()[name],rtol=0,atol=0)
    assert [g[GROUP_STATE] for g in changed.optimizer.param_groups]==[g[GROUP_STATE] for g in again.optimizer.param_groups]
    assert changed.optimizer.k==again.optimizer.k and not torch.cuda.is_initialized()


def raw_source(tmp_path,monkeypatch):
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    from core.rewiring.spec import validate_spec
    from safetensors.torch import save_file
    import json
    cpu_factory(monkeypatch);model=package(tmp_path)
    spec=default_hybrid_spec(topology(model,preserve=False),{'main':model.config.dim})
    spec=validate_spec(dict(spec,multiscale_regions=[dict(region=r['id'],width=8) for r in spec['regions']]))
    restore_topology(model,spec)
    save_file(model.state_dict(),str(tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'),metadata=dict(
        model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    config=options(dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec,dit_partition_training_enabled=True,dit_partition_fixed_count=2))
    source=owner(tmp_path/'base',tmp_path/'source',config);data=dataset(tmp_path);train(source,data,total=2)
    folder=tmp_path/'raw';folder.mkdir()
    for file in source.output_dir.glob('source_step_000002*'):
        if file.is_file():shutil.copy2(file,folder/file.name.replace('source_step_','carried_step_',1))
    return folder/'carried_step_000002.safetensors',data,config


@pytest.mark.parametrize('damage',['average','global','clock','nan','shape','merge','split','count'])
def test_sf_transition_refuses_unverifiable_source_and_group_history(tmp_path,monkeypatch,damage):
    path,data,config=raw_source(tmp_path,monkeypatch);saved=path.with_name('carried_step_000002_optimizer.pt')
    payload=torch.load(saved,map_location='cpu',weights_only=True)
    if damage=='average':payload['param_groups'][0][GROUP_STATE]['weight_sum']=-1.
    elif damage=='global':payload['weight_sum']=float('nan')
    elif damage=='clock':payload['k']+=1
    elif damage in ('nan','shape'):
        number=next(number for names,group in zip(payload['_sushi_param_names'],payload['param_groups'])
            for name,number in zip(names,group['params']) if 'rewiring_multiscale.' in name and number in payload['state'])
        if damage=='nan':payload['state'][number]['z'].fill_(float('nan'))
        else:payload['state'][number]['z']=payload['state'][number]['z'].flatten()[:-1]
    elif damage=='merge':
        name=payload['_sushi_param_names'][0].pop(0);number=payload['param_groups'][0]['params'].pop(0)
        payload['_sushi_param_names'][1].append(name);payload['param_groups'][1]['params'].append(number)
    elif damage=='split':
        payload['_sushi_param_names'][0].extend(payload['_sushi_param_names'][1]);payload['_sushi_param_names'][1]=[]
        payload['param_groups'][0]['params'].extend(payload['param_groups'][1]['params']);payload['param_groups'][1]['params']=[]
    else:
        payload['_sushi_param_names'].append([]);group=deepcopy(payload['param_groups'][0]);group['params']=[];payload['param_groups'].append(group)
    torch.save(payload,saved)
    target=owner(path,path.parent,dict(config,dit_structure_transition=True,dit_rewiring_spec=None,vae_swap_token_policy='target_native'),'latest','carried')
    with pytest.raises(ValueError,match='Schedule-Free'):train(target,data,total=6,resume='latest')



def test_legacy_carried_sf_marker_uses_loaded_source_geometry(tmp_path,monkeypatch):
    test_immediate_compact_sf_transition_exact_clocks_next_update_and_replay(tmp_path,monkeypatch,'width',False,True,legacy=True)

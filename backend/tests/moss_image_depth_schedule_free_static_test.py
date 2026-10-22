"""CPU-only validation/transport for packed SF state; no CUDA update acceptance."""
from copy import deepcopy
from pathlib import Path
import pytest
import torch
from core.models.moss_image.schedule_free import validate_parameter_state
from core.depth.conversion import construct
from core.depth.resume import sidecar_writer
from core.depth.artifacts import publish
from moss_image_native_depth_resume_test import by_name
from moss_image_depth_schedule_free_boundaries_test import saved,loaded


def packed(count=256):
    return dict(is_8bit=True,z=(torch.arange(count)%256).to(torch.uint8),exp_avg_sq=torch.full((count,),128,dtype=torch.uint8),
        absmax_z=torch.ones((count+255)//256),absmax2=torch.ones((count+255)//256))


@pytest.mark.parametrize('damage',[None,'scale-size','scale-nan','scale-negative','code-dtype','variance-dtype'])
def test_packed_state_schema_without_cuda(damage):
    parameter=torch.nn.Parameter(torch.zeros(16,16));row=packed()
    if damage=='scale-size':row['absmax_z']=torch.ones(2)
    elif damage=='scale-nan':row['absmax2'].fill_(float('nan'))
    elif damage=='scale-negative':row['absmax_z'].fill_(-1)
    elif damage=='code-dtype':row['z']=row['z'].to(torch.int8)
    elif damage=='variance-dtype':row['exp_avg_sq']=row['exp_avg_sq'].float()
    if damage is None:validate_parameter_state(row,parameter,use_8bit=True)
    else:
        with pytest.raises(ValueError):validate_parameter_state(row,parameter,use_8bit=True)
    assert not torch.cuda.is_initialized()


def test_conversion_preserves_synthetic_uint8_codes_and_float32_scales(tmp_path,saved):
    _,_,description,teacher,options=loaded(tmp_path,saved)
    file=Path(options['resume_optimizer']);payload=torch.load(file,map_location='cpu',weights_only=True)
    names={number:name for paths,group in zip(payload['_sushi_param_names'],payload['param_groups']) for name,number in zip(paths,group['params'])}
    number=next(key for key,row in payload['state'].items() if row['z'].numel()>=4096)
    expected=packed(payload['state'][number]['z'].numel());payload['state'][number]=deepcopy(expected)
    for group in payload['param_groups']:group['use_8bit']=True
    torch.save(payload,file)
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[dict(before=2,donor=1,count=1)]))
    writer=sidecar_writer(options,plan,student,'carried_step_000002',source=description,teacher=teacher)
    output=Path(publish(student,teacher,description,plan,'carried_step_000002.safetensors',sidecars=writer)['model_path'])
    state=by_name(torch.load(output.with_name('carried_step_000002_optimizer.pt'),map_location='cpu',weights_only=True))
    name='transformer.'+plan['parameter_map'][names[number].removeprefix('transformer.')]
    for key,value in expected.items():
        if isinstance(value,torch.Tensor):torch.testing.assert_close(state[name][key],value,rtol=0,atol=0);assert state[name][key].dtype==value.dtype
        else:assert state[name][key]==value
    for name in plan['fresh_parameters']:assert not state.get('transformer.'+name)
    assert not torch.cuda.is_initialized()

"""Real CUDA partial-block reduction against first-step optimizer arithmetic."""
from copy import deepcopy
import pytest
import torch

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='real optimizer CUDA kernels')


@pytest.mark.parametrize('kind',['adamw','lion'])
@pytest.mark.parametrize('count',[1,31,32,33,255,256,257,511])
@pytest.mark.parametrize('cautious',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_partial_blocks_have_valid_scales_and_exact_resume(kind,count,cautious,dtype):
    from core.training.optimizers.adamw8bit_ringbuffer import AdamW8bit_RingBuffer
    from core.training.optimizers.lion8bit_ringbuffer import Lion8bit_RingBuffer
    cls=AdamW8bit_RingBuffer if kind=='adamw' else Lion8bit_RingBuffer
    values=torch.linspace(-.8,.9,count,device='cuda',dtype=dtype)
    grad=torch.cos(torch.arange(count,device='cuda').float()*.37).to(dtype)
    if kind=='adamw':grad[::9]=0
    param=torch.nn.Parameter(values.clone())
    options=dict(lr=.01,betas=(.9,.99),weight_decay=.1,cautious=cautious)
    optimizer=cls([param],**options)
    param.grad=grad.clone();optimizer.step()
    g=grad.float();moment=.1*g;variance=.01*g.square()
    if kind=='adamw' and cautious:
        for start in range(0,count,256):
            mask=(g[start:start+256]!=0).float()
            moment[start:start+256]*=mask/mask.mean().clamp_min(.001)
    expected=values.float()*.999
    expected-=.01*(moment/.1/(torch.sqrt(variance/.01)+1e-8) if kind=='adamw' else torch.sign(g))
    rounded=expected.to(dtype)
    if dtype==torch.bfloat16:
        # CUDA FMA can select the adjacent BF16 value at a rounding boundary.
        upper=torch.nextafter(rounded,torch.full_like(rounded,float('inf'))).float()
        lower=torch.nextafter(rounded,torch.full_like(rounded,float('-inf'))).float()
        assert torch.all((param.float()>=lower)&(param.float()<=upper))
    else:torch.testing.assert_close(param,rounded,atol=2e-6,rtol=2e-5)
    state=optimizer.state[param]
    maxima=torch.stack([((moment if kind=='adamw' else .01*g)[start:start+256]).abs().max() for start in range(0,count,256)]).clamp_min(1e-12)
    torch.testing.assert_close(state['absmax1' if kind=='adamw' else 'absmax'],maxima,atol=1e-8,rtol=2e-6)
    if kind=='adamw':
        vmax=torch.stack([variance[start:start+256].max() for start in range(0,count,256)]).clamp_min(1e-12)
        torch.testing.assert_close(state['absmax2'],vmax,atol=1e-8,rtol=2e-6)
    restored_param=torch.nn.Parameter(param.detach().clone())
    restored=cls([restored_param],**options);restored.load_state_dict(deepcopy(optimizer.state_dict()))
    next_grad=(grad.float()*.73+.03).to(dtype)
    param.grad=next_grad.clone();restored_param.grad=next_grad.clone()
    optimizer.step();restored.step()
    assert torch.equal(param,restored_param)
    for key,value in optimizer.state[param].items():
        other=restored.state[restored_param][key]
        assert torch.equal(value,other) if torch.is_tensor(value) else value==other

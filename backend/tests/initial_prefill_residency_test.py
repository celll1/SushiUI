"""Execute the real shared startup prefill block with synthetic pixels and CPU tensors."""
import ast
import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from core.training import optimizer_residency as residency
from core.training.sample_occurrence import source_identity,text_buffer_key
from core.training.startup_timing import startup_stage
from core.training import startup_timing


class Moment:
    def __init__(self,device,events):self.device=torch.device(device);self.events=events
    def to(self,device):self.events.append(('moment',str(device)));return Moment(device,self.events)


def prefill_block():
    path=Path(__file__).parents[1]/'core/training/base_trainer.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    node=next(node for node in ast.walk(tree) if isinstance(node,ast.With) and any(
        isinstance(item.context_expr,ast.Call) and isinstance(item.context_expr.func,ast.Name)
        and item.context_expr.func.id=='initial_prefill_residency' for item in node.items))
    function=ast.parse('def invoke():\n    pass').body[0]
    function.body=[node,ast.parse('return swap_buffer,latent_swap_buffer').body[0]]
    return compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),'real-initial-prefill','exec')


@pytest.mark.parametrize('text,vae,failure',[
    (text,vae,failure) for text,vae in [(True,True),(True,False),(False,True),(False,False)]
    for failure in [None,'text','latent','cancel']
    if not (failure=='text' and not text or failure in ('latent','cancel') and not vae)])
def test_initial_wiring_preserves_payload_rng_and_restores_owned_state(monkeypatch,text,vae,failure):
    events=[];parameter=torch.nn.Parameter(torch.tensor([1.]))
    state={'moment':Moment('cuda:0',events),'step':torch.tensor(71.)}
    monkeypatch.setattr(residency,'torch',SimpleNamespace(Tensor=(torch.Tensor,Moment),cuda=SimpleNamespace(empty_cache=lambda:None)))
    owner=SimpleNamespace(optimizer=SimpleNamespace(state={parameter:state}),
        _main_model_module=lambda:SimpleNamespace(parameters=lambda:[parameter]),
        is_sdxl=False,is_moss_image=False,device='cuda:0',text_encoder=SimpleNamespace(parameters=lambda:iter([parameter])),
        arch=SimpleNamespace(cfg_null_stage='caption'),log_prefix='[synthetic]',debug_vram=False,
        _temporal_spec=lambda:None,_aux_to_cpu=lambda value:value)
    for component in ('main_model','text_encoder','vae'):
        for device in ('cpu','gpu'):
            setattr(owner,f'move_{component}_to_{device}',lambda c=component,d=device:events.append((c,d)))
    def relocate(device):state['moment']=state['moment'].to(device)
    owner._relocate_main_model_optimizer_state=relocate
    owner._relocate_text_encoder_optimizer_state=lambda device:events.append(('text_state',str(device)))
    def caption(value,**kwargs):
        events.append(('encode','text'))
        if failure=='text':raise ValueError('synthetic text failure')
        return torch.randn(2),{'mask':torch.ones(2)}
    def latent(**kwargs):
        events.append(('encode','latent'))
        if failure=='latent':raise ValueError('synthetic VAE failure')
        if failure=='cancel':raise KeyboardInterrupt('synthetic cancellation')
        return torch.randn(1,2,2)
    owner.encode_caption=caption;owner.encode_image=latent;owner._check_stop_requested=lambda:None
    items=[({'image_path':f'synthetic/{i}.png','width':32,'height':32,'caption':f'caption-{i}'},SimpleNamespace(unique_id='synthetic')) for i in range(4)]
    namespace=dict(self=owner,batches=[items[:2],items[2:]],swap_buffer={} if text else None,
        text_encoding_mode='swap_onthefly' if text else 'pre_encoded_cache',
        latent_encoding_mode='swap_onthefly' if vae else 'onthefly',text_encoding_swap_interval=2,latent_encoding_swap_interval=2,
        progress_callback=lambda **kwargs:None,_cfg_null_rate=0,use_reference_images=False,bucket_strategy='fit',
        initial_prefill_residency=residency.initial_prefill_residency,nullcontext=nullcontext,startup_stage=startup_stage,
        torch=torch,tqdm=lambda values,**kwargs:values,text_buffer_key=text_buffer_key,source_identity=source_identity,
        Image=SimpleNamespace(open=lambda path:Image.new('RGB',(32,32))),log_reuse=lambda owner:None)
    exec(prefill_block(),namespace)
    rows=[];token=startup_timing._active.set(startup_timing.StartupTiming(emit=rows.append))
    try:
        _assert_prefill_result(namespace,items,events,text,vae,failure)
    finally:
        startup_timing._active.reset(token)
    workloads={row['phase']:row['workload'] for line in rows
        if (row:=json.loads(line.split(' ',1)[1]))['event']=='workload'}
    if text:
        data=workloads['text_swap_prefill'];requests=1 if failure=='text' else 4
        assert data['counts']['text_requests']==requests
        assert data['operations']['text_encoding']['calls']==requests
        assert data['operations'].get('text_result_to_cpu',{}).get('calls',0)==(0 if failure=='text' else 4)
    else:assert 'text_swap_prefill' not in workloads
    if text or vae:
        assert events.count(('main_model','cpu'))==events.count(('main_model','gpu'))==1
        assert events.count(('moment','cpu'))==events.count(('moment','cuda:0'))==1
        assert state['moment'].device==torch.device('cuda:0')
    else:assert not events
    assert state['step'].item()==71 and not torch.cuda.is_initialized()


def _assert_prefill_result(namespace,items,events,text,vae,failure):
    torch.manual_seed(1185);initial=torch.get_rng_state()
    if failure is None:
        text_buffer,latent_buffer=namespace['invoke']()
        expected_rng=torch.get_rng_state()
        torch.set_rng_state(initial)
        for item,_ in items:
            if text:
                embedding,aux,caption_value=text_buffer[text_buffer_key(item)]
                torch.testing.assert_close(embedding,torch.randn(2),rtol=0,atol=0)
                assert caption_value==item['caption'] and torch.equal(aux['mask'],torch.ones(2))
        for item,_ in items:
            if vae:
                latent_value,caption_value=latent_buffer[source_identity(item)]
                torch.testing.assert_close(latent_value,torch.randn(1,2,2),rtol=0,atol=0)
                assert caption_value==item['caption']
        assert torch.equal(torch.get_rng_state(),expected_rng)
        assert events.count(('encode','text'))==(4 if text else 0)
        assert events.count(('encode','latent'))==(4 if vae else 0)
    else:
        with pytest.raises(KeyboardInterrupt if failure=='cancel' else ValueError):namespace['invoke']()


def test_cpu_adamw_moments_and_next_update_are_unchanged():
    parameters=[torch.nn.Parameter(torch.tensor([1.,2.])) for _ in range(2)]
    optimizers=[torch.optim.AdamW([p],lr=.01) for p in parameters]
    for p,opt in zip(parameters,optimizers):p.grad=torch.ones_like(p);opt.step()
    owner=SimpleNamespace(optimizer=optimizers[0],_main_model_module=lambda:SimpleNamespace(parameters=lambda:[parameters[0]]),
        move_main_model_to_cpu=lambda:None,move_main_model_to_gpu=lambda:None,
        move_text_encoder_to_cpu=lambda:None,move_vae_to_cpu=lambda:None)
    before=deepcopy(optimizers[0].state_dict())
    with residency.initial_prefill_residency(owner,text=True,vae=True) as combined:assert combined
    for key,value in before['state'][0].items():torch.testing.assert_close(value,optimizers[0].state_dict()['state'][0][key],rtol=0,atol=0)
    for opt in optimizers:opt.step()
    torch.testing.assert_close(*parameters,rtol=0,atol=0)

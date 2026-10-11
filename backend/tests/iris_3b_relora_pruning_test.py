"""Iris foundation ReLoRA pruning math, real merge and continuation boundaries."""
from copy import deepcopy
import math
import pytest
import torch
import yaml
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_component_contract_test import package


def expected(tensor,strategy,ratio,generator):
    if ratio==0:return tensor.clone()
    if ratio==1:return torch.zeros_like(tensor)
    if strategy=='random_pruning':
        return tensor*(torch.rand(tensor.shape,generator=generator)>ratio)
    values=tensor.abs().flatten().sort().values
    position=(values.numel()-1)*ratio
    low=math.floor(position);high=math.ceil(position)
    threshold=values[low]*(high-position)+values[high]*(position-low) if low!=high else values[low]
    return tensor*(tensor.abs()>threshold)


@pytest.mark.parametrize('strategy',['magnitude_pruning','random_pruning'])
@pytest.mark.parametrize('ratio',[0,.5,1])
def test_actual_iris_pruning_merge_and_resume(tmp_path,monkeypatch,strategy,ratio):
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    from core.training.relora_trainer import ReLoRATrainer
    from core.training import relora_utils
    first,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');first.cleanup()
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method='relora',total_steps=4,
        optimizer='adamw',optimizer_reset_strategy=strategy,optimizer_pruning_ratio=ratio,
        relora_merge_every=2,restart_warmup_steps=0)
    section=yaml.safe_load(TrainingConfigGenerator.generate_relora_config(request.model_dump(),
        run_name='prune',base_model_path=str(root),output_dir=str(tmp_path)))['config']['process'][0]['network']['relora']
    assert section['optimizer_pruning_ratio']==ratio and section['optimizer_reset_strategy']==strategy
    # Public Iris ReLoRA remains gated; exercise its foundation implementation only.
    monkeypatch.setattr(ReLoRATrainer,'_refuse_unsupported_relora',staticmethod(lambda _:None))
    original=relora_utils.reset_optimizer_state;calls=[]
    def reset(optimizer,**kw):
        selected=kw['trainable_param_ids'];generator=torch.Generator().set_state(torch.random.get_rng_state())
        reference={}
        for group in optimizer.param_groups:
            for parameter in group['params']:
                if id(parameter) not in selected:continue
                state=optimizer.state.get(parameter,{})
                for key in ('exp_avg','exp_avg_sq'):
                    if key in state:reference[(parameter,key)]=expected(state[key],strategy,ratio,generator)
        assert reference
        steps={p:state['step'].clone() for p,state in optimizer.state.items()}
        result=original(optimizer,**kw)
        for (parameter,key),value in reference.items():
            torch.testing.assert_close(optimizer.state[parameter][key],value,rtol=0,atol=0)
        for p,step in steps.items():torch.testing.assert_close(optimizer.state[p]['step'],step,rtol=0,atol=0)
        calls.append(len(reference));return result
    monkeypatch.setattr(relora_utils,'reset_optimizer_state',reset)
    args=dict(model_path=str(root),output_dir=str(tmp_path/'prune'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',lora_rank=4,lora_alpha=6,
        relora_merge_every=2,restart_warmup_steps=0,optimizer_reset_strategy=section['optimizer_reset_strategy'],
        optimizer_pruning_ratio=section['optimizer_pruning_ratio'],train_config={'seed':17})
    def run(owner):
        owner.train([data],num_epochs=4,total_steps=4,batch_size=1,optimizer_type='adamw',
            save_every_n_steps=2,max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20,
            sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu')
    owner=ReLoRATrainer(**args)
    try:
        before=deepcopy(owner.transformer.state_dict());run(owner)
        assert owner.merge_count==2 and len(calls)==2
        final=deepcopy(owner.transformer.state_dict())
        assert any(not torch.equal(value,final[name]) for name,value in before.items())
        moments=deepcopy(owner.optimizer.state_dict());rng=torch.random.get_rng_state().clone()
        checkpoint=next(owner.output_dir.glob('*step_000002.safetensors'));owner.cleanup()
        resumed=ReLoRATrainer(**dict(args,resume_from_checkpoint=str(checkpoint)))
        try:
            loaded=[];load=resumed.load_optimizer_state
            def restore(*a,**kw):
                value=load(*a,**kw);loaded.append(value);return value
            monkeypatch.setattr(resumed,'load_optimizer_state',restore)
            run(resumed)
            assert loaded==[True] and resumed.merge_count==2 and len(calls)==3
            assert torch.equal(rng,torch.random.get_rng_state())
            # FP32 continuation is bounded; RNG and step counters remain exact.
            tolerance=2*torch.finfo(torch.float32).eps
            for name,value in resumed.transformer.state_dict().items():torch.testing.assert_close(value,final[name],rtol=0,atol=tolerance)
            assert resumed.optimizer.state_dict()['param_groups']==moments['param_groups']
            for index,state in resumed.optimizer.state_dict()['state'].items():
                for key,value in state.items():
                    reference=moments['state'][index][key]
                    if torch.is_tensor(value):torch.testing.assert_close(value,reference,rtol=0,atol=0 if key=='step' else tolerance)
                    else:assert value==reference
            assert torch.equal(rng,torch.random.get_rng_state())
        finally:resumed.cleanup()
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('value',[-.1,1.1,float('nan'),float('inf'),True,'0.5',None])
def test_raw_pruning_ratio_refused_before_model_guard(value,monkeypatch,tmp_path):
    from core.training.relora_trainer import ReLoRATrainer
    def forbidden(*a,**kw):pytest.fail('invalid pruning ratio reached model guard')
    monkeypatch.setattr(ReLoRATrainer,'_refuse_unsupported_relora',staticmethod(forbidden))
    with pytest.raises(ValueError,match='optimizer_pruning_ratio'):
        ReLoRATrainer(model_path='absent',output_dir=str(tmp_path),optimizer_pruning_ratio=value)
    from core.training.training_config import TrainingConfigGenerator
    monkeypatch.setattr(TrainingConfigGenerator,'generate_lora_config',staticmethod(forbidden))
    with pytest.raises(ValueError,match='optimizer_pruning_ratio'):
        TrainingConfigGenerator.generate_relora_config({'optimizer_pruning_ratio':value},
            run_name='invalid',base_model_path='absent',output_dir=str(tmp_path))


@pytest.mark.parametrize('value',[-.1,1.1,float('nan'),float('inf')])
def test_api_pruning_ratio_contract(value):
    from api.routes import TrainingRunCreateRequest
    with pytest.raises(ValueError,match='optimizer_pruning_ratio'):
        TrainingRunCreateRequest(base_model_path='iris',training_method='relora',optimizer_pruning_ratio=value)


def test_public_iris_relora_gate_is_preserved(package,tmp_path,monkeypatch):
    from core.training.relora_trainer import ReLoRATrainer
    def forbidden(*a,**kw):pytest.fail('public Iris ReLoRA reached model weights')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',forbidden)
    with pytest.raises(ValueError,match='ReLoRA is not supported.*iris_3b'):
        ReLoRATrainer(model_path=str(package),output_dir=str(tmp_path/'public'),device='cpu')


@pytest.mark.parametrize('strategy',['magnitude_pruning','random_pruning'])
@pytest.mark.parametrize('ratio',[0,.5,1])
def test_factored_adafactor_pruning_matches_independent_masks(strategy,ratio):
    from types import SimpleNamespace
    from core.training.relora_utils import reset_optimizer_collection
    selected=torch.nn.Parameter(torch.zeros(2,3))
    auxiliary=torch.nn.Parameter(torch.zeros(1))
    state={'step':7,'RMS':torch.tensor(.7),
           'exp_avg_sq_row':torch.tensor([1.,4.]),'exp_avg_sq_col':torch.tensor([2.,3.,5.])}
    preserved={'step':9,'exp_avg_sq':torch.tensor([6.])}
    optimizer=SimpleNamespace(state={selected:deepcopy(state),auxiliary:deepcopy(preserved)},
                              param_groups=[{'params':[auxiliary,selected]}])
    torch.manual_seed(47)
    generator=torch.Generator().set_state(torch.get_rng_state())
    reference={key:expected(state[key],strategy,ratio,generator)
               for key in ('exp_avg_sq_row','exp_avg_sq_col')}
    reset_optimizer_collection([optimizer],strategy,ratio,{id(selected)},[selected,auxiliary])
    for key,value in reference.items():
        torch.testing.assert_close(optimizer.state[selected][key],value,rtol=0,atol=0)
    assert optimizer.state[selected]['step']==7
    torch.testing.assert_close(optimizer.state[selected]['RMS'],state['RMS'],rtol=0,atol=0)
    assert optimizer.state[auxiliary]['step']==9
    torch.testing.assert_close(optimizer.state[auxiliary]['exp_avg_sq'],preserved['exp_avg_sq'],rtol=0,atol=0)
    torch.testing.assert_close(torch.get_rng_state(),generator.get_state(),rtol=0,atol=0)

"""Constructor-selected full checkpoints must resume the optimizer and loop."""
import pytest
import torch
from iris_3b_full_trainer_test import setup,cpu_threads
from core.training.full_parameter_trainer import FullParameterTrainer


@pytest.mark.parametrize('selection',['path','latest'])
def test_constructor_checkpoint_reaches_full_loop(tmp_path,monkeypatch,selection):
    owner,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache')
    opts=dict(num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu')
    try:
        owner.train([data],**opts)
        checkpoint=owner.output_dir/'run_step_000002.safetensors'
        expected={name:p.detach().clone() for name,p in owner.transformer.named_parameters()}
        saved=torch.load(checkpoint.with_name('run_step_000002_optimizer.pt'),map_location='cpu',weights_only=False)
        selected=str(checkpoint) if selection=='path' else 'latest'
        resumed=FullParameterTrainer(model_path=str(root),output_dir=str(owner.output_dir),
            device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',
            mixed_precision=False,attention_backend='native',resume_from_checkpoint=selected,
            train_config={'seed':17,'text_encoding_mode':'pre_encoded_cache'})
        loaded=[];steps=[]
        try:
            for name,p in resumed.transformer.named_parameters():
                torch.testing.assert_close(p,expected[name],rtol=0,atol=0)
            original=resumed.load_optimizer_state
            def load(step):
                result=original(step);assert result
                names=resumed._build_ema_param_name_map()
                entries={name:saved['state'][index] for group,group_names in zip(saved['param_groups'],saved['_sushi_param_names'])
                    for index,name in zip(group['params'],group_names)}
                assert len(resumed.optimizer.state)==len(saved['state'])
                for parameter,state in resumed.optimizer.state.items():
                    for key,value in state.items():
                        other=entries[names[id(parameter)]][key]
                        if isinstance(value,torch.Tensor):torch.testing.assert_close(value,other,rtol=0,atol=0)
                        else:assert value==other
                loaded.append(step)
                return result
            resumed.load_optimizer_state=load
            def progress(**event):
                if event.get('phase')=='training':steps.append(event['step'])
            resumed.train([data],**(opts|{'num_epochs':3,'total_steps':3,'progress_callback':progress}))
            assert loaded==[2]
            assert steps==[3]
            assert {float(s['step']) for s in resumed.optimizer.state.values()}=={3.}
            assert (resumed.output_dir/'run_step_000003.safetensors').is_file()
        finally:resumed.cleanup()
    finally:owner.cleanup()


def test_explicit_loop_resume_none_is_preserved(monkeypatch):
    from core.training.base_trainer import BaseTrainer
    owner=FullParameterTrainer.__new__(FullParameterTrainer)
    owner.is_yue2=False;owner.resume_from_checkpoint='saved.safetensors'
    monkeypatch.setattr(BaseTrainer,'train',lambda self,*a,**kw:kw)
    assert owner.train([],resume_from_checkpoint=None)['resume_from_checkpoint'] is None


@pytest.mark.parametrize('requested,override,expected',[
    ('latest',{},'latest'),('saved.safetensors',{},'saved.safetensors'),
    ('saved.safetensors',{'resume_from_checkpoint':'other.safetensors'},'other.safetensors'),
    (None,{},None)])
def test_shared_full_wrapper_preserves_resume_selection(monkeypatch,requested,override,expected):
    from core.training.base_trainer import BaseTrainer
    owner=FullParameterTrainer.__new__(FullParameterTrainer)
    owner.is_yue2=False;owner.resume_from_checkpoint=requested
    monkeypatch.setattr(BaseTrainer,'train',lambda self,*a,**kw:kw)
    assert owner.train([],**override).get('resume_from_checkpoint')==expected

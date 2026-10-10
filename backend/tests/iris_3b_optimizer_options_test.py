"""Iris must expose ignored optimizer flags and preserve the Lion refusal."""
import pytest
import torch
from iris_3b_full_trainer_test import setup,cpu_threads


OPTIONS={
    'optimizer_cautious':True,
    'optimizer_schedule_free':True,
    'optimizer_schedule_free_r':.25,
    'optimizer_schedule_free_weight_lr_power':1.5,
    'optimizer_use_radam':True,
}


def training_options():
    return dict(num_epochs=1,total_steps=1,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu',
        lr_scheduler_type='constant')


@pytest.mark.parametrize('key,value',OPTIONS.items())
def test_plain_adamw_reports_ringbuffer_only_options(tmp_path,monkeypatch,capsys,key,value):
    owner,data,_=setup(tmp_path,monkeypatch,'pre_encoded_cache',optimizer_options={key:value})
    try:
        owner.train([data],**training_options(),optimizer_type='adamw')
        lines=capsys.readouterr().out.splitlines()
        assert any(key in line and "not supported by 'adamw'" in line
                   and 'will not be applied' in line for line in lines)
        assert type(owner.optimizer) is torch.optim.AdamW
        assert {float(state['step']) for state in owner.optimizer.state.values()}=={1.}
        assert (owner.output_dir/'run_step_000001.safetensors').is_file()
    finally:owner.cleanup()


def test_lion_schedule_free_refuses_before_factory_fallback(tmp_path,monkeypatch):
    from core.training.optimizer_factory import OptimizerFactory
    owner,data,_=setup(tmp_path,monkeypatch,'pre_encoded_cache',
                       optimizer_options={'optimizer_schedule_free':True})
    def forbidden(*args,**kwargs):
        raise AssertionError('Invalid Lion Schedule-Free reached optimizer factory')
    monkeypatch.setattr(OptimizerFactory,'create_optimizer',forbidden)
    try:
        with pytest.raises(ValueError,match='momentum buffer'):
            owner.train([data],**training_options(),optimizer_type='lion8bit_ringbuffer')
        assert not (owner.output_dir/'run_step_000001.safetensors').exists()
    finally:owner.cleanup()

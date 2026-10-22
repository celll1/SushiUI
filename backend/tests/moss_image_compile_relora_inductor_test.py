"""Physical Inductor must observe ReLoRA's in-place merged base updates."""
import os
import pytest
import torch
from moss_image_compile_adapters_inductor_test import setup,report


@pytest.mark.skipif(os.environ.get('SUSHIUI_MOSS_CPU_INDUCTOR')!='1',reason='requires CPU C++ toolchain; opt in explicitly')
def test_actual_inductor_relora_merges_match_eager_training(tmp_path,monkeypatch):
    from moss_image_loader_test import saved_components
    from moss_image_control_training_test import dataset,train
    from moss_image_relora_accumulation_test import owner
    metrics,counters=setup(monkeypatch);saved_components(tmp_path);data=dataset(tmp_path)
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=2,save_every_n_steps=2,
        text_encoding_mode='onthefly_gpu')
    eager=owner(tmp_path,tmp_path/'eager'/'run','joint',gas=2,every=2,
        extra=dict(torch_compile='off',torch_compile_dynamic=False))
    before={name:value.clone() for name,value in eager.transformer.state_dict().items()}
    train(eager,data,**options)
    value=owner(tmp_path,tmp_path/'compiled'/'run','joint',gas=2,every=2,
        extra=dict(torch_compile='default',torch_compile_dynamic=False))
    train(value,data,**options)
    assert value.merge_count==eager.merge_count==3
    assert value._optimizer_update_step==eager._optimizer_update_step==3
    assert any(not torch.equal(tensor,value.transformer.state_dict()[name]) for name,tensor in before.items())
    for component in ('transformer','text_encoder'):
        for name,tensor in getattr(eager,component).state_dict().items():
            torch.testing.assert_close(tensor,getattr(value,component).state_dict()[name],atol=3e-6,rtol=3e-6,msg=name)
    assert all(item['status']=='executed' for item in value.transformer._moss_compile_report['blocks'].values())
    left=eager.optimizer.state_dict()['state'];right=value.optimizer.state_dict()['state'];assert left.keys()==right.keys()
    for key,state in left.items():
        for name,tensor in state.items():
            actual=right[key][name]
            if torch.is_tensor(tensor):torch.testing.assert_close(tensor,actual,atol=3e-6,rtol=3e-6)
            else:assert tensor==actual
    report(metrics,counters,'joint-relora-three-merges')

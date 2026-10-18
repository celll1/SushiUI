"""All adapter methods bind compile mode/dynamic policy before continuation updates."""
import shutil
import pytest
import torch
from moss_image_compile_test import backend


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_changed_compile_recipe_refuses_pending_resume(tmp_path,monkeypatch,method):
    from moss_image_loader_test import saved_components
    from moss_image_control_training_test import dataset,train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    graphs,calls=backend(monkeypatch);saved_components(tmp_path);data=dataset(tmp_path)
    def create(folder,mode='default',dynamic=False,resume=None):
        config=dict(torch_compile=mode,torch_compile_dynamic=dynamic)
        if method=='lora':
            from moss_image_text_training_test import owner
            return owner(tmp_path,folder,joint=True,resume=resume,checkpointing=True,**config)
        if method=='relora':
            from moss_image_relora_accumulation_test import owner
            return owner(tmp_path,folder,'joint',gas=3,every=2,resume=resume,extra=config)
        from moss_image_control_training_test import owner
        return owner(tmp_path,folder,resume,train_config=dict(config,gradient_checkpointing=True))
    options=dict(total_steps=4,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=2,
        text_encoding_mode='onthefly_gpu')
    value=create(tmp_path/'compiled'/'run');train(value,data,**options)
    assert graphs and all(item['status']=='executed' for item in value.transformer._moss_compile_report['blocks'].values())
    file=next(value.output_dir.glob('*step_000002_optimizer.pt'))
    runtime=torch.load(file,map_location='cpu',weights_only=True)[RUNTIME_KEY]
    assert runtime['gradients'] and runtime['recipe']['block_compile']['mode']=='default'
    for index,(mode,dynamic) in enumerate([('off',False),('reduce-overhead',False),('default',True)]):
        folder=tmp_path/f'invalid{index}'/'run';folder.mkdir(parents=True)
        for file in value.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
        resumed=create(folder,mode,dynamic,'latest')
        with pytest.raises(ValueError,match='recipe|runtime|contract'):train(resumed,data,'latest',**options)
        assert resumed._optimizer_update_step==0
    assert not torch.cuda.is_initialized()

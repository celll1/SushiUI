"""CPU-stored checkpoint inputs through real training and strict continuation."""
import shutil
import pytest
import torch
from moss_image_checkpoint_offload_test import observe


def flags(mode):return dict(cpu_offload_checkpointing=mode=='cpu',async_cpu_offload_checkpointing=mode=='pinned',gradient_checkpointing=True)


def collect(monkeypatch,mode,extra=None):
    import moss_image_unet_partition_test as existing
    original=existing.training_owner;values=[]
    def owner(*args,extra=None,**kwargs):
        trainer=original(*args,extra=dict(extra or {},**flags(mode)),**kwargs);values.append(trainer);return trainer
    monkeypatch.setattr(existing,'training_owner',owner)
    return values


@pytest.mark.parametrize('mode',['cpu','pinned'])
@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('profile',['gated','parent_hybrid'])
def test_actual_packed_unet_summary_qwen_optimizer_resume(tmp_path,monkeypatch,mode,method,profile):
    from moss_image_unet_partition_test import test_actual_unet_summary_continuation
    events=observe(monkeypatch);values=collect(monkeypatch,mode)
    test_actual_unet_summary_continuation(tmp_path,profile,method,True,text=True)
    assert values and all(value.transformer._moss_checkpoint_input_offload==mode for value in values)
    assert any(kind=='unpack' and size>0 for kind,pinned,size in events)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['cpu','pinned'])
@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_partition_export_generation_and_cleanup(tmp_path,monkeypatch,mode,method):
    from moss_image_unet_partition_test import test_trained_unet_summary_restores_in_generation
    events=observe(monkeypatch);values=collect(monkeypatch,mode)
    test_trained_unet_summary_restores_in_generation(tmp_path,'hybrid',method)
    assert values and any(kind=='unpack' and size>0 for kind,pinned,size in events)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['cpu','pinned'])
@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_compiled_pending_gradients_continue_and_changed_offload_refuses(tmp_path,monkeypatch,mode,method):
    from moss_image_compile_test import backend
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    graphs,calls=backend(monkeypatch);events=observe(monkeypatch)
    source(tmp_path,'native');items=data(tmp_path)
    def create(folder,policy=mode,resume=None):
        options=dict(cpu_offload_checkpointing=policy=='cpu',async_cpu_offload_checkpointing=policy=='pinned',
            gradient_checkpointing=True,gradient_accumulation_steps=3,torch_compile='default',torch_compile_dynamic=False)
        return training_owner(tmp_path,folder,method,text=True,resume=resume,extra=options)
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=2,
        base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    baseline=create(tmp_path/'baseline'/'run');train(baseline,items,**options)
    runtime=torch.load(next(baseline.output_dir.glob('*step_000002_optimizer.pt')),map_location='cpu',weights_only=True)[RUNTIME_KEY]
    assert runtime['gradients'] and runtime['recipe']['checkpoint_input_offload']['mode']==mode
    assert runtime['recipe']['block_compile']['mode']=='default'
    def copy(folder):
        folder.mkdir(parents=True)
        for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    folder=tmp_path/'resumed'/'run';copy(folder)
    resumed=create(folder,resume='latest');train(resumed,items,'latest',**options)
    for component in ('transformer','text_encoder')+ (('controlnet',) if method=='controlnet' else ()):
        for name,value in getattr(baseline,component).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,component).state_dict()[name],atol=1e-6,rtol=1e-6,msg=name)
    left=baseline.optimizer.state_dict()['state'];right=resumed.optimizer.state_dict()['state'];assert left.keys()==right.keys()
    for key,state in left.items():
        for name,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,right[key][name],atol=1e-6,rtol=1e-6)
            else:assert value==right[key][name]
    for index,policy in enumerate(['off','pinned' if mode=='cpu' else 'cpu']):
        folder=tmp_path/f'invalid{index}'/'run';copy(folder)
        invalid=create(folder,policy,'latest')
        with pytest.raises(ValueError,match='recipe|runtime|contract'):train(invalid,items,'latest',**options)
        assert invalid._optimizer_update_step==0
    assert graphs and any(kind=='unpack' and size>0 for kind,pinned,size in events)
    assert all(item['status']=='executed' for trainer in (baseline,resumed) for item in trainer.transformer._moss_compile_report['blocks'].values())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('pinned',[False,True])
def test_public_cpu_checkpoint_options_create_edit_yaml(tmp_path,monkeypatch,method,pinned):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        extra_training_options=dict(cpu_offload_checkpointing=True,async_cpu_offload_checkpointing=pinned,gradient_checkpointing=True))

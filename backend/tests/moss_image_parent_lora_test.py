"""Parent LoRA owns additive branches while equipped codec IO stays frozen."""
from pathlib import Path
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.training.lora_trainer import LoRATrainer
from core.models.moss_image.model import load_transformer,MOSSImageTransformer
from core.models.moss_image.lora import component,make_session
from core.models.moss_image.topology_adapter import load_session
from core.models.moss_image.residual_unet import native_config
from moss_image_control_training_test import equip_unet


def owner(tmp_path,checkpoint=True,checkpoint_blocks=None,**changes):
    return LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        lora_rank=2,lora_alpha=2,weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',
        mixed_precision=False,train_config={'seed':17,'gradient_checkpointing':checkpoint,'dit_gradient_checkpointing_blocks':checkpoint_blocks,
        'text_encoding_mode':'swap_onthefly','latent_encoding_mode':'swap_onthefly',
        'guidance_loss_weight':.5,'guidance_loss_mix_mode':'blend'},**changes)


@pytest.mark.parametrize('checkpoint',[False,True])
def test_parent_lora_updates_previews_generation_and_base_identity(tmp_path,checkpoint,checkpoint_blocks=None):
    from types import SimpleNamespace
    from PIL import Image
    spec=equip_unet(tmp_path,parent=True)
    trainer=owner(tmp_path,checkpoint,checkpoint_blocks)
    assert trainer.transformer._training_gradient_checkpointing_blocks==(4 if checkpoint_blocks is None else checkpoint_blocks)
    frozen={key:value.detach().clone() for key,value in trainer.transformer.named_parameters() if not value.requires_grad}
    io=trainer.transformer.parent_token_io
    assert all(not value.requires_grad for value in io.parameters())
    image=tmp_path/'image.png';Image.new('RGB',(48,32),(110,70,50)).save(image)
    dataset=SimpleNamespace(unique_id='parent-lora',dataset_root=tmp_path,
        items=[dict(image_path=str(image),caption='a cat',width=48,height=32)],reload_for_epoch=lambda **kwargs:None)
    trainer.train([dataset],num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=1,sample_prompts=[{'positive':'a cat'}],sample_width=48,sample_height=32,
        sample_steps=2,sample_guidance_scale=1.,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode='swap_onthefly',latent_encoding_mode='swap_onthefly')
    assert trainer._optimizer_update_step==2 and list((trainer.output_dir/'samples').glob('*.webp'))
    assert all(torch.equal(value.cpu(),dict(trainer.transformer.named_parameters())[key].cpu()) for key,value in frozen.items())
    artifact=trainer.output_dir/'run_step_000002.safetensors'
    with safe_open(str(artifact),framework='pt',device='cpu') as handle:
        assert handle.metadata()['moss_parent_lora_base_sha256']==trainer._moss_parent_lora_base_digest
        assert not any(key.startswith(('parent_token_io.','moss_unet_gates.')) for key in handle.keys())
    device=next(trainer.transformer.parameters()).device
    loaded=load_transformer(tmp_path/'base',dtype=torch.float32,device=device).eval()
    io=loaded.parent_token_io;weights={key:value.clone() for key,value in io.state_dict().items()}
    x=torch.randn(2,8,2,3,device=device);t=torch.tensor([300.,700.],device=device)
    text=torch.randn(2,5,256,device=device);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],device=device)
    initial=loaded(x,t,text,mask).sample.detach()
    expected=trainer.transformer.eval()(x,t,text,mask).sample.detach()
    assert not torch.equal(expected,initial)
    session=make_session(lambda path:path,lambda *args:None)
    load_session(session,[dict(path=str(artifact),strength=1.)],loaded,component(loaded))
    torch.testing.assert_close(loaded(x,t,text,mask).sample,expected,atol=3e-6,rtol=3e-6)
    session.unload([component(loaded)])
    assert loaded._residual_unet_spec==spec and loaded.parent_token_io is io
    assert torch.equal(loaded(x,t,text,mask).sample,initial)
    assert all(torch.equal(value,io.state_dict()[key]) for key,value in weights.items())
    load_session(session,[dict(path=str(artifact),strength=0.)],loaded,component(loaded))
    assert torch.equal(loaded(x,t,text,mask).sample,initial)
    session.unload([component(loaded)])
    bare=MOSSImageTransformer(**native_config(loaded)).to(device)
    with pytest.raises(ValueError,match='equipped'):load_session(session,[dict(path=str(artifact),strength=1.)],bare,component(bare))
    resumed=owner(tmp_path,checkpoint,checkpoint_blocks,resume_from_checkpoint=str(artifact))
    resumed.transformer.to(device).eval()
    torch.testing.assert_close(resumed.transformer(x,t,text,mask).sample,expected,atol=3e-6,rtol=3e-6)
    target=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    values=load_file(str(target))
    with safe_open(str(target),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values['parent_token_io.features.fine_input.weight'].add_(.01)
    save_file(values,str(target),metadata=metadata)
    with pytest.raises(ValueError,match='same equipped frozen base'):owner(tmp_path,checkpoint,checkpoint_blocks,resume_from_checkpoint=str(artifact))


@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,4,1),(2,4,8,2)])
def test_parent_lora_shared_continuation(tmp_path,monkeypatch,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'lora',mnt,gas,total,checkpoint,parent=True)


def test_parent_lora_topology_edits_refused(tmp_path):
    from core.models.moss_image.training_options import preflight_training
    spec=equip_unet(tmp_path,parent=True)
    values=dict(model_path=str(tmp_path/'base'))
    preflight_training(values,method='lora')
    with pytest.raises(ValueError,match='without edits'):preflight_training(dict(values,dit_rewiring_mode='configure',dit_rewiring_spec=spec),method='lora')

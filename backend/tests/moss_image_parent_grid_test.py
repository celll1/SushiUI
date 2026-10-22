"""MOSS packed parent IO, image-first rotary and variable text-prefix contracts."""
import json
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from core.models.moss_image.model import MOSSImageTransformer,load_transformer,CONFIG_FIELDS
from core.models.moss_image.residual_unet import native_config,restore_topology,model_topology_metadata
from core.models.components.parent_grid import ParentGrid
from core.rewiring.spec import build_spec,OPERATORS
from moss_image_native_test import CONFIG


def parent_spec(model,regions=True):
    return build_spec('moss_image',[dict(name='main',block_count=model.config.num_layers)],
        [dict(id='middle',stream='main',parent=None,start_block=1,end_block=3,down_factor=[2,2],
            **{**OPERATORS,'down':'avg_pool','up':'nearest'})] if regions else [],
        native_config(model),parent_grid=ParentGrid(16,32).declaration())


@pytest.mark.parametrize('checkpoint',[False,True])
@pytest.mark.parametrize('regions',[False,True])
def test_moss_parent_grid_initial_identity_learning_and_batch_capture(tmp_path,checkpoint,regions):
    torch.manual_seed(7)
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).to(torch.get_default_device()).eval()
    original=deepcopy(model)
    x=torch.randn(2,8,2,3);text=torch.randn(2,5,16);time=torch.tensor([200.,700.])
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]])
    expected=model(x,time,text,mask).sample.detach()
    spec=parent_spec(model,regions);restore_topology(model,spec)
    from core.models.moss_image.residual_unet import spatial_alignment
    assert spatial_alignment(model)==(1,1)
    if checkpoint:model.enable_gradient_checkpointing()
    torch.testing.assert_close(model(x,time,text,mask).sample,expected,atol=3e-6,rtol=3e-5)
    model.train();optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    model(x,time,text,mask).sample.square().mean().backward()
    io=model.parent_token_io
    assert io.features.fine_input.weight.grad is not None and torch.count_nonzero(io.features.fine_input.weight.grad)
    assert io.features.phase.grad is not None and torch.count_nonzero(io.features.phase.grad)
    optimizer.step();model.eval()
    together=model(x,time,text,mask).sample
    separate=torch.cat([model(x[i:i+1],time[i:i+1],text[i:i+1],mask[i:i+1]).sample for i in range(2)])
    torch.testing.assert_close(together,separate,atol=3e-6,rtol=3e-5)
    assert not torch.equal(together,expected)
    target=tmp_path/'parent.safetensors'
    metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model))
    save_file({key:value.detach().cpu().contiguous() for key,value in model.state_dict().items()},str(target),metadata=metadata)
    loaded=load_transformer(target,dtype=torch.float32,device=next(model.parameters()).device)
    for key,value in model.state_dict().items():assert torch.equal(value,loaded.state_dict()[key])
    torch.testing.assert_close(loaded.eval()(x,time,text,mask).sample,together,atol=1e-6,rtol=1e-6)
    from core.rewiring.parent_grid import _calls
    with pytest.raises(ValueError):model(x,time,text,mask[:,:1])
    assert not _calls.get()
    restore_topology(original,spec)
    original.parent_token_io.load_state_dict(model.parent_token_io.state_dict())
    restore_topology(original,None)
    assert not hasattr(original,'parent_token_io') and '_parent_grid_hooks' not in original.__dict__


@pytest.mark.parametrize('packed',[False,True])
def test_parent_full_shared_training_export_and_resume(tmp_path,packed):
    from moss_image_loader_test import saved_components
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.conversion import convert_shard
    from core.rewiring.inspect import inspect_model
    components=saved_components(tmp_path)
    config=dict(native_config(components['transformer']),num_layers=4)
    if packed:config.update(dim=256,num_heads=4,ffn_dim=256)
    model=MOSSImageTransformer(**config)
    source=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(model.state_dict(),str(source))
    (source.parent/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')))
    if packed:
        output=tmp_path/'converted.safetensors'
        convert_shard(source,output,config,expected_keys=model.state_dict(),provenance={'test':True})
        source.write_bytes(output.read_bytes())
    spec=parent_spec(model)
    options=dict(model_path=str(tmp_path/'base'),device='cpu',weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=17,dit_rewiring_mode='configure',dit_rewiring_spec=spec,full_finetune_dequantize_int8_base=packed))
    trainer=FullParameterTrainer(output_dir=str(tmp_path/'run'),**options)
    initial=trainer.transformer.parent_token_io.features.fine_input.weight.detach().clone()
    image=tmp_path/'target.png';Image.new('RGB',(32,32),(100,60,40)).save(image)
    dataset=SimpleNamespace(unique_id='moss-parent',dataset_root=tmp_path,
        items=[dict(image_path=str(image),caption='a cat',width=32,height=32)],reload_for_epoch=lambda **kwargs:None)
    values=dict(num_epochs=2,total_steps=1,batch_size=1,sample_every_n_steps=0,sample_prompts=[],save_every_n_steps=1,
        enable_bucketing=False,base_resolutions=[32],text_encoding_mode='swap_onthefly',latent_encoding_mode='swap_onthefly')
    trainer.train([dataset],**values)
    assert not torch.equal(initial.cpu(),trainer.transformer.parent_token_io.features.fine_input.weight.cpu())
    image=trainer._dispatch_sample(prompt='a cat',width=48,height=32,num_inference_steps=2,guidance_scale=1.,seed=17)
    assert image.size==(48,32)
    checkpoint=trainer.output_dir/'run_step_000001.safetensors'
    loaded=load_transformer(checkpoint,dtype=torch.float32)
    assert loaded._residual_unet_spec==spec
    info=inspect_model(checkpoint)
    assert info['parameter_counts']['added']>0 and info['topology']==spec
    resumed=FullParameterTrainer(output_dir=str(tmp_path/'run'),resume_from_checkpoint='latest',**options)
    for key,value in loaded.state_dict().items():assert torch.equal(value.cpu(),resumed.transformer.state_dict()[key].cpu())
    resumed.train([dataset],**dict(values,total_steps=2,resume_from_checkpoint='latest'))
    assert resumed._optimizer_update_step==2
    assert not packed or resumed.moss_full_dequantized_from_int8


def test_parent_mnt_pending_gradient_continuation(tmp_path,monkeypatch):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'full',2,4,8,2,parent=True)

def test_parent_io_layout_matches_native_moss_packer():
    from core.models.components.wiring import MOSS_IMAGE_LATENT_IO
    from core.models.components.vae_registry import _pack_2x2
    from core.models.components.parent_grid import phase_gain
    from core.rewiring.parent_grid import ParentTokenIO
    module=ParentTokenIO(torch.nn.Linear(8,2),torch.nn.Linear(2,8,bias=False),MOSS_IMAGE_LATENT_IO,ParentGrid(16,32))
    module.image_first=True
    with torch.no_grad():module.features.fine_input.weight.copy_(torch.eye(2))
    raw=torch.arange(48,dtype=torch.float32).reshape(1,2,4,6)
    packed=_pack_2x2(raw).flatten(2).transpose(1,2)
    local=module.local_features([packed],2,3,4,6,batch=1)
    phase=(torch.arange(4)[:,None]%2*2+torch.arange(6)[None,:]%2).flatten()
    expected=raw.permute(0,2,3,1).reshape(1,24,2)*phase_gain(phase,2)[None]
    torch.testing.assert_close(local,expected,atol=0,rtol=0)
    fine=raw.new_full((1,4,6,8),-100.)
    for y in range(4):
        for x in range(6):
            for channel in range(2):fine[0,y,x,channel*4+(y%2)*2+x%2]=raw[0,channel,y,x]
    actual=module.readout(fine.flatten(1,2),dict(shape=(2,3,4,6,1)))
    assert torch.equal(actual,packed)


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_parent_training_method_preflight(method):
    from core.models.moss_image.training_options import preflight_training
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4))
    with pytest.raises(ValueError):
        preflight_training(dict(dit_rewiring_mode='configure',dit_rewiring_spec=parent_spec(model),
            weight_dtype='fp32',lora_dtype='fp32',mixed_precision=False,controlnet_type='lllite'),method=method)

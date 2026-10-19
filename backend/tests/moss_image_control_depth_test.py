"""Independent dense-Control routing, stochastic residual and folded ownership oracles."""
from copy import deepcopy
from types import SimpleNamespace
import json
import pytest
import torch
from core.models.moss_image import training_depth as depth
from core.models.moss_image.control import MossImageControl
from core.models.moss_image.model import MOSSImageTransformer
from moss_image_native_test import CONFIG,inputs


def control(model):
    result=MossImageControl(model.config,rank=2,conditioning_channels=4,topology=getattr(model,'_residual_unet_spec',None))
    with torch.no_grad():
        for parameter in result.parameters():parameter.normal_(std=.09)
    return result


@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('drop',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_dense_spatial_control_before_sparse_dit_and_combined_residual(monkeypatch,checkpointing,drop,dtype):
    torch.manual_seed(31)
    model=MOSSImageTransformer(**CONFIG).to(dtype).train();actual_control=control(model)
    reference=deepcopy(model);expected_control=deepcopy(actual_control)
    model.gradient_checkpointing=checkpointing
    image,time,text=inputs(batch=2);image=image.to(dtype);text=text.to(dtype)
    pixels=torch.rand(2,3,32,48)
    kept=torch.tensor([0,2,5]);calls=[]
    config=dict(tread_enable=True,tread_drop_ratio=.5,tread_start_block=0,tread_end_block=1,
        block_skip_rate=.25,block_skip_protect_start=0,block_skip_protect_end=1)
    monkeypatch.setattr(depth,'select_kept_indices',lambda *a:kept)
    monkeypatch.setattr(depth,'compute_skip_mask',lambda *a,**k:([False,drop],[1]))
    features=expected_control.encode(pixels,batch=2,height=2,width=3)
    # Each sample runs its joint block separately, as in the production transformer.
    for index,layer in enumerate(reference.layers):
        original=layer.forward
        def oracle(value,rope,modulation,index=index,original=original,**kw):
            sample=len(calls)//2;calls.append(index)
            if index==1 and drop:return value
            conditioned=expected_control.apply_block(value,features[sample:sample+1],index,2,3,1.)
            if index==0:
                rows=torch.cat((kept,torch.arange(6,value.shape[1])))
                sparse=original(conditioned[:,rows],rope[:,rows],modulation,**kw)
                return conditioned.clone().index_copy(1,rows,sparse)
            return value+(original(conditioned,rope,modulation,**kw)-value)/.75
        layer.forward=oracle
    with depth.training_forward(SimpleNamespace(transformer=model,config=config)):
        actual=model(image,time,text,control=actual_control,control_images=pixels).sample
    expected=reference(image,time,text).sample
    tolerance=2e-2 if dtype==torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual,expected,atol=tolerance,rtol=tolerance)
    actual.float().square().mean().backward();expected.float().square().mean().backward()
    for left,right in ((model,reference),(actual_control,expected_control)):
        for (name,a),(_,b) in zip(left.named_parameters(),right.named_parameters()):
            assert (a.grad is None)==(b.grad is None),name
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=tolerance,rtol=tolerance)
    assert actual_control.encoder.layers[0].weight.grad.abs().sum()>0
    assert all(p.grad is None for p in actual_control.blocks[1].parameters())==drop
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('checkpointing',[False,True])
def test_folded_dense_values_middle_control_encoder_and_artifact_contract(tmp_path,checkpointing):
    from core.models.moss_image.control_depth import configure,metadata,validate_resume,KEY
    torch.manual_seed(43)
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).requires_grad_(False).train()
    model.gradient_checkpointing=checkpointing
    actual_control=control(model)
    config=dict(blockskip_enable=True,blockskip_front=1,blockskip_back=1)
    owner=SimpleNamespace(transformer=model,config=config,unet_lr=.001)
    configure(owner,actual_control)
    from core.training.adapters.moss_image_control_adapter import MossImageControlAdapter
    adapter=object.__new__(MossImageControlAdapter);adapter.trainer=owner;adapter.text_adapter=None
    owned={id(p) for group in adapter.setup_trainable_parameters(actual_control) for p in group['params']}
    assert owned=={id(p) for p in actual_control.parameters() if p.requires_grad}
    assert all(id(p) not in owned for index in (0,3) for p in actual_control.blocks[index].parameters())
    image,time,text=inputs();pixels=torch.rand(1,3,32,48)
    image.requires_grad_(True);text.requires_grad_(True)
    reference=deepcopy(model);expected_control=deepcopy(actual_control)
    expected_image=image.detach().clone().requires_grad_(True);expected_text=text.detach().clone().requires_grad_(True)
    features=expected_control.encode(pixels,batch=1,height=2,width=3)
    for index,layer in enumerate(reference.layers):
        original=layer.forward
        def oracle(value,rope,modulation,index=index,original=original,**kwargs):
            if index in (0,3):
                with torch.no_grad():teacher=original(expected_control.apply_block(value,features,index,2,3,1.),rope,modulation,**kwargs)
                return teacher+(value-value.detach())
            return original(expected_control.apply_block(value,features,index,2,3,1.),rope,modulation,**kwargs)
        layer.forward=oracle
    expected=reference(expected_image,time,expected_text).sample
    dense=model(image,time,text,control=actual_control,control_images=pixels).sample
    with depth.training_forward(owner):
        folded=model(image,time,text,control=actual_control,control_images=pixels).sample
    torch.testing.assert_close(folded,dense,atol=2e-6,rtol=2e-6)
    folded.square().mean().backward();expected.square().mean().backward()
    torch.testing.assert_close(image.grad,expected_image.grad,atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(text.grad,expected_text.grad,atol=2e-6,rtol=2e-6)
    for a,b in zip(actual_control.parameters(),expected_control.parameters()):
        assert (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=2e-6)
    assert image.grad.abs().sum()>0 and text.grad.abs().sum()>0
    assert actual_control.encoder.layers[0].weight.grad.abs().sum()>0
    for index,block in enumerate(actual_control.blocks):
        assert all(p.requires_grad==(index in (1,2)) for p in block.parameters())
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in block.parameters())==(index in (1,2))
    path=tmp_path/'control.safetensors';saved=metadata(owner)
    actual_control.save(path,extra_metadata=saved)
    restored=MossImageControl.load(path,model.config)
    for name,value in actual_control.state_dict().items():assert torch.equal(value,restored.state_dict()[name])
    validate_resume(owner,saved)
    with pytest.raises(ValueError,match='contract differs'):validate_resume(owner,{})
    changed=SimpleNamespace(transformer=model,config=dict(config,blockskip_front=0))
    with pytest.raises(ValueError,match='contract differs'):validate_resume(changed,saved)
    snapshot=deepcopy(actual_control.state_dict());owner.config=changed.config
    with pytest.raises(ValueError,match='contract differs'):adapter.load_checkpoint(actual_control,path)
    assert all(torch.equal(value,actual_control.state_dict()[key]) for key,value in snapshot.items())
    owner.config=config
    payload=json.loads(saved[KEY]);payload['routing']='sparse-control'
    with pytest.raises(ValueError,match='Invalid MOSS Control training depth'):
        MossImageControl.header_options({KEY:json.dumps(payload)},model.config)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',['tread','stochastic','folded'])
def test_public_control_depth_create_edit_yaml(tmp_path,monkeypatch,kind):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_partition_depth_test import options
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'controlnet',unet=True,extra_training_options=dict(options(kind),repa_enable=False))


@pytest.mark.parametrize('payload',['null','[]','{"depth":[]}','{"depth":null}','{"depth":{"block_skip_rate":true}}'])
def test_malformed_control_depth_metadata_is_rejected(payload):
    from core.models.moss_image.control_depth import read,KEY
    with pytest.raises(ValueError,match='Invalid MOSS Control training depth'):read({KEY:payload},4)


@pytest.mark.parametrize('unet',[False,True])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_all_control_blocks_dropped_has_backward_without_owner_updates(monkeypatch,unet,checkpointing):
    torch.manual_seed(61)
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).train()
    if unet:
        from moss_image_training_public_test import topology
        from core.models.moss_image.residual_unet import restore_topology
        restore_topology(model,topology(model))
    model.requires_grad_(False);model.gradient_checkpointing=checkpointing
    module=control(model);before=deepcopy(module.state_dict())
    optimizer=torch.optim.AdamW(module.parameters(),lr=.01,weight_decay=.1)
    monkeypatch.setattr(depth,'compute_skip_mask',lambda n,*a,**k:([True]*n,list(range(n))))
    config=dict(block_skip_rate=.25,block_skip_protect_start=0,block_skip_protect_end=0)
    image=torch.randn(1,8,4,4);text=torch.randn(1,5,16);time=torch.ones(1)*400;pixels=torch.rand(1,3,64,64)
    with depth.training_forward(SimpleNamespace(transformer=model,config=config)):
        prediction=model(image,time,text,control=module,control_images=pixels).sample
    prediction.square().mean().backward();optimizer.step()
    assert all(p.grad is None for p in module.parameters())
    assert all(torch.equal(value,module.state_dict()[key]) for key,value in before.items())
    assert not optimizer.state
    assert not torch.cuda.is_initialized()


def test_all_dropped_real_control_trainer_can_finish_batch(monkeypatch,tmp_path):
    from moss_image_control_training_test import owner,dataset,train
    from moss_image_loader_test import saved_components
    saved_components(tmp_path);data=dataset(tmp_path)
    monkeypatch.setattr(depth,'compute_skip_mask',lambda n,*a,**k:([True]*n,list(range(n))))
    trainer=owner(tmp_path,tmp_path/'run',train_config=dict(optimizer='adamw',block_skip_rate=.25,
        block_skip_protect_start=0,block_skip_protect_end=0))
    before=deepcopy(trainer.controlnet.state_dict())
    train(trainer,data,total_steps=2)
    assert trainer._optimizer_update_step==2
    assert all(torch.equal(value,trainer.controlnet.state_dict()[key]) for key,value in before.items())
    assert not trainer.optimizer.state

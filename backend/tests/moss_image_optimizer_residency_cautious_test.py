"""CPU numerical Cautious oracles and symbolic VE state residency."""
from copy import deepcopy
from types import SimpleNamespace,MethodType
import numpy as np
import pytest
import torch
from core.training.base_trainer import BaseTrainer


def floating_optimizer(monkeypatch,kind,parameters,**options):
    from core.training.optimizers import adamw8bit_ringbuffer as adam,lion8bit_ringbuffer as lion
    module=adam if kind=='adamw' else lion
    monkeypatch.setattr(module,'get_extension',lambda:SimpleNamespace())
    if kind=='lion':options.pop('eps',None)
    cls=module.AdamW8bit_RingBuffer if kind=='adamw' else module.Lion8bit_RingBuffer
    return cls(parameters,use_8bit=False,stochastic_rounding=False,**options)


@pytest.mark.parametrize('kind',['adamw','lion'])
@pytest.mark.parametrize('size',[1,255,256,257,513])
@pytest.mark.parametrize('cautious',[False,True])
def test_floating_updates_match_independent_numpy_momentum_oracle(monkeypatch,kind,size,cautious):
    parameter=torch.nn.Parameter(torch.linspace(-.7,.9,size))
    lr,wd,b1,b2,eps=.01,.1,.9,.99,1e-6
    optimizer=floating_optimizer(monkeypatch,kind,[parameter],lr=lr,betas=(b1,b2),eps=eps,weight_decay=wd,cautious=cautious)
    expected=parameter.detach().numpy().astype(np.float64).copy();moment=np.zeros(size);square=np.zeros(size)
    for step in range(1,5):
        gradient=np.resize(np.array([1.,-1.,0.,2.,-.5]),size) if step==1 else np.resize(np.array([-.01,.01,0.,-2.,.5]),size)
        if step==3:gradient=-gradient
        parameter.grad=torch.tensor(gradient,dtype=torch.float32)
        if kind=='adamw':
            moment=b1*moment+(1-b1)*gradient;square=b2*square+(1-b2)*gradient**2
            update=moment/(1-b1**step)/(np.sqrt(square/(1-b2**step))+eps)
            if cautious:
                for start in range(0,size,256):
                    stop=min(start+256,size);mask=(moment[start:stop]*gradient[start:stop]>0).astype(float)
                    update[start:stop]*=mask/max(float(mask.mean()),1e-3)
        else:
            direction=b1*moment+(1-b1)*gradient
            update=np.sign(direction)
            if cautious:update*=direction*gradient>0
            moment=b2*moment+(1-b2)*gradient
        expected=expected*(1-lr*wd)-lr*update
        optimizer.step()
        torch.testing.assert_close(parameter,torch.tensor(expected,dtype=torch.float32),atol=3e-7,rtol=2e-6)
        torch.testing.assert_close(optimizer.state[parameter]['exp_avg'],torch.tensor(moment,dtype=torch.float32),atol=2e-7,rtol=2e-6)
    assert not torch.cuda.is_initialized()


class DeviceState:
    def __init__(self,device,events,label,pinned=False):
        self.device=torch.device(device);self.events=events;self.label=label;self.pinned=pinned
    def to(self,device):
        self.events.append((self.label,str(device)))
        return DeviceState(device,self.events,self.label)


@pytest.mark.parametrize('fused',[False,True])
def test_ve_parking_preserves_host_buffers_scalar_state_and_other_components(monkeypatch,fused):
    import core.training.base_trainer as base
    import core.training.optimizer_residency as residency
    symbolic=SimpleNamespace(Tensor=(torch.Tensor,DeviceState),device=torch.device)
    monkeypatch.setattr(base,'torch',symbolic);monkeypatch.setattr(residency,'torch',symbolic)
    events=[];ve_parameter=torch.nn.Parameter(torch.ones(2));other=torch.nn.Parameter(torch.ones(2))
    bulk=DeviceState('cpu',events,'bulk',True);step=DeviceState('cpu',events,'step')
    scale=DeviceState('cuda:1',events,'absmax');unrelated=DeviceState('cuda:0',events,'other')
    state={'exp_avg':bulk,'step':step,'nested':[{'absmax':scale}]}
    optimizer=SimpleNamespace(state={ve_parameter:state,other:{'exp_avg':unrelated}})
    encoder=SimpleNamespace(parameters=lambda:[ve_parameter],to=lambda device:events.append(('ve',str(device))))
    owner=SimpleNamespace(vision_encoder=encoder,optimizer=None if fused else optimizer,
        fused_optimizer_groups=SimpleNamespace(optimizers=[optimizer]) if fused else None)
    owner._park_component_optimizer_state=MethodType(BaseTrainer._park_component_optimizer_state,owner)
    BaseTrainer._ve_set_device(owner,'cpu');BaseTrainer._ve_set_device(owner,'cpu')
    assert state['exp_avg'] is bulk and bulk.pinned and state['step'] is step
    assert state['nested'][0]['absmax'].device.type=='cpu'
    BaseTrainer._ve_set_device(owner,'cuda:1')
    assert state['exp_avg'] is bulk and state['step'] is step
    assert state['nested'][0]['absmax'].device==torch.device('cuda:1')
    assert optimizer.state[other]['exp_avg'] is unrelated
    assert [event for event in events if event[0]!='ve']==[('absmax','cpu'),('absmax','cuda:1')]
    assert not owner._component_optimizer_parking


@pytest.mark.parametrize('kind',['adamw','lion'])
@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_real_moss_cautious_pending_continuation(tmp_path,monkeypatch,kind,method):
    import shutil
    from core.training.optimizer_factory import OptimizerFactory
    from core.training.checkpoint_runtime import parameters
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import dataset,train
    source(tmp_path,'parent_hybrid')
    name=kind+'8bit_ringbuffer'
    original=OptimizerFactory.create_optimizer
    def factory(**kw):
        if kw['optimizer_type']!=name:return original(**kw)
        assert kw['cautious'] is True
        return floating_optimizer(monkeypatch,kind,kw['params'],lr=kw['learning_rate'],
            betas=kw.get('betas',kw.get('lion_betas',(.9,.99))),eps=kw.get('eps',1e-8),
            weight_decay=kw.get('weight_decay',.01),cautious=kw['cautious'])
    monkeypatch.setattr(OptimizerFactory,'create_optimizer',factory)
    config=dict(optimizer=name,use_ema=method!='relora',ema_decay=.8)
    def owner(folder,resume=None):
        return make_owner(tmp_path,folder,method,resume=resume,extra=config,
            constructor_options=dict(optimizer_cautious=True))
    data=dataset(tmp_path);baseline=owner(tmp_path/'baseline'/'run')
    options=dict(num_epochs=8,total_steps=6,save_every_n_steps=4,
        multi_noise_timesteps=2,gradient_accumulation_steps=3,optimizer_type=name)
    module=baseline.controlnet if method=='controlnet' else baseline.transformer
    before=deepcopy(module.state_dict())
    train(baseline,data,**options)
    after=parameters(baseline)
    assert any(not torch.equal(p,before[key]) for key,p in module.state_dict().items())
    recipe=baseline.arch.training_runtime_recipe(baseline)
    assert recipe['cautious_update']['format']=='moss-cautious-update-v2'
    legacy=deepcopy(recipe);legacy.pop('cautious_update')
    with pytest.raises(ValueError,match='runtime recipe'):
        baseline.arch.validate_training_runtime_recipe(baseline,legacy,recipe)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    saved=list(baseline.output_dir.glob('*step_000004*'));assert saved
    for item in saved:shutil.copy2(item,destination/item.name)
    resumed=owner(destination,'latest');train(resumed,data,'latest',**options)
    assert baseline._optimizer_update_step==resumed._optimizer_update_step==2
    actual=parameters(resumed);assert after.keys()==actual.keys()
    for key,p in after.items():torch.testing.assert_close(p,actual[key],atol=1e-6,rtol=1e-6)
    left=baseline.optimizer.state_dict()['state'];right=resumed.optimizer.state_dict()['state']
    assert left and left.keys()==right.keys()
    for index,state in left.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,right[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==right[index][key]
    if method!='relora':
        assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
        for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)
    image=resumed.generate_sample(prompt='a cat',width=32,height=32,num_inference_steps=2,guidance_scale=1,seed=17,
        **(dict(condition_image_path=data.items[0]['reference_images'][0]) if method=='controlnet' else {}))
    assert image.size==(32,32) and not torch.cuda.is_initialized()

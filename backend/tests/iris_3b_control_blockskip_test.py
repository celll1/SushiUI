"""Native Control folding versus independently hooked identity Jacobians."""
from copy import deepcopy
import pytest
import torch
import torch.nn.functional as F
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_blockskip_test import model4,recipe
from core.models.iris_3b.control_network import IrisLLLiteControl,target_projections
from core.models.iris_3b.standard_control import IrisStandardControl


class RandomLinear(torch.nn.Linear):
    def forward(self,x):return F.linear(F.dropout(x,.25,self.training),self.weight,self.bias)


def random_linear(layer):
    result=RandomLinear(layer.in_features,layer.out_features,bias=layer.bias is not None)
    result.weight=layer.weight;result.bias=layer.bias
    return result


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('front,back',[(1,1),(0,1),(1,0),(0,0),(2,1)])
@pytest.mark.parametrize('checkpoint',['none','full'])
@pytest.mark.parametrize('packed',[None,'int8_convrot'])
@pytest.mark.parametrize('dropout',[False,True])
def test_folded_control_output_rng_and_independent_gradients(kind,front,back,checkpoint,packed,dropout):
    model,_=model4(packed);model.requires_grad_(False).eval()
    network=(IrisStandardControl(model,input_channels=4,conditioning_channels=5,init_from_base=True)
        if kind=='standard' else IrisLLLiteControl(model,input_channels=4,conditioning_channels=5,rank=3))
    with torch.no_grad():
        for p in network.parameters():
            if p.requires_grad:p.add_(torch.randn_like(p)*.03)
    if dropout:
        if kind=='standard':
            for name,layer in list(network.outputs.items()):network.outputs[name]=random_linear(layer)
        else:
            for layer in network.residuals.values():layer.down=random_linear(layer.down)
    model.activation_checkpointing=checkpoint;model._iris_control_checkpoint_replay=checkpoint!='none'
    if kind=='standard' and checkpoint!='none':network.enable_gradient_checkpointing()
    dense=deepcopy(model);dense.activation_checkpointing='none';dense_control=deepcopy(network)
    if kind=='standard':dense_control.disable_gradient_checkpointing()
    reference=deepcopy(dense);other=deepcopy(dense_control)
    x=torch.randn(2,3,8,12,requires_grad=True);condition=torch.rand(2,4,8,12,requires_grad=True)
    text=torch.randn(2,8,2,32,requires_grad=True);time=torch.tensor([200.,700.]);mask=torch.ones(2,8,dtype=torch.long)
    initial=torch.random.get_rng_state()
    with torch.no_grad():expected=dense(x,time,text,y_mask=mask,control_context=dense_control.context(condition,strength=.7)).x
    expected_rng=torch.random.get_rng_state();torch.random.set_rng_state(initial)
    actual=model(x,time,text,y_mask=mask,control_context=network.context(condition,strength=.7),blockskip_config=recipe(front,back)).x
    torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
    assert torch.equal(torch.random.get_rng_state(),expected_rng)
    actual.square().mean().backward()
    assert torch.equal(torch.random.get_rng_state(),expected_rng)
    rx=x.detach().clone().requires_grad_();rc=condition.detach().clone().requires_grad_();rt=text.detach().clone().requires_grad_()
    handles=[];end=4-back
    def identity(m,a,o):return tuple(source+(target-source).detach() for source,target in zip(a[:2],o))
    field=other.encoder(rc);tokens=F.avg_pool2d(field.values,4).flatten(2).transpose(1,2);residuals={}
    if kind=='standard':
        branch=other.branch
        handles.append(branch.s_embedder.register_forward_hook(lambda m,a,o:o+other.main_input(tokens)))
        handles.append(branch.pixel_embedder.register_forward_hook(lambda m,a,o:o+other.pixel_input(field.pixel_tokens())))
        for i,block in enumerate(branch.blocks):
            if i<front or i>=end:handles.append(block.register_forward_hook(identity))
        for stream in ['blocks','pixel_blocks']:
            for i,block in enumerate(getattr(branch,stream)):
                key=f'{stream}.{i}';detached=stream=='blocks' and (i<front or i>=end)
                def capture(m,a,o,key=key,detached=detached):
                    value=other.outputs[key.replace('.','__')](o[0] if isinstance(o,tuple) else o)
                    residuals[key]=value.detach() if detached else value
                handles.append(block.register_forward_hook(capture))
        torch.random.set_rng_state(initial);branch(rx,time,rt,y_mask=mask)
        for stream in ['blocks','pixel_blocks']:
            for i,block in enumerate(getattr(reference,stream)):
                key=f'{stream}.{i}'
                def add(m,a,o,key=key):
                    if isinstance(o,tuple):return (o[0]+.7*residuals[key],o[1])
                    return o+.7*residuals[key]
                handles.append(block.register_forward_hook(add))
    else:
        for name,projection in target_projections(reference).items():
            prefix=8 if name.startswith('blocks.') and len(name.split('.'))==3 else 0
            layer=other.residuals[name.replace('.','__')]
            def inject(m,a,layer=layer,prefix=prefix):
                hidden=a[0];rows=hidden[:,prefix:]
                if dropout:rows=F.dropout(rows,.25,True)
                down=F.linear(rows,layer.down.weight,layer.down.bias)
                delta=F.linear(F.linear(torch.cat((tokens,down),-1),layer.mid.weight,layer.mid.bias),layer.up.weight,layer.up.bias)
                return (hidden+.7*torch.cat((torch.zeros_like(hidden[:,:prefix]),delta),1),)
            handles.append(projection.register_forward_pre_hook(inject))
        torch.random.set_rng_state(initial)
    for i,block in enumerate(reference.blocks):
        if i<front or i>=end:handles.append(block.register_forward_hook(identity))
    try:
        wanted=reference(rx,time,rt,y_mask=mask).x
        torch.testing.assert_close(actual,wanted,rtol=2e-5,atol=2e-6)
        assert torch.equal(torch.random.get_rng_state(),expected_rng)
        wanted.square().mean().backward()
        for name,p in network.named_parameters():
            q=dict(other.named_parameters())[name]
            assert (p.grad is None)==(q.grad is None),name
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=3e-4,atol=3e-7,msg=name)
        for a,b in [(x.grad,rx.grad),(condition.grad,rc.grad),(text.grad,rt.grad)]:
            torch.testing.assert_close(a,b,rtol=3e-4,atol=3e-7)
        assert all(p.grad is None for p in model.parameters())
        assert not torch.cuda.is_initialized()
    finally:
        for h in handles:h.remove()
from iris_3b_full_trainer_test import setup
from iris_3b_control_trainer_test import make
from core.models.iris_3b.loader import save_model


def actual_folded_lifecycle(tmp_path,monkeypatch,kind,mode,front,back,*,accumulated=False,packed=None):
    import shutil,json
    donor,data,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    model,cfg=model4(packed);save_model(model,cfg,root)
    data.items[0]['reference_images']=[data.items[0]['image_path']]
    config=dict(seed=19,gradient_checkpointing=True,**recipe(front,back))
    def trainer(folder,resume=None):return make(root,folder,mode,resume,controlnet_type=kind,train_config=config)
    options=dict(num_epochs=12,total_steps=4,batch_size=1,multi_noise_timesteps=2 if accumulated else 1,
        gradient_accumulation_steps=2 if accumulated else 1,save_every_n_steps=1,sample_every_n_steps=1,
        sample_prompts=[{'positive':'fox'}],sample_width=32,sample_height=32,sample_steps=2,sample_sampler='euler',
        max_step_saves_to_keep=5,max_optimizer_saves_to_keep=5,enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode='onthefly_gpu',text_encoding_mode='cpu_prefetch')
    owner=trainer(tmp_path/'baseline/run');base=deepcopy(owner.transformer.state_dict());initial=deepcopy(owner.controlnet.state_dict())
    seen=[];inputs=[];handles=[]
    for i,block in enumerate(owner.transformer.blocks):
        handles.append(block.register_forward_pre_hook(lambda m,a,i=i:seen.append((i,torch.is_grad_enabled()))))
    handles.append(owner.transformer.register_forward_pre_hook(
        lambda m,a,k:inputs.append(tuple(t.detach().clone() for t in a[:3])) if k.get('blockskip_config') is not None else None,with_kwargs=True))
    try:
        owner.train([data],**options);wanted_inputs=inputs.copy()
        # Scheduled sampling is labelled by the first target step in each MNT window.
        sample_step=3 if accumulated else 4
        assert (owner.output_dir/f'samples/step_{sample_step:06d}_sample_0.png').is_file()
        for i in range(4):
            assert any(index==i for index,_ in seen)
            if i<front or i>=4-back:assert not any(index==i and grad for index,grad in seen)
            else:assert any(index==i and grad for index,grad in seen)
        for k,v in base.items():assert torch.equal(v,owner.transformer.state_dict()[k]),k
        for key,value in initial.items():
            parts=key.split('.')
            if kind=='standard' and len(parts)>2 and parts[:2]==['branch','blocks']:
                i=int(parts[2]);skipped=i<front or i>=4-back
            elif kind=='standard' and key.startswith('outputs.blocks__'):
                i=int(parts[1].split('__')[1]);skipped=i<front or i>=4-back
            elif kind=='lllite' and key.startswith('residuals.blocks__'):
                i=int(parts[1].split('__')[1]);skipped=i<front or i>=4-back
            else:skipped=False
            if skipped:assert torch.equal(value,owner.controlnet.state_dict()[key]),key
        assert any(not torch.equal(v,owner.controlnet.state_dict()[k]) for k,v in initial.items()
            if 'blocks' in k and 'pixel_blocks' not in k)
        state=json.loads((owner.output_dir/'run_step_000002_state.json').read_text(encoding='utf-8'))
        assert state['multi_noise_timesteps']==(2 if accumulated else 1)
        assert state['gradient_accumulation_steps']==(2 if accumulated else 1)
        destination=tmp_path/'resumed/run';destination.mkdir(parents=True)
        for path in owner.output_dir.glob('run_step_000002*'):shutil.copy2(path,destination/path.name)
        rng=torch.random.get_rng_state();resumed=trainer(destination,'latest');inputs.clear()
        hook=resumed.transformer.register_forward_pre_hook(
            lambda m,a,k:inputs.append(tuple(t.detach().clone() for t in a[:3])) if k.get('blockskip_config') is not None else None,with_kwargs=True)
        try:
            resumed.train([data],**(options|dict(resume_from_checkpoint='latest')))
            assert torch.equal(torch.random.get_rng_state(),rng)
            assert len(wanted_inputs)==4 and len(inputs)==2
            for wanted,current in zip(wanted_inputs[2:],inputs):
                for a,b in zip(wanted,current):assert torch.equal(a,b)
            for k,v in owner.controlnet.state_dict().items():
                torch.testing.assert_close(v,resumed.controlnet.state_dict()[k],rtol=1e-6,atol=3e-7,msg=k)
            def counters(t):return {name:float(t.optimizer.state[p]['step']) for name,p in t.controlnet.named_parameters() if p in t.optimizer.state}
            assert counters(owner)==counters(resumed)
            assert set(counters(owner).values())==({2.} if accumulated else {4.})
        finally:hook.remove();resumed.cleanup()
    finally:
        for h in handles:h.remove()
        owner.cleanup()


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('mode',['preprocessor','outpaint'])
@pytest.mark.parametrize('front,back',[(1,1),(0,0)])
def test_actual_folded_control_updates_samples_and_resume(tmp_path,monkeypatch,kind,mode,front,back):
    actual_folded_lifecycle(tmp_path,monkeypatch,kind,mode,front,back)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('profile',['mnt2_gas2','convrot'])
def test_folded_control_accumulation_and_packed_base(tmp_path,monkeypatch,kind,profile):
    actual_folded_lifecycle(tmp_path,monkeypatch,kind,'outpaint',1,1,
        accumulated=profile=='mnt2_gas2',packed='int8_convrot' if profile=='convrot' else None)

@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('mode',['preprocessor','outpaint'])
@pytest.mark.parametrize('front,back',[(1,1),(0,0)])
def test_public_folded_control_request_yaml_runner(tmp_path,monkeypatch,kind,mode,front,back):
    from iris_3b_control_runner_test import prepare,runner_constructor
    donor,_,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    model,cfg=model4();save_model(model,cfg,root)
    process,train,network=prepare(root,tmp_path/'public',mode,'cpu_prefetch',control_type=kind,**recipe(front,back))
    assert train['blockskip_enable'] and train['blockskip_front']==front and train['blockskip_back']==back
    owner,_=runner_constructor(process,train,network,root,tmp_path/'public')
    try:assert owner.blockskip_config==dict(front=front,back=back)
    finally:owner.cleanup()


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_eval_no_grad_and_zero_span_keep_exact_output_without_folded_replay(monkeypatch,kind):
    from core.models.iris_3b import blockskip
    model,_=model4();model.requires_grad_(False).eval()
    network=(IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
        if kind=='standard' else IrisLLLiteControl(model,input_channels=3,conditioning_channels=5,rank=3))
    x=torch.rand(2,3,8,12);time=torch.tensor([200.,700.]);text=torch.randn(2,8,2,32);mask=torch.ones(2,8,dtype=torch.long)
    original=blockskip.folded_trunk;calls=[]
    def fold(*a,**k):calls.append(True);return original(*a,**k)
    monkeypatch.setattr(blockskip,'folded_trunk',fold)
    for grad,training,front,back in [(True,False,1,1),(False,True,1,1),(True,True,0,0)]:
        network.train(training);calls.clear()
        with torch.enable_grad() if grad else torch.no_grad():
            expected=model(x,time,text,y_mask=mask,control_context=network.context(x,strength=.7)).x
            state=torch.random.get_rng_state()
            actual=model(x,time,text,y_mask=mask,control_context=network.context(x,strength=.7),blockskip_config=recipe(front,back)).x
            assert torch.equal(expected,actual) and torch.equal(state,torch.random.get_rng_state())
            assert bool(calls)==(grad and training)


@pytest.mark.parametrize('bad',['span','integer','tread','stochastic','swap','region','configured','inherited'])
def test_folded_control_preload_gates(tmp_path,monkeypatch,bad):
    from core.models.iris_3b import loader
    donor,_,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    model,cfg=model4();save_model(model,cfg,root);config=recipe(1,1)
    if bad=='span':config['blockskip_front']=3
    if bad=='integer':config['blockskip_front']=True
    if bad=='tread':config['tread_enable']=True
    if bad=='stochastic':config['block_skip_rate']=.2
    if bad=='swap':config['blocks_to_swap']=1
    if bad=='region':config['dit_partition_training_enabled']=True
    if bad=='configured':config['dit_rewiring_mode']='configure'
    if bad=='inherited':
        from iris_3b_rewiring_test import fixture
        from core.models.iris_3b.residual_unet import restore_topology
        model,cfg,spec=fixture();restore_topology(model,spec)
        root=save_model(model,cfg,tmp_path/'residual.safetensors')
    calls=[];monkeypatch.setattr(loader,'load_components',lambda *a,**k:calls.append(True))
    with pytest.raises(ValueError):make(root,tmp_path/'fail',train_config=config)
    assert not calls

def test_generic_control_trainer_keeps_unsupported_folded_gate(tmp_path,monkeypatch):
    from core.training.base_trainer import BaseTrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    donor,_,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup();calls=[]
    monkeypatch.setattr(BaseTrainer,'_load_model_components',lambda *a,**k:calls.append(True))
    with pytest.raises(ValueError,match='supported only'):
        ControlNetTrainer(model_path=str(root),output_dir=str(tmp_path/'generic'),device='cpu',train_config=recipe(1,1))
    assert not calls

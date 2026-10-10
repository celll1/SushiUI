"""Frozen-base Control routing against independent projection/branch hooks."""
from copy import deepcopy
import pytest
import torch
import torch.nn.functional as F
from iris_3b_native_test import fixture_model
from iris_3b_full_trainer_test import cpu_threads,setup
from iris_3b_control_trainer_test import make
from core.models.iris_3b.control_network import IrisLLLiteControl,target_projections
from core.models.iris_3b.standard_control import IrisStandardControl


def hook_route(model,kept,start,end,handles):
    old={}
    def before(module,args):
        s,y,cond,ri,rt=args
        old['full']=s
        return s[:,kept],y,cond,ri[kept],rt
    handles.append(model.blocks[start].register_forward_pre_hook(before))
    for block in model.blocks[start+1:end]:
        handles.append(block.register_forward_pre_hook(lambda m,a:(a[0],a[1],a[2],a[3][kept],a[4])))
    def restore(module,args,out):
        s,y=out;lookup={int(k):i for i,k in enumerate(kept)}
        return torch.stack([s[:,lookup[i]] if i in lookup else old['full'][:,i]
                            for i in range(old['full'].shape[1])],1),y
    handles.append(model.blocks[end-1].register_forward_hook(restore))


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('span',[(0,1),(1,2),(0,2)])
@pytest.mark.parametrize('checkpoint',['none','full'])
@pytest.mark.parametrize('packed',[False,True])
def test_shared_control_route_output_gradients_and_replay(monkeypatch,kind,span,checkpoint,packed,dropout_mask=None,protected=(0,0)):
    from core.training import token_routing
    model,_,positive,_=fixture_model()
    if packed:
        from core.models.iris_3b.quantization import convert_model
        assert convert_model(model,'int8_convrot')['converted']>0
    model.requires_grad_(False).eval()
    cls=IrisStandardControl if kind=='standard' else IrisLLLiteControl
    args={'init_from_base':True} if kind=='standard' else {'rank':3}
    network=cls(model,input_channels=4,conditioning_channels=5,**args)
    with torch.no_grad():
        for parameter in network.parameters():
            if parameter.requires_grad:parameter.add_(torch.randn_like(parameter)*.03)
    reference=deepcopy(model);other=deepcopy(network)
    model.activation_checkpointing=checkpoint;model._iris_control_checkpoint_replay=checkpoint!='none'
    if kind=='standard' and checkpoint!='none':network.enable_gradient_checkpointing()
    kept=torch.tensor([0,2,5]);calls=[];rows=[];handles=[];start,end=span if span is not None else (0,0)
    monkeypatch.setattr(token_routing,'select_kept_indices',lambda n,r,d:(calls.append((n,r)) or kept))
    image=torch.randn(2,3,8,12);condition=torch.rand(2,4,8,12,requires_grad=True)
    text=positive.embeddings.clone().requires_grad_();time=torch.tensor([200.,700.])
    rc=condition.detach().clone().requires_grad_();rt=text.detach().clone().requires_grad_()
    # The oracle injects features at the original projections and restores by explicit rows.
    field=other.encoder(rc)
    coarse=F.avg_pool2d(field.values,4).flatten(2).transpose(1,2)
    reference_parameters=dict(other.named_parameters())
    skip_calls=[];skip_config=None;eligible=[]
    if dropout_mask is not None:
        from core.training import block_dropout
        from iris_3b_stochastic_depth_test import IdentityBlock,ScaledBlock
        eligible=[i for i in range(2) if (i<protected[0] or i>=protected[1]) and not start<=i<end]
        skip_config=dict(skip_rate=.2,protect_start=protected[0],protect_end=protected[1])
        def draw(*a,**k):
            skip_calls.append((a[:4],k.get('exclude')))
            return list(dropout_mask),eligible.copy()
        monkeypatch.setattr(block_dropout,'compute_skip_mask',draw)
        def dropped(blocks):
            for i,block in enumerate(list(blocks)):
                blocks[i]=IdentityBlock() if dropout_mask[i] else ScaledBlock(block,1/.8) if i in eligible else block
    residuals={}
    if kind=='standard':
        branch=other.branch
        if dropout_mask is not None:dropped(branch.blocks)
        handles.append(branch.s_embedder.register_forward_hook(lambda m,a,o:o+other.main_input(coarse)))
        handles.append(branch.pixel_embedder.register_forward_hook(lambda m,a,o:o+other.pixel_input(field.pixel_tokens())))
        for stream in ['blocks','pixel_blocks']:
            for i,block in enumerate(getattr(branch,stream)):
                key=f'{stream}.{i}'
                def capture(m,a,o,key=key):
                    residuals[key]=other.outputs[key.replace('.','__')](o[0] if isinstance(o,tuple) else o)
                handles.append(block.register_forward_hook(capture))
        if span is not None:hook_route(branch,kept,start,end,handles)
        branch(image,time,rt,y_mask=positive.mask)
        for stream in ['blocks','pixel_blocks']:
            for i,block in enumerate(getattr(reference,stream)):
                key=f'{stream}.{i}'
                def inject(m,a,o,key=key):
                    if isinstance(o,tuple):return (o[0]+.7*residuals[key],o[1])
                    return o+.7*residuals[key]
                handles.append(block.register_forward_hook(inject))
    else:
        for name,projection in target_projections(reference).items():
            parts=name.split('.');i=int(parts[1]);single=parts[0]=='blocks' and len(parts)==3
            tokens=coarse[:,kept] if parts[0]=='blocks' and start<=i<end else coarse
            layer=other.residuals[name.replace('.','__')];prefix=8 if single else 0
            def inject(m,a,layer=layer,tokens=tokens,prefix=prefix):
                x=a[0];down=F.linear(x[:,prefix:],layer.down.weight,layer.down.bias)
                delta=F.linear(F.linear(torch.cat((tokens,down),-1),layer.mid.weight,layer.mid.bias),layer.up.weight,layer.up.bias)
                return (x+.7*torch.cat((torch.zeros_like(x[:,:prefix]),delta),1),)
            handles.append(projection.register_forward_pre_hook(inject))
    if dropout_mask is not None:dropped(reference.blocks)
    if span is not None:hook_route(reference,kept,start,end,handles)
    for owner,label in [(model,'base')]+([(network.branch,'branch')] if kind=='standard' else []):
        for i,block in enumerate(owner.blocks):
            def trace(m,a,i=i,label=label):rows.append((label,i,a[0].shape[1],a[1].shape[1],a[3].detach().clone()))
            handles.append(block.register_forward_pre_hook(trace))
    try:
        expected=reference(image,time,rt,y_mask=positive.mask).x
        actual=model(image,time,text,y_mask=positive.mask,control_context=network.context(condition,strength=.7),
            tread_config=dict(drop_ratio=.5,start_block=start,end_block=end) if span is not None else None,
            block_skip_config=skip_config).x
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-7)
        actual.square().mean().backward();expected.square().mean().backward()
        assert calls==([(6,.5)] if span is not None else [])
        if dropout_mask is not None:
            assert skip_calls==[((2,.2,*protected),set(range(start,end)))]
            executed=[i for label,i,*_ in rows if label=='base']
            assert set(executed)=={i for i in range(2) if not dropout_mask[i]}
        full_rope=model._fetch_rope_img((2,3),image.device)
        for label,i,n,nt,rope in rows:
            assert n==(3 if start<=i<end else 6) and nt==8,(label,i,n,nt)
            assert torch.equal(rope,full_rope[kept] if start<=i<end else full_rope)
        for name,p in network.named_parameters():
            q=reference_parameters[name]
            assert (p.grad is None)==(q.grad is None),name
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=2e-4,atol=3e-7,msg=name)
        torch.testing.assert_close(condition.grad,rc.grad,rtol=2e-4,atol=3e-7)
        torch.testing.assert_close(text.grad,rt.grad,rtol=2e-4,atol=3e-7)
        assert all(p.grad is None for p in model.parameters())
        assert not torch.cuda.is_initialized()
    finally:
        for handle in handles:handle.remove()


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_control_eval_and_no_grad_do_not_route_or_draw(monkeypatch,kind):
    from core.training import token_routing
    model,_,text,_=fixture_model();model.requires_grad_(False).eval()
    network=(IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
        if kind=='standard' else IrisLLLiteControl(model,input_channels=3,conditioning_channels=5,rank=3))
    x=torch.randn(2,3,8,12);t=torch.tensor([200.,700.]);condition=torch.rand_like(x)
    def fail(*a,**k):raise AssertionError('unexpected routing draw')
    monkeypatch.setattr(token_routing,'select_kept_indices',fail)
    config=dict(drop_ratio=.5,start_block=0,end_block=2)
    for no_grad in [False,True]:
        network.train(no_grad)
        with torch.no_grad() if no_grad else torch.enable_grad():
            expected=model(x,t,text.embeddings,y_mask=text.mask,control_context=network.context(condition,strength=.7)).x
            state=torch.random.get_rng_state()
            actual=model(x,t,text.embeddings,y_mask=text.mask,control_context=network.context(condition,strength=.7),tread_config=config).x
            assert torch.equal(expected,actual) and torch.equal(state,torch.random.get_rng_state())
    network.train()
    expected=model(x,t,text.embeddings,y_mask=text.mask,control_context=network.context(condition,strength=.7)).x
    state=torch.random.get_rng_state()
    for ratio in [0.,.01]:
        actual=model(x,t,text.embeddings,y_mask=text.mask,control_context=network.context(condition,strength=.7),
            tread_config=config|dict(drop_ratio=ratio)).x
        assert torch.equal(expected,actual) and torch.equal(state,torch.random.get_rng_state())


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('mode',['preprocessor','outpaint'])
def test_real_control_tread_update_sample_and_rng_resume(tmp_path,monkeypatch,kind,mode):
    import shutil
    from core.training import token_routing
    donor,data,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    data.items[0]['reference_images']=[data.items[0]['image_path']]
    config=dict(tread_enable=True,tread_drop_ratio=.5,tread_start_block=0,tread_end_block=2,gradient_checkpointing=True)
    def trainer(folder,resume=None):return make(root,folder,mode,resume,controlnet_type=kind,train_config=config)
    masks=[];lengths=[];original=token_routing.select_kept_indices
    def select(*a,**k):
        result=original(*a,**k);masks.append(result.clone());return result
    monkeypatch.setattr(token_routing,'select_kept_indices',select)
    options=dict(num_epochs=4,total_steps=3,batch_size=1,save_every_n_steps=1,sample_every_n_steps=1,
        sample_prompts=[{'positive':'fox'}],sample_width=32,sample_height=32,sample_steps=2,sample_sampler='euler',
        max_step_saves_to_keep=5,max_optimizer_saves_to_keep=5,enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode='onthefly_gpu',text_encoding_mode='cpu_prefetch')
    owner=trainer(tmp_path/'baseline/run');frozen=deepcopy(owner.transformer.state_dict())
    handle=owner.transformer.blocks[0].register_forward_pre_hook(lambda m,a:lengths.append(a[0].shape[1]))
    try:
        owner.train([data],**options);expected=masks.copy()
        assert len(expected)==3 and all(m.numel()==32 for m in expected)
        assert 32 in lengths and 64 in lengths
        assert (owner.output_dir/'samples/step_000003_sample_0.png').is_file()
        for k,v in frozen.items():assert torch.equal(v,owner.transformer.state_dict()[k]),k
        dest=tmp_path/'resumed/run';dest.mkdir(parents=True)
        for path in owner.output_dir.glob('run_step_000002*'):shutil.copy2(path,dest/path.name)
        masks.clear();resumed=trainer(dest,'latest')
        try:
            resumed.train([data],**(options|dict(resume_from_checkpoint='latest')))
            assert len(masks)==1 and torch.equal(masks[0],expected[2])
            for k,v in owner.controlnet.state_dict().items():
                torch.testing.assert_close(v,resumed.controlnet.state_dict()[k],rtol=1e-6,atol=1e-7,msg=k)
        finally:resumed.cleanup()
    finally:handle.remove();owner.cleanup()

@pytest.mark.parametrize('bad',[[0,2], [0,2,6], [0,2,2], [2,0,5], [0.,2.,5.]])
def test_shared_index_contract_refuses_before_control_branch(monkeypatch,bad):
    model,_,text,_=fixture_model();model.eval()
    network=IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
    calls=[];handle=network.branch.register_forward_pre_hook(lambda *a:calls.append(True))
    try:
        with pytest.raises(ValueError,match='shared TREAD indices'):
            x=torch.rand(2,3,8,12)
            model(x,torch.tensor([200.,700.]),text.embeddings,y_mask=text.mask,control_context=network.context(x,strength=1.),
                tread_config=dict(drop_ratio=.5,start_block=0,end_block=2),tread_indices=torch.tensor(bad))
        assert not calls
    finally:handle.remove()


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('mode',['preprocessor','outpaint'])
def test_public_request_yaml_runner_preserves_control_tread(tmp_path,monkeypatch,kind,mode):
    from iris_3b_control_runner_test import prepare,runner_constructor
    donor,_,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    process,train,network=prepare(root,tmp_path/'public',mode,'cpu_prefetch',control_type=kind,
        tread_enable=True,tread_drop_ratio=.5,tread_start_block=0,tread_end_block=2)
    assert train['tread_enable'] and train['tread_drop_ratio']==.5
    owner,_=runner_constructor(process,train,network,root,tmp_path/'public')
    try:assert owner.tread_config==dict(drop_ratio=.5,start_block=0,end_block=2)
    finally:owner.cleanup()


@pytest.mark.parametrize('bad',['ratio','span','depth','swap','region','configured','inherited'])
def test_control_tread_preload_boundaries(tmp_path,monkeypatch,bad):
    from core.models.iris_3b import loader
    from core.models.iris_3b.residual_unet import restore_topology
    from core.models.iris_3b.loader import save_model
    donor,_,root=setup(tmp_path,monkeypatch,'cpu_prefetch')
    config=dict(tread_enable=True,tread_drop_ratio=.5,tread_start_block=0,tread_end_block=2)
    if bad=='ratio':config['tread_drop_ratio']=1.
    if bad=='span':config['tread_end_block']=0
    if bad=='depth':config.update(tread_start_block=2,tread_end_block=3)
    if bad=='swap':config['blocks_to_swap']=1
    if bad=='region':config['dit_partition_training_enabled']=True
    if bad in ('configured','inherited'):
        from iris_3b_rewiring_test import fixture
        model,cfg,spec=fixture()
        if bad=='configured':config['dit_rewiring_mode']='configure'
        else:
            restore_topology(model,spec)
            root=save_model(model,cfg,tmp_path/'residual.safetensors')
    donor.cleanup();calls=[]
    monkeypatch.setattr(loader,'load_components',lambda *a,**k:calls.append(True))
    with pytest.raises(ValueError):make(root,tmp_path/'fail',train_config=config)
    assert not calls

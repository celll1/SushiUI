"""Control stochastic depth: independent block identities/scales and real lifecycle."""
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_control_token_routing_test import test_shared_control_route_output_gradients_and_replay as oracle


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('mask,protected,span',[
    ([True,False],(0,0),None),([False,True],(0,0),None),
    ([True,True],(0,0),None),([False,False],(0,0),None),
    ([True,False],(1,2),None),([False,True],(0,0),(0,1)),
    ([False,False],(0,0),(0,1))])
@pytest.mark.parametrize('checkpoint',['none','full'])
@pytest.mark.parametrize('packed',[False,True])
def test_control_dropout_independent_output_and_gradient_oracle(monkeypatch,kind,mask,protected,span,checkpoint,packed):
    oracle(monkeypatch,kind,span,checkpoint,packed,dropout_mask=mask,protected=protected)
from copy import deepcopy
from iris_3b_full_trainer_test import setup
from iris_3b_control_trainer_test import make


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('mode',['preprocessor','outpaint'])
@pytest.mark.parametrize('routing',[False,True])
def test_control_stochastic_updates_samples_and_exact_rng_resume(tmp_path,monkeypatch,kind,mode,routing,accumulated=False):
    import shutil
    from core.training import block_dropout,token_routing
    donor,data,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    data.items[0]['reference_images']=[data.items[0]['image_path']]
    config=dict(seed=19,block_skip_rate=.35,block_skip_protect_start=0,block_skip_protect_end=0,
        gradient_checkpointing=True,tread_enable=routing,tread_drop_ratio=.5,tread_start_block=0,tread_end_block=1)
    def trainer(folder,resume=None):return make(root,folder,mode,resume,controlnet_type=kind,train_config=config)
    draws=[];routes=[];executed=[];native_draw=block_dropout.compute_skip_mask;native_route=token_routing.select_kept_indices
    def draw(*a,**k):
        mask,eligible=native_draw(*a,**k);draws.append((tuple(mask),tuple(eligible)));return mask,eligible
    def route(*a,**k):
        kept=native_route(*a,**k);routes.append(kept.clone());return kept
    monkeypatch.setattr(block_dropout,'compute_skip_mask',draw);monkeypatch.setattr(token_routing,'select_kept_indices',route)
    options=dict(num_epochs=12,total_steps=4,batch_size=1,multi_noise_timesteps=2 if accumulated else 1,
        gradient_accumulation_steps=2 if accumulated else 1,save_every_n_steps=1,sample_every_n_steps=1,
        sample_prompts=[{'positive':'fox'}],sample_width=32,sample_height=32,sample_steps=2,sample_sampler='euler',
        max_step_saves_to_keep=5,max_optimizer_saves_to_keep=5,enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode='onthefly_gpu',text_encoding_mode='cpu_prefetch')
    owner=trainer(tmp_path/'baseline/run');frozen=deepcopy(owner.transformer.state_dict());initial=deepcopy(owner.controlnet.state_dict())
    handles=[]
    for i,block in enumerate(owner.transformer.blocks):
        handles.append(block.register_forward_pre_hook(lambda m,a,i=i:executed.append((len(draws),i,a[0].shape[1]))))
    try:
        owner.train([data],**options);expected=draws.copy();expected_routes=routes.copy()
        forwards=4;cut=2
        assert len(expected)==forwards
        import json
        state=json.loads((owner.output_dir/'run_step_000002_state.json').read_text(encoding='utf-8'))
        assert state['multi_noise_timesteps']==(2 if accumulated else 1)
        assert state['gradient_accumulation_steps']==(2 if accumulated else 1)
        assert any(any(mask) for mask,_ in expected) and any(not all(mask) for mask,_ in expected),expected
        if routing:
            assert all(not mask[0] and eligible==(1,) for mask,eligible in expected)
            assert len(routes)==forwards and any(n==32 for _,i,n in executed if i==0)
        else:assert not routes and all(eligible==(0,1) for _,eligible in expected)
        assert any(n==64 for _,_,n in executed)
        sample_step=3 if accumulated else 4
        assert (owner.output_dir/f'samples/step_{sample_step:06d}_sample_0.png').is_file()
        assert any(not torch.equal(v,owner.controlnet.state_dict()[k]) for k,v in initial.items())
        for k,v in frozen.items():assert torch.equal(v,owner.transformer.state_dict()[k]),k
        dest=tmp_path/'resumed/run';dest.mkdir(parents=True)
        for path in owner.output_dir.glob('run_step_000002*'):shutil.copy2(path,dest/path.name)
        draws.clear();routes.clear();resumed=trainer(dest,'latest')
        try:
            resumed.train([data],**(options|dict(resume_from_checkpoint='latest')))
            assert draws==expected[cut:]
            assert len(routes)==(cut if routing else 0)
            for a,b in zip(routes,expected_routes[cut:]):assert torch.equal(a,b)
            for k,v in owner.controlnet.state_dict().items():
                torch.testing.assert_close(v,resumed.controlnet.state_dict()[k],rtol=1e-6,atol=1e-7,msg=k)
            def counters(trainer):
                return {name:float(trainer.optimizer.state[p]['step']) for name,p in trainer.controlnet.named_parameters()
                    if p in trainer.optimizer.state}
            assert counters(owner)==counters(resumed)
            assert max(counters(owner).values())==(2. if accumulated else 4.)
        finally:resumed.cleanup()
    finally:
        for h in handles:h.remove()
        owner.cleanup()


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_zero_protected_eval_and_no_grad_are_exact_without_dropout_rng(monkeypatch,kind):
    from iris_3b_native_test import fixture_model
    from core.models.iris_3b.standard_control import IrisStandardControl
    from core.models.iris_3b.control_network import IrisLLLiteControl
    from core.training import block_dropout
    model,_,text,_=fixture_model();model.requires_grad_(False).eval()
    network=(IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
        if kind=='standard' else IrisLLLiteControl(model,input_channels=3,conditioning_channels=5,rank=3))
    x=torch.rand(2,3,8,12);time=torch.tensor([200.,700.])
    config=dict(skip_rate=.2,protect_start=0,protect_end=0)
    for grad,training,options in [(True,True,config|dict(skip_rate=0.)),
        (True,True,config|dict(protect_end=2)),(True,False,config),(False,True,config)]:
        network.train(training)
        with torch.enable_grad() if grad else torch.no_grad():
            expected=model(x,time,text.embeddings,y_mask=text.mask,control_context=network.context(x,strength=.7)).x
            state=torch.random.get_rng_state()
            actual=model(x,time,text.embeddings,y_mask=text.mask,control_context=network.context(x,strength=.7),block_skip_config=options).x
            assert torch.equal(expected,actual) and torch.equal(state,torch.random.get_rng_state())


@pytest.mark.parametrize('state',[([True],(0,1)),([1,False],(0,1)),([True,False],(1,)),([True,False],(0,0)),([False,True],(0,))])
def test_shared_dropout_state_refuses_before_standard_branch(state):
    from iris_3b_native_test import fixture_model
    from core.models.iris_3b.standard_control import IrisStandardControl
    model,_,text,_=fixture_model();model.eval()
    network=IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
    x=torch.rand(2,3,8,12);calls=[];hook=network.branch.register_forward_pre_hook(lambda *a:calls.append(True))
    try:
        with pytest.raises(ValueError,match='shared stochastic-depth state'):
            model(x,torch.tensor([200.,700.]),text.embeddings,y_mask=text.mask,control_context=network.context(x,strength=1.),
                block_skip_config=dict(skip_rate=.2,protect_start=1,protect_end=2),block_skip_state=state)
        assert not calls
    finally:hook.remove()

@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('routing',[False,True])
def test_public_control_stochastic_recipe_and_runner(tmp_path,monkeypatch,kind,routing):
    from iris_3b_control_runner_test import prepare,runner_constructor
    donor,_,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    process,train,network=prepare(root,tmp_path/'public','outpaint','cpu_prefetch',control_type=kind,
        block_skip_rate=.2,block_skip_protect_start=0,block_skip_protect_end=0,
        tread_enable=routing,tread_drop_ratio=.5,tread_start_block=0,tread_end_block=1)
    assert train['block_skip_rate']==.2 and train['block_skip_protect_start']==train['block_skip_protect_end']==0
    owner,_=runner_constructor(process,train,network,root,tmp_path/'public')
    try:assert owner.block_skip_config==dict(skip_rate=.2,protect_start=0,protect_end=0)
    finally:owner.cleanup()


@pytest.mark.parametrize('bad',['rate','bounds','swap','folded','region','configured','inherited'])
def test_control_stochastic_preload_gates(tmp_path,monkeypatch,bad):
    from core.models.iris_3b import loader
    donor,_,root=setup(tmp_path,monkeypatch,'cpu_prefetch')
    config=dict(block_skip_rate=.2,block_skip_protect_start=0,block_skip_protect_end=0)
    if bad=='rate':config['block_skip_rate']=float('nan')
    if bad=='bounds':config['block_skip_protect_start']=-1
    if bad=='swap':config['blocks_to_swap']=1
    if bad=='folded':config['blockskip_enable']=True
    if bad=='region':config['dit_partition_training_enabled']=True
    if bad=='configured':config['dit_rewiring_mode']='configure'
    if bad=='inherited':
        from iris_3b_rewiring_test import fixture
        from core.models.iris_3b.residual_unet import restore_topology
        model,cfg,spec=fixture();restore_topology(model,spec)
        root=loader.save_model(model,cfg,tmp_path/'residual.safetensors')
    donor.cleanup();calls=[]
    monkeypatch.setattr(loader,'load_components',lambda *a,**k:calls.append(True))
    with pytest.raises(ValueError):make(root,tmp_path/'fail',train_config=config)
    assert not calls

@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('routing',[False,True])
def test_control_stochastic_mnt2_gas2_and_rng_resume(tmp_path,monkeypatch,kind,routing):
    test_control_stochastic_updates_samples_and_exact_rng_resume(tmp_path,monkeypatch,kind,'outpaint',routing,accumulated=True)

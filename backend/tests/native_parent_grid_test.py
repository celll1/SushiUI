"""Native codec geometry, duplicate-token equivalence and immediate coarse execution."""
from importlib import import_module

import pytest
import torch

from core.models.components.parent_grid import ParentGrid


def test_zero_initialized_hidden_children_can_learn_distinct_features():
    from core.rewiring.parent_grid import ParentHiddenIO
    module=ParentHiddenIO(8,ParentGrid(16,32))
    value=torch.ones(1,4,8)
    initial=module.local_features(value,2,2,4,4,groups=1)
    assert torch.count_nonzero(initial)==0
    optimizer=torch.optim.SGD(module.parameters(),lr=.01)
    initial.sum().backward();optimizer.step()
    learned=module.local_features(value,2,2,4,4,groups=1)
    assert not torch.equal(learned[:,0],learned[:,1])


def test_qwen_flex_mask_parent_copies_match_dense_causal_reference(monkeypatch):
    from core.models.qwen_image_21.vendor import transformer as vendor
    from core.models.qwen_image_21.residual_unet import restore_topology
    from hybrid_qwen_test import model_and_spec,_forward
    model,_,base=model_and_spec()
    class DenseFlex(vendor.QwenImage21FlexAttnProcessor):
        def __call__(self,*args,**kwargs):
            kwargs['segments']=None
            kwargs['key_valid']=None
            return vendor.QwenImage21AttnProcessor()(*args,**kwargs)
    def mask(image_ids,key_valid,batch,device):
        count=len(image_ids)
        positions=torch.arange(count,device=device)
        allowed=(positions[:,None]>=positions[None,:])|((image_ids[:,None]==image_ids[None,:])&(image_ids[:,None]>=0))
        if key_valid is None:
            key_valid=torch.ones(batch,count,device=device,dtype=torch.bool)
        return allowed[None,None]&key_valid[:,None,None,:]
    monkeypatch.setattr(vendor,'build_qwenimage21_block_causal_mask',mask)
    for block in model.transformer_blocks:block.attn.set_processor(DenseFlex())
    model.eval()
    x=torch.randn(1,8,12,8)
    expected=_forward(model,x)
    graph=dict(base,regions=[dict(base['regions'][0],down='avg_pool',up='nearest')],parent_grid=ParentGrid(16,32).declaration())
    restore_topology(model,graph)
    torch.testing.assert_close(_forward(model,x),expected,rtol=3e-5,atol=4e-6)


@pytest.mark.parametrize('name,classname', [
    ('anima', 'AnimaRuntimeContracts'), ('flux2', 'Flux2RuntimeContracts'),
    ('krea', 'KreaRuntimeContracts'), ('lens', 'LensRuntimeContracts'),
    ('zimage', 'ZImageRuntimeContracts'), ('ideogram4', 'Ideogram4RuntimeContracts'),
    ('minit2i', 'MiniT2IRuntimeContracts'),
])
def test_parent_flat_and_one_level_unet_match_native_initial_prediction(name, classname):
    from backend.tests.rewiring_preservation_ports_test import tensors
    case = getattr(import_module('backend.tests.dit_rewiring_'+name+'_test'), classname)()
    case.setUp()
    try:
        arch = case.spec['architecture']
        port = import_module('core.models.zimage_residual_unet' if arch == 'zimage' else 'core.models.'+arch+'.residual_unet')
        model = case.model.eval()
        port.restore_topology(model, None)
        with torch.no_grad():
            expected = tensors(case.forward())
        flat = dict(case.spec, regions=[], parent_grid=ParentGrid(16, 32).declaration())
        port.restore_topology(model, flat)
        with torch.no_grad():
            lifted = tensors(case.forward())
        for old, actual in zip(expected, lifted):
            torch.testing.assert_close(actual, old, rtol=2e-5, atol=2e-6)
        regions = [dict(region, parent=None, down='avg_pool', up='nearest') for region in case.spec['regions'] if region['parent'] is None]
        unet = dict(flat, regions=regions)
        port.restore_topology(model, unet)
        with torch.no_grad():
            reduced = tensors(case.forward())
        for old, actual in zip(expected, reduced):
            torch.testing.assert_close(actual, old, rtol=3e-5, atol=3e-6)
        model.train()
        if hasattr(model, 'enable_gradient_checkpointing'):
            model.enable_gradient_checkpointing()
        root = getattr(getattr(model, 'model', model), 'net', model)
        if hasattr(root, 'gradient_checkpointing'):
            root.gradient_checkpointing = True
        loss = sum(value.float().square().mean() for value in tensors(case.forward()))
        loss.backward()
        module = root.parent_token_io
        assert module.features.fine_input.weight.grad is not None
        assert torch.isfinite(module.features.fine_input.weight.grad).all()
        assert module.features.fine_input.weight.grad.abs().sum() > 0
        assert not hasattr(model, 'rewiring_preservation')
    finally:
        case.doCleanups()


@pytest.mark.parametrize('name,classname', [('ltx2','Ltx2RuntimeContracts'), ('acestep','AceStepRuntimeContracts'),
    ('sensenova','SenseNovaRuntimeContracts'), ('minimax_h3_layout','MiniMaxH3WrapperResidualContracts')])
def test_native_media_parent_blocks_and_gradients(name, classname):
    from backend.tests.rewiring_preservation_ports_test import tensors
    case = getattr(import_module('backend.tests.dit_rewiring_'+name+'_test'), classname)()
    case.setUp()
    try:
        arch = case.spec['architecture']
        port = import_module('core.models.'+arch+'.residual_unet')
        inner = getattr(case, 'inner', None) or case.model
        owner = case.owner if name == 'sensenova' else getattr(case, 'wrapper', inner)
        forward = (lambda:case.wrapper(**case.args)) if name == 'minimax_h3_layout' else case.forward
        port.restore_topology(owner, None)
        expected = tensors(forward())
        grid = ParentGrid(16,32, dimensions=1 if name == 'acestep' else 2)
        graph = dict(case.spec, parent_grid=grid.declaration(), regions=[dict(case.spec['regions'][0],down='avg_pool',up='nearest')])
        port.restore_topology(owner, graph)
        actual = tensors(forward())
        for old, value in zip(expected, actual):
            torch.testing.assert_close(value, old, rtol=3e-5,atol=4e-6)
        inner.train()
        if hasattr(inner, 'enable_gradient_checkpointing'):
            inner.enable_gradient_checkpointing()
        elif hasattr(inner, 'gradient_checkpointing'):
            inner.gradient_checkpointing = True
        actual = tensors(forward())
        sum(value.float().square().mean() for value in actual).backward()
        assert inner.parent_token_io.fine_input.weight.grad is not None
        assert torch.isfinite(inner.parent_token_io.fine_input.weight.grad).all()
    finally:
        case.doCleanups()


def test_qwen_parent_grid_native_forward_and_artifact(tmp_path):
    from hybrid_qwen_test import model_and_spec, _forward
    from core.models.qwen_image_21.residual_unet import restore_topology, model_topology_metadata
    from core.models.qwen_image_21.artifact import load_transformer, artifact_metadata
    from core.models.common.single_file_format import save_single_file_state
    model, _, base = model_and_spec()
    model.eval()
    x = torch.randn(1, 8, 12, 8)
    expected = _forward(model, x)
    flat = dict(base, regions=[], parent_grid=ParentGrid(16, 32).declaration())
    restore_topology(model, flat)
    torch.testing.assert_close(_forward(model, x), expected, rtol=2e-5, atol=2e-6)
    graph = dict(flat, regions=[dict(base['regions'][0], down='avg_pool', up='nearest')])
    restore_topology(model, graph)
    torch.testing.assert_close(_forward(model, x), expected, rtol=2e-5, atol=2e-6)
    _forward(model, x).square().mean().backward()
    assert model.parent_token_io.features.fine_input.weight.grad is not None
    path = tmp_path/'qwen.safetensors'
    save_single_file_state(model.state_dict(), dict(artifact_metadata('transformer', dict(model.config)),
        **model_topology_metadata(model)), str(path))
    loaded, _ = load_transformer(str(path), dict(model.config), torch.float32)
    assert loaded.state_dict().keys()==model.state_dict().keys()
    for key,value in model.state_dict().items():
        assert torch.equal(value,loaded.state_dict()[key])
    torch.testing.assert_close(_forward(loaded, x), _forward(model, x), rtol=1e-5, atol=1e-6)
    from core.models.qwen_image_21.loader import _load_hybrid_directory
    directory=_load_hybrid_directory(str(tmp_path),dict(model.config),torch.float32,graph)
    for key,value in model.state_dict().items():
        assert torch.equal(value,directory.state_dict()[key])


@pytest.mark.parametrize('padding', ['zero_masked', 'learned'])
def test_ming_parent_grid_frames_and_references(padding):
    torch.manual_seed(222)
    from ming_image_01_rewiring_test import config, spec_for
    from core.models.ming_image_01.model_definition import create_transformer
    from core.models.ming_image_01.residual_unet import restore_topology
    model = create_transformer(config(padding), device='cpu', dtype=torch.float32).eval()
    images = [torch.randn(16, 3 if padding == 'learned' else 1, 16, 16)]
    references = [torch.randn(16, 2, 16, 16)]
    text, caption = [torch.randn(5, 8)], [torch.randn(3, 24)]
    def forward():
        return model(images, torch.tensor([.4]), text, cap_feats_2=caption, ref_x=references).sample[0]
    expected = forward()
    spec = spec_for(model)
    flat = dict(spec, regions=[], parent_grid=ParentGrid(16, 32).declaration())
    restore_topology(model, flat)
    torch.testing.assert_close(forward(), expected, rtol=3e-5, atol=4e-6)
    graph = dict(flat, regions=[dict(spec['regions'][0], down='avg_pool', up='nearest')])
    restore_topology(model, graph)
    torch.testing.assert_close(forward(), expected, rtol=3e-5, atol=4e-6)


@pytest.mark.parametrize('shape', [(8, 12), (6, 10)])
def test_convolutional_unet_parent_outer_and_coarse_middle(shape):
    from diffusers import UNet2DConditionModel
    from core.rewiring.parent_unet import install
    model = UNet2DConditionModel(in_channels=2, out_channels=2, block_out_channels=(8, 16),
        down_block_types=('CrossAttnDownBlock2D', 'DownBlock2D'),
        up_block_types=('UpBlock2D', 'CrossAttnUpBlock2D'), cross_attention_dim=8,
        attention_head_dim=2, norm_num_groups=2, layers_per_block=1).eval()
    x, text, t = torch.randn(1, 2, *shape), torch.randn(1, 3, 8), torch.tensor([.4])
    expected = model(x, t, text).sample
    install(model, ParentGrid(8, 16).declaration())
    actual = model(x, t, text).sample
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
    actual.square().mean().backward()
    assert model.parent_token_io.fine_input.weight.grad is not None


@pytest.mark.parametrize('source,target', [(16,16), (32,16), (24,16)])
def test_nonredundant_pooling_uses_coarse_blocks_immediately(source, target):
    from dit_rewiring_anima_test import AnimaRuntimeContracts
    from core.models.anima.residual_unet import restore_topology
    case=AnimaRuntimeContracts();case.setUp()
    try:
        model=case.model
        case.image=torch.randn(1,4,1,24,24,requires_grad=True)
        case.padding=torch.zeros(1,1,24,24)
        regions=[dict(case.spec['regions'][0],down='avg_pool',up='nearest')]
        graph=dict(case.spec,regions=regions,parent_grid=ParentGrid(source,target).declaration())
        restore_topology(model,graph)
        calls=[]
        handles=[block.register_forward_pre_hook(lambda m,args:calls.append(tuple(args[0].shape[2:4]))) for block in model.blocks]
        try:
            result=case.forward()
        finally:
            for handle in handles:handle.remove()
        assert len(calls)==len(model.blocks)
        assert calls[regions[0]['start_block']][0]*calls[regions[0]['start_block']][1] < calls[0][0]*calls[0][1]
        assert torch.isfinite(result).all()
        result.square().mean().backward()
        assert model.parent_token_io.features.fine_input.weight.grad is not None
        assert not hasattr(model,'rewiring_preservation')
    finally:
        case.doCleanups()


@pytest.mark.parametrize('process,kind', [('ddpm','epsilon'),('ddpm','velocity'),('ddpm','sample'),
    ('flow','epsilon'),('flow','velocity'),('flow','sample')])
def test_estimated_noise_boundary_does_not_read_training_noise(process,kind):
    from types import SimpleNamespace
    from vae_swap_noise_leak_test import _estimated_pair
    from core.models.components.sd_vae_alignment import map_input,map_prediction
    from core.models.components.image_noise_context import noise_scope
    model=SimpleNamespace(vae_latent_bridge=_estimated_pair(2,4))
    sample=torch.randn(2,4,8,12)
    raw=torch.randn(2,6,8,12,requires_grad=True)
    alpha,sigma=torch.tensor([.3,.8]),torch.tensor([.7,.2])
    values=[]
    for noise in (None,torch.randn_like(sample)):
        with noise_scope(noise):
            mapped=map_input(model,sample,alpha=alpha,sigma=sigma)
            values.append(map_prediction(model,raw,noise_process=process,prediction_target=kind,
                sigma=sigma,alpha=alpha,x_t=sample))
            assert mapped.shape==(2,6,8,12)
    torch.testing.assert_close(*values,rtol=0,atol=0)
    values[0].square().mean().backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()


def test_frame_noise_estimate_matches_each_native_frame():
    from vae_swap_noise_leak_test import _estimated_pair
    prior=_estimated_pair(2,4).noise_prior
    value=torch.randn(2,4,3,8,12)
    sigma,alpha=torch.tensor([.2,.8]),torch.tensor([.6,.1])
    result=prior.estimate(value,sigma,alpha=alpha)
    for index in range(3):
        torch.testing.assert_close(result[:,:,index],prior.estimate(value[:,:,index],sigma,alpha=alpha))


def test_anima_generic_parent_survives_split_optimizer_io():
    from anima_token_lift_training_test import tiny,topology
    from core.models.anima.residual_unet import restore_topology
    from core.models.anima.vae_alignment import split_passthrough_io
    model=tiny()
    graph=topology(model)
    graph.pop('token_lift')
    graph.update(parent_grid=ParentGrid(8,32).declaration(),regions=[])
    restore_topology(model,graph)
    split_passthrough_io(model)
    x=torch.randn(1,4,1,8,12)
    result=model(x,torch.tensor([.3]),torch.randn(1,3,12),padding_mask=torch.zeros(1,1,8,12))
    result.square().mean().backward()
    assert result.shape==x.shape
    assert model.parent_token_io.features.fine_input.weight.grad is not None


def test_sd_parent_artifact_retains_structural_weights(tmp_path):
    from diffusers import UNet2DConditionModel
    from latent_adapter_contract_test import declaration,identity
    from core.models.components.vae_alignment import SpatialLatentBridge
    from core.models.components.spatial_swap import install
    from core.models.components.sd_vae_alignment import checkpoint_metadata,split_unet_state,load_unet_artifact
    from core.models.common.single_file_format import save_single_file_state
    from core.training.adapters.state_dict_converter import convert_unet_state_dict_to_original
    model=UNet2DConditionModel(in_channels=8,out_channels=8,block_out_channels=(8,16),
        norm_num_groups=4,layers_per_block=1,cross_attention_dim=8,
        down_block_types=('CrossAttnDownBlock2D','DownBlock2D'),up_block_types=('UpBlock2D','CrossAttnUpBlock2D')).eval()
    install(model,dict(declaration(4,8),hidden_grid=ParentGrid(8,16).declaration()))
    model.vae_latent_bridge.initialize_from_pair(identity(SpatialLatentBridge(8,4)),identity(SpatialLatentBridge(4,8)))
    torch.nn.init.normal_(model.parent_token_io.fine_input.weight,std=.01)
    native,extra=split_unet_state(model)
    state={'model.diffusion_model.'+key:value for key,value in {**convert_unet_state_dict_to_original(native),**extra}.items()}
    path=tmp_path/'parent.safetensors'
    save_single_file_state(state,checkpoint_metadata(model),str(path))
    loaded=load_unet_artifact(path,dtype=torch.float32)
    for key,value in model.state_dict().items():
        assert torch.equal(value,loaded.state_dict()[key])
    x,text=torch.randn(1,8,8,12),torch.randn(1,3,8)
    torch.testing.assert_close(loaded(x,.4,text).sample,model(x,.4,text).sample)


@pytest.mark.parametrize('parent',[False,True])
def test_qwen_partition_references_and_full_canvas_noise_estimate(parent):
    from qwen_partition_generation_test import model,inputs,strips,PartitionExecutor,resolve_partition_plan
    from core.models.qwen_image_21.vendor import QwenImage21Transformer2DModel
    from core.models.qwen_image_21.residual_unet import native_config,restore_topology
    from core.rewiring.spec import build_spec,OPERATORS
    from vae_swap_noise_leak_test import _estimated_pair
    net=QwenImage21Transformer2DModel.from_config(dict(model().config,in_channels=12,out_channels=12,num_layers=6)).eval()
    net.add_module('vae_latent_bridge',_estimated_pair(4,8))
    graph=build_spec('qwen_image_21',[dict(name='main',block_count=6)],
        [dict(id='middle',stream='main',parent=None,start_block=1,end_block=5,down_factor=[2,2],**dict(OPERATORS,up='nearest'))],
        native_config(dict(net.config)),parent_grid=ParentGrid(16,32).declaration() if parent else None)
    restore_topology(net,graph)
    args=inputs(True)
    plan=resolve_partition_plan(dict(mode='manual',layout=strips(3),halo_tokens=0),4,12)
    pair=net.vae_latent_bridge
    full=args['hidden_states'][:,-48:].transpose(1,2).reshape(1,8,1,4,12)
    expected=pair.noise_prior.estimate(full,args['timestep'])
    seen=[]
    for name in ('flow_state','flow_velocity'):
        original=getattr(pair,name)
        def capture(*a,_original=original,**kw):
            if kw.get('estimate') is not None:seen.append(kw['estimate'])
            return _original(*a,**kw)
        setattr(pair,name,capture)
    executor=PartitionExecutor(net,plan,use_cache=False)
    try:
        result=executor.predict(branch='cond',**args)
        assert result.shape==(1,48,8) and torch.isfinite(result).all()
        assert len(seen)==2*len(executor.plan.inputs)
        for i,box in enumerate(executor.plan.inputs):
            crop=expected[...,box.top:box.bottom,box.left:box.right]
            assert torch.equal(seen[2*i],crop) and torch.equal(seen[2*i+1],crop)
    finally:
        executor.close()


def test_ming_partition_full_canvas_noise_estimate_without_exposure_noise():
    from ming_image_01_rewiring_test import config
    from core.models.ming_image_01.model_definition import create_transformer
    from core.models.ming_image_01.partition_generation import MingPartitionExecutor
    from core.inference.qwen_image_21_partition import resolve_partition_plan
    from vae_swap_noise_leak_test import _estimated_pair
    model=create_transformer(dict(config('zero_masked'),in_channels=24),device='cpu',dtype=torch.float32).eval()
    pair=_estimated_pair(8,16)
    model.add_module('vae_latent_bridge',pair)
    value=torch.randn(1,16,1,16,16);t=torch.tensor([.4])
    expected=pair.noise_prior.estimate(value,1-t)
    seen=[]
    for name in ('flow_state','flow_velocity'):
        original=getattr(pair,name)
        def capture(*a,_original=original,**kw):
            if kw.get('estimate') is not None:seen.append(kw['estimate'])
            return _original(*a,**kw)
        setattr(pair,name,capture)
    plan=resolve_partition_plan(dict(mode='manual',layout=dict(axis='x',ratio=.5,first=None,second=None),halo_tokens=0),8,8)
    executor=MingPartitionExecutor(model,plan)
    result=executor.predict(list(value.unbind()),t,[torch.randn(4,8)],encoder_hidden_states_2=[torch.randn(3,24)])[0][0]
    assert result.shape==value[0].shape and torch.isfinite(result).all()
    assert len(seen)==2*len(executor.plan.inputs)
    for i,box in enumerate(executor.plan.inputs):
        crop=expected[...,box.top*2:box.bottom*2,box.left*2:box.right*2]
        assert torch.equal(seen[2*i],crop) and torch.equal(seen[2*i+1],crop)

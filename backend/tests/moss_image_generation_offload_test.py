"""Production MOSS generation streaming, adapters, image edits and rollback."""
import json
import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from core.models.moss_image.block_offload import generation_swap_settings
from core.models.moss_image.loader import load_components
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.residual_unet import restore_topology,native_config,model_topology_metadata
from core.models.moss_image.lora import flatten_to_key
from moss_image_training_public_test import package,topology
from moss_image_generation_backend_test import params
from api.param_defaults import GENERATION_DEFAULTS,IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS


def cpu_transfers(monkeypatch):
    import core.memory_management.frozen_module_offload_conductor as frozen
    original_to=torch.Tensor.to
    def cpu_to(tensor,*args,**kwargs):
        if args and isinstance(args[0],(str,torch.device)) and torch.device(args[0]).type=='cuda':args=(torch.device('cpu'),*args[1:])
        if kwargs.get('device') is not None and torch.device(kwargs['device']).type=='cuda':kwargs['device']=torch.device('cpu')
        return original_to(tensor,*args,**kwargs)
    monkeypatch.setattr(torch.Tensor,'to',cpu_to)
    engine=frozen.FrozenSequentialTransferEngine
    def cpu_engine(**kwargs):
        kwargs.update(device=torch.device('cpu'),stream=None)
        return engine(**kwargs)
    monkeypatch.setattr(frozen,'FrozenSequentialTransferEngine',cpu_engine)
    original=frozen.FrozenModuleOffloadConductor.__init__
    def init(self,**kwargs):
        kwargs['use_pinned_memory']=False
        original(self,**kwargs)
    monkeypatch.setattr(frozen.FrozenModuleOffloadConductor,'__init__',init)


def install(tmp_path,profile):
    model=package(tmp_path)
    if profile=='packed':
        from core.models.moss_image.conversion import convert_shard
        config=dict(native_config(model),dim=256,ffn_dim=256,num_heads=4)
        model=MOSSImageTransformer(**config)
        source=tmp_path/'base/transformer/diffusion_pytorch_model.safetensors'
        save_file(model.state_dict(),str(source));source.with_name('config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')))
        packed=tmp_path/'packed.safetensors'
        convert_shard(source,packed,config,expected_keys=model.state_dict(),provenance={'test':True})
        source.write_bytes(packed.read_bytes())
    result=load_components(tmp_path/'base',torch_dtype=torch.float32)
    model=result['transformer']
    if profile in ('hybrid','parent_hybrid'):
        from moss_image_hybrid_test import graph
        restore_topology(model,graph(model,profile=='parent_hybrid'))
        with torch.no_grad():
            for value in model.rewiring_modules.parameters():value.add_(torch.randn_like(value)*.001)
    if profile in ('gated','parent'):
        from moss_image_parent_grid_test import parent_spec
        restore_topology(model,parent_spec(model) if profile=='parent' else topology(model))
        with torch.no_grad():
            if profile=='gated':model.rewiring_preservation.regions['middle'].gate.fill_(.6)
            else:model.parent_token_io.features.fine_input.weight.normal_(std=.01)
    from core.pipeline import DiffusionPipelineManager
    manager=DiffusionPipelineManager();manager.device='cuda'
    manager._install_moss_image(result,model_id='streamed',source_type='checkpoint',source=str(tmp_path/'base'))
    return manager


def adapters(tmp_path,model,algorithm="lora"):
    values={}
    for path,layer in [('layers.2.proj.q',model.layers[2].proj['q']),('text_embedder.proj',model.text_embedder.proj)]:
        stem=flatten_to_key(path)
        values[stem+'.lora_down.weight']=torch.randn(2,layer.in_features)*.01
        values[stem+'.lora_up.weight']=torch.randn(layer.out_features,2)*.01
    if algorithm != 'lora':
        from types import SimpleNamespace
        from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
        trainer=SimpleNamespace(adapter_algorithm={"dora":"lora","doha":"loha","dokr":"lokr"}.get(algorithm,algorithm),weight_decompose=algorithm in ("dora","doha","dokr"),transformer=model,config={})
        adapter=MossImageLoRAAdapter(trainer,2,2)
        values={}
        for path,layer in [('layers.2.proj.q',model.layers[2].proj['q']),('text_embedder.proj',model.text_embedder.proj)]:
            stem=flatten_to_key(path)
            branch=adapter.build_branch(layer,stem)
            with torch.no_grad():
                for value in branch.trainable_parameters():value.normal_(std=.3)
            values.update({stem+'.'+key:value for key,value in branch.export_tensors().items()})
            values[stem+'.alpha']=torch.tensor(2.)
    lora=tmp_path/'lora.safetensors'
    save_file(values,str(lora),metadata=dict(model_type='moss_image',lora_alpha='2',**model_topology_metadata(model)))
    from core.models.moss_image.control import MossImageControl
    control=MossImageControl(model.config,rank=2,conditioning_channels=4,topology=getattr(model,'_residual_unet_spec',None))
    with torch.no_grad():
        for value in control.parameters():value.normal_(std=.01)
    path=tmp_path/'control.safetensors';control.save(path)
    config=dict(model_path=str(path),strength=.6,start_step=0,end_step=1000,is_lllite=True)
    return dict(loras=[dict(path=str(lora),strength=.7)],controlnets=[config],
        controlnet_images=[dict(config,image=Image.new('RGB',(64,32),(40,180,90)))])


def request(operation,extra,*,enabled,pinned):
    defaults=dict(txt=GENERATION_DEFAULTS,img=IMG2IMG_DEFAULTS,mask=INPAINT_DEFAULTS,out=OUTPAINT_DEFAULTS)[operation]
    result=params(defaults,width=64,height=32,mask_blur=0,denoising_strength=.7,
        canvas_width=96,canvas_height=32,place_x=32,place_y=0,place_width=32,place_height=16,
        enable_block_swap=enabled,blocks_to_swap=3,use_pinned_memory=pinned,block_swap_ring_size=1 if pinned else 2,**extra)
    result['moss_image_options'].update(slg_layers=[2],slg_scale=1.1,slg_start=0.,slg_stop=1.)
    return result


def generate(owner,operation,values,**callbacks):
    image=Image.new('RGB',(32,16),(120,80,140))
    if operation=='txt':return owner.generate_txt2img(values,**callbacks)[0]
    if operation=='img':return owner.generate_img2img(values,image,**callbacks)[0]
    if operation=='out':return owner.generate_outpaint(values,image,**callbacks)[0]
    mask=Image.new('L',(64,32),0);mask.paste(255,(32,0,64,32))
    return owner.generate_inpaint(values,image,mask,**callbacks)[0]


def assert_restored(owner,before,hooks):
    model=owner.moss_image_components['transformer']
    for key,value in before.items():assert torch.equal(model.state_dict()[key].cpu(),value)
    assert hooks==[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    assert all(p.device.type=='cpu' for name in ('transformer','text_encoder','vae') for p in owner.moss_image_components[name].parameters())


@pytest.mark.parametrize('profile',['native','gated','parent','packed','hybrid','parent_hybrid'])
@pytest.mark.parametrize('operation',['txt','img','mask','out'])
@pytest.mark.parametrize('pinned',[False,True])
def test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,profile,operation,pinned,cuda=False,algorithm="lora",guidance_override=None):
    if not cuda:cpu_transfers(monkeypatch)
    torch.manual_seed(71)
    owner=install(tmp_path,profile);model=owner.moss_image_components['transformer']
    extra=adapters(tmp_path,model,algorithm)
    extra.update(guidance_override or {})
    before={key:value.cpu().clone() for key,value in model.state_dict().items()}
    hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    reference_steps=[];actual_steps=[]
    expected=generate(owner,operation,request(operation,extra,enabled=False,pinned=pinned),progress_callback=lambda *event:reference_steps.append(event[2].cpu().clone()))
    assert_restored(owner,before,hooks)
    values=request(operation,extra,enabled=True,pinned=pinned)
    actual=generate(owner,operation,values,progress_callback=lambda *event:actual_steps.append(event[2].cpu().clone()))
    assert_restored(owner,before,hooks)
    for left,right in zip(actual_steps,reference_steps):torch.testing.assert_close(left,right,atol=2e-6,rtol=2e-5)
    errors=[np.abs(np.asarray(left,dtype=np.int16)-np.asarray(right,dtype=np.int16)) for left,right in zip(actual,expected)]
    assert all(int(error.max())<=(0 if cuda else 1) for error in errors), ([(int(error.max()),int(np.count_nonzero(error))) for error in errors], [float((left-right).abs().max()) for left,right in zip(actual_steps,reference_steps)])
    recorded=values['moss_image_actual']['block_swap']
    assert recorded['enabled'] and recorded['blocks_to_swap']==3 and recorded['ring_size']==(1 if pinned else 2)
    assert recorded['transfers']['h2d_bytes']>0 and recorded['use_pinned_memory']==pinned
    assert recorded['cpu_master_bytes']>0
    if cuda:assert recorded['pinned_host_bytes']==(recorded['cpu_master_bytes'] if pinned else 0)
    assert json.loads(json.dumps(values['moss_image_actual']))['block_swap']==recorded
    assert_restored(owner,before,hooks)
    if not cuda:assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('failure',['cancel','forward'])
def test_streaming_cancellation_and_forward_error_restore_next_generation(tmp_path,monkeypatch,failure,cuda=False,algorithm="lora"):
    if not cuda:cpu_transfers(monkeypatch)
    owner=install(tmp_path,'gated');model=owner.moss_image_components['transformer']
    extra=adapters(tmp_path,model,algorithm)
    before={key:value.cpu().clone() for key,value in model.state_dict().items()}
    hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    expected=generate(owner,'txt',request('txt',extra,enabled=False,pinned=False))
    original=model.layers[2].forward
    def broken(*args,**kwargs):raise RuntimeError('injected layer error')
    if failure=='forward':monkeypatch.setattr(model.layers[2],'forward',broken)
    def cancel(*args):owner.cancel_requested=True
    with pytest.raises(RuntimeError,match='cancelled|injected layer error'):
        generate(owner,'txt',request('txt',extra,enabled=True,pinned=False),progress_callback=cancel if failure=='cancel' else None)
    assert_restored(owner,before,hooks)
    owner.cancel_requested=False
    if failure=='forward':monkeypatch.setattr(model.layers[2],'forward',original)
    actual=generate(owner,'txt',request('txt',extra,enabled=True,pinned=False))
    delta=np.abs(np.asarray(actual[0],dtype=np.int16)-np.asarray(expected[0],dtype=np.int16))
    assert int(delta.max())<=(0 if cuda else 1)


def test_generation_streaming_raw_validation():
    model=MOSSImageTransformer(dim=32,ffn_dim=64,freq_dim=8,latent_channels=8,num_heads=2,num_layers=4,text_dim=16)
    assert generation_swap_settings(model,dict(enable_block_swap=False,blocks_to_swap=999),'cpu') is None
    assert generation_swap_settings(model,dict(enable_block_swap=True,blocks_to_swap=0),'cpu') is None
    for change in ({'enable_block_swap':1},{'blocks_to_swap':True},{'blocks_to_swap':4},{'blocks_to_swap':-1},
                   {'block_swap_ring_size':True},{'block_swap_ring_size':0},{'use_pinned_memory':1}):
        with pytest.raises(ValueError):generation_swap_settings(model,dict(dict(enable_block_swap=True,blocks_to_swap=2),**change),'cuda')
    with pytest.raises(ValueError,match='requires CUDA'):generation_swap_settings(model,dict(enable_block_swap=True,blocks_to_swap=2),'cpu')



@pytest.mark.parametrize('operation',['txt','mask'])
def test_saved_aligned_codec_streaming(tmp_path,monkeypatch,operation,cuda=False):
    if not cuda:cpu_transfers(monkeypatch)
    from moss_image_vae_swap_test import test_full_swap_train_save_restore_and_resume
    test_full_swap_train_save_restore_and_resume(tmp_path,16,3,True)
    loaded=load_components(tmp_path/'run/run_step_000002.safetensors',torch_dtype=torch.float32)
    from core.pipeline import DiffusionPipelineManager
    owner=DiffusionPipelineManager();owner.device='cuda'
    owner._install_moss_image(loaded,model_id='aligned',source_type='checkpoint',source=str(tmp_path/'run/run_step_000002.safetensors'))
    model=loaded['transformer'];before={key:value.cpu().clone() for key,value in model.state_dict().items()}
    hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    baseline=generate(owner,operation,request(operation,{},enabled=False,pinned=False))
    values=request(operation,{},enabled=True,pinned=False)
    actual=generate(owner,operation,values)
    assert all(np.array_equal(np.asarray(left),np.asarray(right)) for left,right in zip(actual,baseline))
    assert values['moss_image_actual']['codec']['latent_channels']==3
    assert values['moss_image_actual']['block_swap']['enabled']
    assert_restored(owner,before,hooks)


def test_lora_installed_gate_structure_streams_and_restores(tmp_path,monkeypatch,cuda=False):
    if not cuda:cpu_transfers(monkeypatch)
    owner=install(tmp_path,'native');model=owner.moss_image_components['transformer']
    spec=topology(model)
    from core.rewiring.spec import checkpoint_metadata
    stem=flatten_to_key('layers.2.proj.q');layer=model.layers[2].proj['q']
    values={stem+'.lora_down.weight':torch.randn(2,layer.in_features)*.01,
        stem+'.lora_up.weight':torch.randn(layer.out_features,2)*.01,'moss_unet_gates.middle':torch.tensor(.6)}
    path=tmp_path/'gated_lora.safetensors'
    save_file(values,str(path),metadata=dict(model_type='moss_image',lora_alpha='2',**checkpoint_metadata(spec)))
    extra=dict(loras=[dict(path=str(path),strength=1.)])
    before={key:value.cpu().clone() for key,value in model.state_dict().items()}
    hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    reference=generate(owner,'txt',request('txt',extra,enabled=False,pinned=False))
    work=request('txt',extra,enabled=True,pinned=False)
    actual=generate(owner,'txt',work)
    error=np.abs(np.asarray(actual[0],dtype=np.int16)-np.asarray(reference[0],dtype=np.int16))
    assert int(error.max())<=(0 if cuda else 1)
    assert not hasattr(model,'rewiring_preservation') and not hasattr(model,'_residual_unet_spec')
    assert work['dit_rewiring_actual']['spec']==spec
    assert_restored(owner,before,hooks)

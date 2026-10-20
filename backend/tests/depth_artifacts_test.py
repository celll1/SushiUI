"""Depth artifacts preserve source precision, codec metadata and atomic resume siblings."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from core.depth.artifacts import describe_source,load_exact,publish,META,META_HASH
from core.depth.conversion import construct
from core.depth.resume import sidecar_writer
from core.depth.ports import port_for
from core.rewiring.spec import canonical_json,digest
from anima_token_lift_training_test import tiny
from anima_local_refiner_test import call


def source_file(path, model, architecture='anima', prefix=''):
    port=port_for(architecture)
    key={'anima':'transformer_config','qwen_image_21':'config','krea2':'krea2_config','zimage':'transformer_config'}[architecture]
    state={prefix+k:v.detach().clone() for k,v in model.state_dict().items()}
    state['vae.private_synthetic_marker']=torch.ones(2)
    save_file(state,str(path),metadata={key:canonical_json(port.config(model)), 'model_type':architecture,
        'component':'transformer','synthetic':'yes'})
    return describe_source(path,architecture)


def test_exact_source_reload_recovers_fp32_before_conversion(tmp_path):
    model=tiny(aligned=False)
    source=source_file(tmp_path/'source.safetensors',model,prefix='net.')
    rounded=deepcopy(model).to(torch.bfloat16)
    recovered=load_exact(rounded,'anima',source)
    assert next(recovered.parameters()).dtype==torch.float32
    assert all(torch.equal(v,recovered.state_dict()[k]) for k,v in model.state_dict().items())


@pytest.mark.parametrize('count',[1,2])
def test_shallow_native_inspection_has_no_invalid_unet_preset(tmp_path,count):
    from core.rewiring.inspect import inspect_model
    model=tiny(aligned=False)
    model.blocks=torch.nn.ModuleList(list(model.blocks)[:count]);model.num_blocks=count
    source=source_file(tmp_path/'shallow.safetensors',model)
    assert inspect_model(str(source['root']))['initial_spec'] is None


def test_atomic_publish_strict_native_reload_and_no_overwrite(tmp_path):
    from core.models.anima.anima_loader import load_anima_dit
    torch.manual_seed(4)
    model=tiny(aligned=False)
    source=source_file(tmp_path/'source.safetensors',model)
    exact=load_exact(model,'anima',source)
    student,plan=construct(exact,'anima',dict(remove=[],insert=[dict(before=3,donor=2,count=1)]))
    result=publish(student,exact,source,plan,'added.safetensors')
    saved=Path(result['model_path'])
    assert saved.parent.name=='added.depth'
    with safe_open(str(saved),framework='pt',device='cpu') as handle:
        record=json.loads(handle.metadata()[META])
        assert handle.metadata()[META_HASH]==digest(record)
        assert torch.equal(handle.get_tensor('vae.private_synthetic_marker'),torch.ones(2))
    restored=load_anima_dit(str(saved),dtype=torch.float32,device='cpu')
    loaded_source=load_anima_dit(str(source['root']),dtype=torch.float32,device='cpu')
    # mmap alignment changes CPU BLAS rounding; compare identical owned storage.
    for native in (restored,loaded_source):
        for parameter in native.parameters():parameter.data=parameter.data.clone()
    assert restored.num_blocks==7
    x,t,text=torch.randn(1,2,1,8,8),torch.tensor([.4]),torch.randn(1,3,12)
    with torch.no_grad():torch.testing.assert_close(call(restored,x,t,text),call(loaded_source,x,t,text),atol=0,rtol=0)
    with pytest.raises(FileExistsError):publish(student,exact,source,plan,'added.safetensors')
    with pytest.raises(ValueError):publish(student,exact,source,plan,'../escape.safetensors')


def test_cancelled_export_never_publishes_candidate(tmp_path):
    from core.rewiring.fitting import InitializationCancelled
    model=tiny(aligned=False)
    source=source_file(tmp_path/'source.safetensors',model)
    exact=load_exact(model,'anima',source)
    student,plan=construct(exact,'anima',dict(remove=[2],insert=[]))
    with pytest.raises(InitializationCancelled):publish(student,exact,source,plan,'cancel.safetensors',cancelled=lambda:True)
    assert not (tmp_path/'cancel.depth').exists()
    assert list(tmp_path.glob('.sushi-depth-*'))==[]


def test_sidecars_keep_boundary_and_reject_pending_gradients(tmp_path):
    from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
    model=tiny(aligned=False)
    student,plan=construct(model,'anima',dict(remove=[2],insert=[]))
    state=tmp_path/'state.json'
    state.write_text(json.dumps(dict(global_step=12,gradient_accumulation_steps=2,dit_rewiring_spec=None)))
    opts=dict(deepcopy(DEPTH_CONVERSION_DEFAULTS),resume_state=str(state))
    target=tmp_path/'output';target.mkdir()
    sidecar_writer(opts,plan,student,'new_step_000012')(target)
    output=json.loads((target/'new_step_000012_state.json').read_text())
    assert output['global_step']==12 and output['dit_depth_conversion']['target_count']==5
    state.write_text(json.dumps(dict(global_step=13,gradient_accumulation_steps=2)))
    with pytest.raises(ValueError,match='boundary'):sidecar_writer(opts,plan,student,'bad')


def test_fused_optimizer_keeps_separate_text_encoder_chunk(tmp_path):
    from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
    model=tiny(aligned=False)
    student,plan=construct(model,'anima',dict(remove=[2],insert=[]))
    names=['transformer.'+name for name,_ in model.named_parameters()]
    body=dict(state={},param_groups=[dict(params=list(range(len(names))))],
              _sushi_param_names=[names],_sushi_opt_class='AdamW')
    text=dict(state={0:dict(step=torch.tensor(7.),exp_avg=torch.ones(3))},param_groups=[dict(params=[0])],
              _sushi_param_names=[['text_encoder.weight']],_sushi_opt_class='AdamW')
    optimizer=tmp_path/'optimizer.pt'
    torch.save(dict(_sushi_fused_group_states=[body,text]),optimizer)
    state=tmp_path/'state.json';state.write_text(json.dumps(dict(global_step=12)))
    opts=dict(deepcopy(DEPTH_CONVERSION_DEFAULTS),resume_state=str(state),resume_optimizer=str(optimizer))
    target=tmp_path/'output';target.mkdir()
    sidecar_writer(opts,plan,student,'new_step_12')(target)
    restored=torch.load(target/'new_step_12_optimizer.pt',weights_only=True)
    chunk=restored['_sushi_fused_group_states'][1]
    assert chunk['_sushi_param_names']==text['_sushi_param_names']
    assert torch.equal(chunk['state'][0]['exp_avg'],text['state'][0]['exp_avg'])


@pytest.mark.parametrize('architecture',['qwen_image_21','krea2','zimage'])
def test_other_native_component_export_and_reload(tmp_path,architecture):
    from depth_ports_test import native_case
    model,forward=native_case(architecture,torch.float32)
    port=port_for(architecture)
    source=source_file(tmp_path/'source.safetensors',model,architecture,prefix='transformer.' if architecture=='krea2' else '')
    exact=load_exact(model,architecture,source)
    student,plan=construct(exact,architecture,dict(remove=[],insert=[dict(before=3,donor=2,count=1)]))
    result=publish(student,exact,source,plan,'added.safetensors')
    with safe_open(result['model_path'],framework='pt',device='cpu') as h:
        metadata=h.metadata()
        config=json.loads(metadata[source['config_key']])
        assert config[port.count]==plan['target_count']
        if architecture=='zimage':restored=type(student)(**config)
        else:restored=type(student).from_config(config)
        port.topology_port().restore_topology(restored,plan['target_topology'])
        state={k:h.get_tensor(source['prefix']+k) for k in restored.state_dict()}
    restored.load_state_dict(state,strict=True)
    from core.depth.examples import prediction
    with torch.no_grad():torch.testing.assert_close(prediction(forward(restored)),prediction(forward(student)),atol=0,rtol=0)


def test_ming_package_keeps_assets_and_updates_native_depth(tmp_path):
    from ming_image_01_artifact_test import package,write_json
    from core.models.ming_image_01.artifact import inspect_artifact
    from core.models.ming_image_01.model_definition import create_transformer
    from depth_test_models import case
    root=tmp_path/'source';root.mkdir()
    package.__wrapped__(root)
    model,forward=case('ming_image_01')
    config=port_for('ming_image_01').config(model)
    write_json(root/'transformer/config.json',dict(config,_class_name='DiffusionTransformer'))
    mlp=json.loads((root/'mlp/config.json').read_text())
    write_json(root/'mlp/config.json',dict(mlp,diffusion_c_input_dim=config['cap_feat_dim']))
    save_file(model.state_dict(),str(root/'transformer/model.safetensors'))
    asset=(root/'vae/model.safetensors').read_bytes()
    source=describe_source(root,'ming_image_01')
    exact=load_exact(model,'ming_image_01',source)
    student,plan=construct(exact,'ming_image_01',dict(remove=[],insert=[dict(before=3,donor=2,count=1)]))
    result=publish(student,exact,source,plan,'added')
    target=inspect_artifact(result['model_path'])
    assert target.configs['transformer']['n_layers']==7
    assert (target.root/'vae/model.safetensors').read_bytes()==asset
    restored=create_transformer(target.configs['transformer'],device='cpu',dtype=torch.float32)
    with safe_open(str(target.root/'transformer/diffusion_pytorch_model.safetensors'),framework='pt',device='cpu') as h:
        restored.load_state_dict({name:h.get_tensor(name) for name in restored.state_dict()},strict=True)
    from core.depth.examples import prediction
    with torch.no_grad():torch.testing.assert_close(prediction(forward(restored)),prediction(forward(student)),atol=0,rtol=0)


def test_qwen_package_uses_normal_loader_and_keeps_conditioner_references(tmp_path):
    from core.models.qwen_image_21.artifact import artifact_metadata,load_manifest,load_transformer
    from depth_test_models import case
    model,forward=case('qwen_image_21')
    root=tmp_path/'source';root.mkdir()
    config=port_for('qwen_image_21').config(model)
    save_file(model.state_dict(),str(root/'transformer.safetensors'),metadata=artifact_metadata('transformer',config))
    asset=root/'owned_asset.json';asset.write_text('{}')
    manifest=dict(model_type='qwen_image_21',format_version='1',transformer_config=config,
        components=dict(transformer='transformer.safetensors',text_encoder=asset.name,vae=asset.name,
                        processor=asset.name,text_encoder_config=asset.name))
    (root/'manifest.json').write_text(json.dumps(manifest))
    source=describe_source(root,'qwen_image_21')
    exact=load_exact(model,'qwen_image_21',source)
    student,plan=construct(exact,'qwen_image_21',dict(remove=[],insert=[dict(before=3,donor=2,count=1)]))
    result=publish(student,exact,source,plan,'added')
    target=load_manifest(result['model_path'])
    assert target.text_encoder==str(asset) and target.vae==str(asset)
    restored,_=load_transformer(target.transformer,target.transformer_config,torch.float32)
    assert restored._depth_conversion['target_count']==7
    for candidate in (student,restored):
        candidate.eval()
        # CPU reduction order can depend on safetensors storage alignment.
        for parameter in candidate.parameters():
            if parameter.device.type=='cpu' and (parameter.data_ptr()%64 or not parameter.is_contiguous()):
                parameter.data=parameter.detach().clone(memory_format=torch.contiguous_format)
    for key,value in student.state_dict().items():assert torch.equal(value,restored.state_dict()[key]),key
    from core.depth.examples import prediction
    with torch.no_grad():torch.testing.assert_close(prediction(forward(restored)),prediction(forward(student)),atol=0,rtol=0)

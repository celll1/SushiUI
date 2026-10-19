"""Native MOSS identity insertion, removal fitting and artifact restoration."""
from copy import deepcopy
import hashlib
from pathlib import Path
import pytest
import torch
from core.depth.conversion import construct
from core.depth.artifacts import describe_source,load_exact,publish
from core.depth.fitting import fit
from moss_image_training_public_test import package,topology
from core.models.moss_image.residual_unet import restore_topology
from core.models.moss_image.loader import load_components
from depth_conversion_test import options,native_call


@pytest.mark.parametrize('layout',['flat','residual','gated','hybrid'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_identity_insertion_matches_output_gradients_and_reindexes_blocks(tmp_path,layout,dtype):
    torch.manual_seed(311);model=package(tmp_path).to(dtype=dtype).eval()
    if layout!='flat':
        spec=topology(model,preserve=layout=='gated')
        if layout=='hybrid':
            from core.rewiring.hybrid_spec import default_hybrid_spec
            spec=default_hybrid_spec(spec,{'main':model.config.dim})
        restore_topology(model,spec)
    student,plan=construct(model,'moss_image',dict(remove=[],insert=[dict(before=4,donor=3,count=1)]))
    x=torch.randn(2,model.config.latent_channels,4,6).to(dtype);t=torch.tensor([200.,800.]);text=torch.randn(2,5,model.config.text_dim).to(dtype)
    expected=model(x,t,text).sample;actual=student(x,t,text).sample
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert [layer._joint_index for layer in student.layers]==list(range(5))
    actual.float().square().mean().backward()
    assert student.layers[4].proj['o'].weight.grad.abs().sum()>0
    for source,target in plan['parameter_map'].items():
        if target is not None:torch.testing.assert_close(dict(student.named_parameters())[target],dict(model.named_parameters())[source],rtol=0,atol=0)


@pytest.mark.parametrize('source_kind',['directory','full','sharded'])
def test_depth_save_restore_component_paths_and_full_updates(tmp_path,monkeypatch,source_kind):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_vae_swap_test import dataset
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    package(tmp_path);path=tmp_path/'base'
    if source_kind!='directory':
        owner=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'source'),device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=dict(seed=312,bundle_vae=True))
        with monkeypatch.context() as scoped:
            if source_kind=='sharded':scoped.setattr('core.models.common.quantized_export.DEFAULT_EXPORT_SHARD_BYTES',8192)
            path=owner.adapter.write_checkpoint(0,0,tmp_path/'source.safetensors')
    parts=load_components(path,torch_dtype=torch.float32);description=describe_source(path,'moss_image')
    exact=load_exact(parts['transformer'],'moss_image',description)
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in description['files']}
    student,plan=construct(exact,'moss_image',dict(remove=[],insert=[dict(before=4,donor=3,count=1)]))
    result=publish(student,exact,description,plan,'deeper.safetensors')
    restored=load_components(result['model_path'],torch_dtype=torch.float32)
    assert len(restored['transformer'].layers)==5
    assert restored['provenance']['depth_conversion']['target_count']==5
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(restored,model_id='depth',source_type='checkpoint',source=result['model_path'])
    images,_,_=manager.generate_txt2img(params(width=32,height=32,cfg_scale=1.,steps=2))
    assert images[0].size==(32,32)
    trainer=FullParameterTrainer(model_path=result['model_path'],output_dir=str(tmp_path/'learn'),device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=dict(seed=313,bundle_vae=True))
    trainer.train([dataset(tmp_path)],num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    trained=load_components(tmp_path/'learn'/'learn_step_000002.safetensors',torch_dtype=torch.float32)
    assert trained['provenance']['depth_conversion']['target_count']==5
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==value for p,value in hashes.items())


def test_native_removal_local_and_global_fit_matches_heldout_budget(tmp_path):
    torch.manual_seed(314);teacher=package(tmp_path).eval()
    student,plan=construct(teacher,'moss_image',dict(remove=[1],insert=[]))
    rows=[]
    for index in range(4):
        args=(torch.randn(1,teacher.config.latent_channels,4,4),torch.tensor([200.+150*index]),torch.randn(1,5,teacher.config.text_dim))
        with torch.no_grad():target=teacher(*args).sample.detach()
        rows.append(dict(args=args,kwargs={},target=target,prompt=index,fraction=index/3))
    settings=options(local_updates=2,global_updates=2,max_relative_rms=1.,global_scope='all',learning_rate=.0001)
    fit(teacher,student,plan,rows[:2],rows[2:],settings,native_call)
    assert plan['metrics']['after']['all']['relative_rms']<=1.
    assert plan['fitted_parameters']

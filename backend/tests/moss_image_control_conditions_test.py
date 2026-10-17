"""CPU condition pixels, RNG isolation, cache integrity and actual Control continuation."""
from types import SimpleNamespace
from pathlib import Path
import random
import numpy as np
from PIL import Image
import pytest
import torch
from core.models.moss_image import control_conditions as conditions
from core.training import controlnet_condition_generator as generators


def trainer(tmp_path, mode='on_the_fly', names=None):
    return SimpleNamespace(output_dir=tmp_path/'run', run_seed=17,
        condition_preprocessors=['canny'] if names is None else names, condition_cache_mode=mode)


def source(tmp_path):
    path=tmp_path/'source.png'
    image=np.zeros((32,48,3),dtype=np.uint8);image[7:24,12:35]=255
    Image.fromarray(image).save(path)
    return dict(image_path=str(path),width=32,height=32,reference_images=[])


def test_actual_canny_pixels_and_no_cuda(tmp_path):
    item=source(tmp_path); owner=trainer(tmp_path)
    Image.fromarray(np.repeat(np.repeat(np.array(Image.open(item['image_path'])),16,axis=0),16,axis=1)).save(item['image_path'])
    value=conditions.condition_tensor(owner,item,512,512,0)
    from core.training.image_preprocessing import flatten_to_rgb
    import controlnet_aux
    with Image.open(item['image_path']) as image:
        expected=controlnet_aux.CannyDetector()(flatten_to_rgb(image).resize((512,512),Image.Resampling.LANCZOS)).resize((512,512),Image.Resampling.LANCZOS)
    torch.testing.assert_close(value,torch.from_numpy(np.array(expected,dtype=np.float32)/255).permute(2,0,1)[None],atol=0,rtol=0)
    assert value.shape==(1,3,512,512) and value.max()>0 and not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['on_the_fly','pre_generate'])
def test_rng_isolation_selection_and_cached_equivalence(tmp_path,monkeypatch,mode):
    item=source(tmp_path); owner=trainer(tmp_path,mode,['canny','shuffle'])
    calls=[]
    def generate(self,path,width,height,preprocessor_type=None):
        calls.append(preprocessor_type)
        color=(int(random.random()*255),int(np.random.random()*255),int(torch.rand(())*255))
        return Image.new('RGB',(width,height),color)
    monkeypatch.setattr(generators.ControlNetConditionGenerator,'generate_condition',generate)
    random.seed(4);np.random.seed(6);torch.manual_seed(8)
    expected=(random.random(),np.random.random(),torch.rand(()))
    random.seed(4);np.random.seed(6);torch.manual_seed(8)
    first=conditions.condition_tensor(owner,item,32,32,3)
    second=conditions.condition_tensor(owner,item,32,32,3)
    actual=(random.random(),np.random.random(),torch.rand(()))
    assert expected[:2]==actual[:2];torch.testing.assert_close(expected[2],actual[2],atol=0,rtol=0)
    torch.testing.assert_close(first,second,atol=0,rtol=0)
    other=trainer(tmp_path,'on_the_fly',['canny','shuffle'])
    torch.testing.assert_close(first,conditions.condition_tensor(other,item,32,32,3),atol=0,rtol=0)
    assert len(calls)==(2 if mode=='pre_generate' else 3)
    assert conditions.provider(owner).recipe(item,32,32,3)!=conditions.provider(owner).recipe(item,32,32,4)


def test_paired_priority_missing_no_processor_and_error(tmp_path,monkeypatch):
    item=source(tmp_path);owner=trainer(tmp_path)
    def fail(*a,**k):raise AssertionError('must not generate')
    monkeypatch.setattr(generators.ControlNetConditionGenerator,'generate_condition',fail)
    item['reference_images']=[item['image_path']]
    assert conditions.condition_tensor(owner,item,32,32,0).shape==(1,3,32,32)
    item['reference_images']=[]
    assert conditions.condition_tensor(trainer(tmp_path,names=[]),item,32,32,0) is None
    with pytest.raises(AssertionError,match='must not generate'):conditions.condition_tensor(owner,item,32,32,0)
    item['reference_images']=['missing.png']
    with pytest.raises(FileNotFoundError):conditions.condition_tensor(owner,item,32,32,0)


def test_cache_source_size_version_binding_and_corruption(tmp_path):
    item=source(tmp_path);owner=trainer(tmp_path,'pre_generate')
    original=conditions.condition_tensor(owner,item,32,32,0)
    provider=conditions.provider(owner)
    conditions.condition_tensor(owner,item,48,32,0)
    provider.processor_version+='-changed'
    conditions.condition_tensor(owner,item,32,32,0)
    Image.new('RGB',(48,32),'white').save(item['image_path'])
    conditions.condition_tensor(owner,item,32,32,0)
    files=list(provider.cache.glob('*.png'));assert len(files)==4
    for path in files:Image.new('RGB',(32,32)).save(path)
    with pytest.raises(ValueError,match='Invalid MOSS condition cache'):conditions.condition_tensor(owner,item,32,32,0)


def test_pregenerate_deduplicates_and_cancels(tmp_path,monkeypatch):
    item=source(tmp_path);owner=trainer(tmp_path,'pre_generate');calls=[];progress=[]
    def generate(self,path,width,height,**kw):
        calls.append(path);return Image.new('RGB',(width,height),'white')
    monkeypatch.setattr(generators.ControlNetConditionGenerator,'generate_condition',generate)
    conditions.prepare_epoch(owner,[[(item,None),(item,None)]],0,lambda **kw:progress.append(kw))
    assert len(calls)==1 and progress[0]['phase']=='condition_cache'
    (owner.output_dir/'.stop_training').touch()
    conditions.prepare_epoch(owner,[[(item,None)]],1)
    assert len(calls)==1
    assert not list(conditions.provider(owner).cache.glob('*.tmp'))


@pytest.mark.parametrize('change',[dict(condition_preprocessors='canny'),dict(condition_preprocessors=[3]),dict(condition_preprocessors=['bad']),dict(condition_cache_mode='bad')])
def test_preload_refusals(change):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training({'controlnet_type':'lllite',**change},method='controlnet')


@pytest.mark.parametrize('mode',['on_the_fly','pre_generate'])
@pytest.mark.parametrize('parent',[False,True])
@pytest.mark.parametrize('mnt,gas,total,first',[(1,1,3,1),(2,4,8,2)])
def test_actual_generated_control_training_resume(tmp_path,monkeypatch,mode,parent,mnt,gas,total,first):
    from moss_image_control_training_test import owner,dataset,train
    from moss_image_loader_test import saved_components
    from api.arch_capabilities import TRAINING_UNSUPPORTED
    if parent:
        from moss_image_control_training_test import equip_unet
        equip_unet(tmp_path,parent=True)
    else:saved_components(tmp_path)
    data=dataset(tmp_path)
    for item in data.items:item['reference_images']=[]
    options=dict(condition_preprocessors=['canny'],condition_cache_mode=mode)
    training=dict(multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20)
    baseline=owner(tmp_path,tmp_path/'baseline',**options);train(baseline,data,total_steps=total,**training)
    import shutil
    destination=tmp_path/'resume';destination.mkdir()
    for path in baseline.output_dir.glob(f'*_step_{first:06d}*'):
        shutil.copy2(path,destination/path.name)
    resumed=owner(tmp_path,tmp_path/'resume','latest',**options);train(resumed,data,total_steps=total,resume='latest',**training)
    for key,value in baseline.controlnet.state_dict().items():
        torch.testing.assert_close(value,resumed.controlnet.state_dict()[key],atol=1e-6,rtol=1e-6)
    resumed._training_datasets=[data]
    image=resumed.generate_sample(prompt='cat',width=32,height=32,num_inference_steps=2,guidance_scale=1,seed=17)
    assert image.size==(32,32)
    with pytest.raises(ValueError,match='preprocessing recipe'):
        owner(tmp_path,tmp_path/'resume','latest',condition_preprocessors=['shuffle'])


def test_checkpoint_legacy_and_recipe(tmp_path):
    paired=trainer(tmp_path,names=[]);auto=trainer(tmp_path)
    conditions.validate_checkpoint(paired,{})
    with pytest.raises(ValueError):conditions.validate_checkpoint(auto,{})
    payload={'moss_condition_recipe':conditions.checkpoint_recipe(auto)}
    conditions.validate_checkpoint(auto,payload)
    with pytest.raises(ValueError):conditions.validate_checkpoint(paired,payload)

@pytest.mark.parametrize('mode',['on_the_fly','pre_generate'])
def test_public_auto_condition_create_edit_yaml(tmp_path,monkeypatch,mode):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'controlnet',extra_training_options={
        'condition_preprocessors':['canny','lineart_standard'],'condition_cache_mode':mode})


def test_rng_failure_and_atomic_cache_failure(tmp_path,monkeypatch):
    item=source(tmp_path);owner=trainer(tmp_path,'pre_generate')
    original=torch.get_rng_state().clone()
    def generate(*a,**kw):
        torch.rand(());raise RuntimeError('processor failure')
    monkeypatch.setattr(generators.ControlNetConditionGenerator,'generate_condition',generate)
    with pytest.raises(RuntimeError,match='processor failure'):conditions.condition_tensor(owner,item,32,32,0)
    assert torch.equal(original,torch.get_rng_state())
    monkeypatch.setattr(generators.ControlNetConditionGenerator,'generate_condition',lambda self,*a,**kw:Image.new('RGB',(32,32)))
    monkeypatch.setattr(Image.Image,'save',lambda *a,**kw:(_ for _ in ()).throw(OSError('cache failure')))
    with pytest.raises(OSError,match='cache failure'):conditions.condition_tensor(owner,item,32,32,0)
    assert not list(conditions.provider(owner).cache.iterdir())

def test_condition_cache_progress_preserves_optimizer_step():
    from core.training.train_runner import _apply_training_progress
    run=SimpleNamespace(current_step=9,loss=.2,learning_rate=.001,progress=40)
    _apply_training_progress(run,'condition_cache',2,4,epoch=3)
    assert run.phase_progress==50 and run.phase_detail=='Generating condition images: 2/4 items'
    assert run.current_step==9 and run.progress==40 and run.loss==.2

def test_checkpoint_recipe_allows_equivalent_cache_mode(tmp_path):
    first=trainer(tmp_path,'on_the_fly')
    saved={'moss_condition_recipe':conditions.checkpoint_recipe(first)}
    conditions.validate_checkpoint(trainer(tmp_path,'pre_generate'),saved)

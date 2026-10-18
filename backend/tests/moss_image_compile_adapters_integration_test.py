"""Actual compiled adapter/Control training, merge and exact continuation."""
import pytest
import torch
from moss_image_compile_test import backend
from core.models.moss_image.training_compile import configure
from moss_image_compile_adapters_test import compile_owner

PAIRS=[('lora',False),('loha',False),('lokr',False),('lora',True)]


def collect_class(monkeypatch,module,name):
    original=getattr(module,name);owners=[]
    def create(*args,**kwargs):
        kwargs['train_config']=dict(kwargs.get('train_config') or {},torch_compile='default',torch_compile_dynamic=False)
        result=original(*args,**kwargs);owners.append(result);return result
    monkeypatch.setattr(module,name,create)
    return owners


def ready(owners,graphs):
    assert owners and graphs
    for trainer in owners:
        report=trainer.transformer._moss_compile_report
        assert report['recipe']['mode']=='default'
        assert all(item['status']=='executed' for item in report['blocks'].values())
        assert not any('_orig_mod' in key for key in trainer.transformer.state_dict())
        assert trainer.arch.training_runtime_recipe(trainer)['block_compile']==report['recipe']
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('algorithm,decompose,packed',[
 ('lora',False,False),('loha',False,False),('lokr',False,False),('lora',True,False),
 ('lora',False,True),('loha',False,True),('lokr',False,True)])
def test_actual_adapter_update_export_generation(tmp_path,monkeypatch,algorithm,decompose,packed):
    import moss_image_adapter_test as existing
    graphs,calls=backend(monkeypatch);original=existing.MossImageLoRAAdapter;models=[]
    def create(trainer,*args,**kwargs):
        result=original(trainer,*args,**kwargs);setup=result.setup_trainable_parameters
        def install(layers):
            groups=setup(layers);configure(compile_owner(trainer.transformer));models.append(trainer.transformer);return groups
        result.setup_trainable_parameters=install;return result
    monkeypatch.setattr(existing,'MossImageLoRAAdapter',create)
    existing.test_shared_adapter_update_save_generation_restore(tmp_path,packed,True,algorithm=algorithm,decompose=decompose)
    assert graphs and models
    assert all(entry['status']=='executed' for model in models for entry in model._moss_compile_report['blocks'].values())


@pytest.mark.parametrize('algorithm,decompose',PAIRS)
@pytest.mark.parametrize('parent',[False,True])
def test_actual_lora_pending_optimizer_resume(tmp_path,monkeypatch,algorithm,decompose,parent):
    import moss_image_trainer_test as existing
    graphs,calls=backend(monkeypatch);owners=collect_class(monkeypatch,existing,'LoRATrainer')
    existing.test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'lora',2,4,8,2,
        parent=parent,algorithm=algorithm,decompose=decompose)
    ready(owners,graphs)


@pytest.mark.parametrize('algorithm,decompose',PAIRS)
@pytest.mark.parametrize('joint',[False,True])
def test_actual_qwen_adapter_pending_optimizer_resume(tmp_path,monkeypatch,algorithm,decompose,joint):
    import moss_image_text_training_test as existing
    graphs,calls=backend(monkeypatch);owners=collect_class(monkeypatch,existing,'LoRATrainer')
    existing.test_qwen_adapter_weights_and_optimizer_resume_exactly(tmp_path,joint,2,4,8,2,algorithm,decompose)
    ready(owners,graphs)


@pytest.mark.parametrize('role',['dit','bridge','text','joint'])
@pytest.mark.parametrize('packed',[False,True])
def test_actual_relora_pending_postmerge_resume(tmp_path,monkeypatch,role,packed):
    import moss_image_relora_accumulation_test as existing
    graphs,calls=backend(monkeypatch);original=existing.owner;owners=[]
    def owner(*args,**kwargs):
        result=original(*args,**kwargs);owners.append(result);return result
    monkeypatch.setattr(existing,'owner',owner)
    if packed:
        from moss_image_relora_materialization_test import source
        monkeypatch.setattr(existing,'saved_components',source)
    existing.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,role,2,3,4,
        extra=dict(torch_compile='default',torch_compile_dynamic=False,full_finetune_dequantize_int8_base=packed))
    ready(owners,graphs)
    assert all(value.merge_count>0 for value in owners)


@pytest.mark.parametrize('profile',['native','gated','parent'])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,4,1),(2,4,8,2)])
def test_actual_control_updates_pending_resume_and_preview(tmp_path,monkeypatch,profile,mnt,gas,total,step):
    import moss_image_control_training_test as existing
    graphs,calls=backend(monkeypatch);owners=collect_class(monkeypatch,existing,'ControlNetTrainer')
    existing.test_control_shared_dataset_and_continuation(tmp_path,monkeypatch,mnt,gas,total,step,
        unet=profile!='native',parent=profile=='parent')
    ready(owners,graphs)


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_public_adapter_compile_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        extra_training_options=dict(torch_compile='default',torch_compile_dynamic=True))

"""Public online-concept options and matching continuation proofs."""
from copy import deepcopy
import pytest
from core.models.moss_image import online_crop,online_concept
from moss_image_online_concept_test import unit
from moss_image_concept_training_test import concept


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_combined_options_create_edit_yaml_and_preflight(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight as public
    from moss_image_crop_augmentation_test import OPTIONS
    from api.param_defaults import TRAINING_DEFAULTS as D
    options=dict(OPTIONS,concept_batch_order=dict(D['concept_batch_order'],**concept(True)),danbooru_aug_enable=True,
        danbooru_aug_queries='cat',danbooru_aug_injection_interval=2,
        latent_encoding_mode='onthefly_gpu',text_encoding_mode='onthefly_gpu',
        res_curriculum_enable=True,res_curriculum_warmup_steps=9,res_curriculum_warmup_scale=.5)
    if method=='controlnet':options['conditioning_mode']='outpaint'
    public(tmp_path,monkeypatch,method,extra_training_options=options)


@pytest.mark.parametrize('damage',['training_state','optimizer_reference','policy','seed','count'])
def test_checkpoint_proofs_refuse_before_continuation(tmp_path,damage):
    trainer,items,datasets,config,base=unit(tmp_path)
    online_concept.prepare(trainer,items,base,datasets,0,1,config)
    snapshot=deepcopy(online_crop.snapshot(trainer,2))
    state=dict(global_step=2,moss_online_plan=deepcopy(trainer._moss_online_ref),
        concept_batch_plan=deepcopy(trainer._moss_online_ref['concept']['state']))
    if damage=='training_state':state['concept_batch_plan']['seed']+=1
    elif damage=='optimizer_reference':snapshot['epoch_plan']['concept']['state']['seed']+=1
    elif damage=='policy':trainer.config['concept_batch_order']=dict(concept(),batch_multiplier=3)
    else:
        value=online_crop._read(trainer,trainer._moss_online_ref,0)
        if damage=='seed':value['concept']['state']['seed']=True
        else:value['concept']['state']['batch_count']=-1
        payload=online_crop.encoded(value);sha=online_crop.digest(payload);name=f'epoch-000000-{sha}.json'
        (online_crop.root(trainer)/name).write_bytes(payload)
        snapshot['epoch_plan'].update(file=name,sha256=sha)
    with pytest.raises(ValueError):
        online_crop.queue(trainer,snapshot)
        online_crop.validate_training_state(trainer,state)

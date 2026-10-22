"""A never-trained frozen refiner has no optimizer policy history to preserve."""
import pytest
from moss_image_refiner_mode_transition_test import sources,train,source_records
from moss_image_refiner_mode_transition_test import test_mode_and_topology_width_switch_keeps_active_parked_state_and_replay as workflow
from moss_image_unet_partition_test import training_owner


@pytest.mark.parametrize('sources',[(False,'adafactor'),(True,'adafactor')],indirect=True,ids=['native','external'])
@pytest.mark.parametrize('current',['joint','refiner_only'])
@pytest.mark.parametrize('width',[4,8])
def test_first_activation_of_unowned_refiner_survives_geometry_change(tmp_path,monkeypatch,sources,current,width):
    root,base,items,paths,recipe=sources
    before=training_owner(root,tmp_path/'virgin'/'run','full',model_path=paths['joint'],
        extra=dict(recipe,latent_refiner_training_mode='base_only'))
    train(before,items)
    checkpoint=before.output_dir/'run_step_000002.safetensors'
    branch=[state for name,state in source_records(checkpoint.with_name('run_step_000002_optimizer.pt')).items() if 'latent_detail_refiner.' in name]
    assert branch and all(state is None for state in branch)
    workflow(tmp_path/'activation',monkeypatch,(root,base,items,{'base_only':checkpoint},recipe),'base_only',current,width)

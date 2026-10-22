"""Actual CPU ConvRot export must consume Schedule-Free evaluation x."""
from pathlib import Path
import json
import pytest
import torch
from core.models.moss_image import schedule_free as sf
from core.models.moss_image import schedule_free_export as evaluation
from moss_image_schedule_free_test import optimizer


def test_int8_export_uses_evaluation_x_and_retains_training_y(tmp_path,monkeypatch):
    from moss_image_training_export_test import checkpoint,digest_tree
    from core.training.moss_full_export import export_moss_full_checkpoint
    from core.models.common.single_file_format import read_state_dict,read_metadata
    from core.models.moss_image.loader import load_components
    original,trainer=checkpoint(tmp_path)
    groups=trainer.optimizer.param_groups
    trainer.optimizer=optimizer(monkeypatch,groups)
    trainer.optimizer_schedule_free=True
    trainer.config.update(optimizer='adamw8bit_ringbuffer',optimizer_schedule_free=True)
    sf.initialize(trainer)
    for group in trainer.optimizer.param_groups:group['lr']=.01
    for _ in range(3):
        for group in trainer.optimizer.param_groups:
            for p in group['params']:p.grad=torch.ones_like(p)
        trainer.optimizer.step()
    trainer.save_checkpoint(3,0)
    source=next(p for p in trainer.output_dir.glob('run_step_000003.safetensors*') if p.name.endswith(('.safetensors','.index.json')))
    floating=evaluation.evaluation_entry(source)
    training,_=read_state_dict(str(source));expected,_=read_state_dict(str(floating))
    before=digest_tree(trainer.output_dir)
    target=export_moss_full_checkpoint(source,trainer.output_dir)
    converted,_=read_state_dict(str(target))
    witnesses=[key for key in expected if key in converted and expected[key].dtype==converted[key].dtype
        and expected[key].is_floating_point() and not torch.equal(training[key],expected[key])]
    assert witnesses,'must test an updated tensor copied without quantization'
    for key in witnesses:assert torch.equal(converted[key],expected[key]),key
    assert evaluation.read_record(read_metadata(str(target)))['weight_mode']=='evaluation_x'
    assert all(digest_tree(trainer.output_dir)[key]==value for key,value in before.items())
    loaded=load_components(target,torch_dtype=torch.float32)
    assert loaded['provenance']['schedule_free']['weight_mode']=='evaluation_x'
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(loaded,model_id='sf-evaluation-int8',source_type='safetensors',source=str(target))
    request=params(steps=2,cfg_scale=1.)
    assert manager.generate_txt2img(request)[0]
    assert request['moss_image_actual']['provenance']['schedule_free']['weight_mode']=='evaluation_x'
    manifest=floating.parent/'evaluation.json';manifest.unlink()
    with pytest.raises(ValueError,match='complete evaluation-x'):
        export_moss_full_checkpoint(source,trainer.output_dir,overwrite=True)
    assert not torch.cuda.is_initialized()

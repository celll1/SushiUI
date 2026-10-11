"""CPU-only external fixtures for the real DB-backed train_runner entrypoint."""
from pathlib import Path
import sys
import os
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]
import torch
torch.set_num_threads(1)
torch.cuda.is_available=lambda:False
torch.cuda.get_device_capability=lambda *a,**k:(8,9)
torch.cuda._lazy_init=lambda *a,**k:None
torch._C._cuda_init=lambda *a,**k:None
from iris_3b_full_trainer_test import Encoder
from core.models.iris_3b import text_encoder
if os.environ.get("IRIS_WORKER_REAL_TEXT_ENCODER")!="1":
    text_encoder.IrisTextEncoder=lambda cfg,**kwargs:Encoder(cfg)
from core.training import train_runner
factory=train_runner.create_controlnet_trainer
created=[]
reference_states=[]
def cpu_factory(**kwargs):
    trainer=factory(**(kwargs|dict(device="cpu")))
    created.append((trainer,{name:value.detach().clone() for name,value in trainer.transformer.state_dict().items()}))
    if os.environ.get('IRIS_WORKER_REFERENCE')=='1':
        vision=trainer.iris_3b_encoder.vision
        snapshot={name:value.detach().clone() for name,value in vision.state_dict().items()}
        calls=[]
        vision.register_forward_hook(lambda *args:calls.append(True))
        reference_states.append((vision,snapshot,calls))
    return trainer
train_runner.create_controlnet_trainer=cpu_factory
reference_training_calls=[]
if os.environ.get('IRIS_WORKER_REFERENCE')=='1':
    from core.training.ops import iris_3b_ops
    original_encode=iris_3b_ops.encode_prompts
    def encode_training_references(trainer,prompts,**kwargs):
        rows=kwargs.get('reference_image_paths') or []
        if any(rows):
            assert trainer._iris_reference_enabled is True
            reference_training_calls.append([[str(path) for path in row or []] for row in rows])
        return original_encode(trainer,prompts,**kwargs)
    iris_3b_ops.encode_prompts=encode_training_references
training_pixels=[]
if os.environ.get('IRIS_WORKER_OPTIONS')=='1':
    from core.training.ops import iris_3b_ops
    original_step=iris_3b_ops.train_step
    def tracked_step(trainer,ctx):
        training_pixels.append(round(float(ctx.latents[0,0,0,0].detach().cpu()+1)*127.5))
        return original_step(trainer,ctx)
    iris_3b_ops.train_step=tracked_step
stop_step=int(os.environ.get("IRIS_WORKER_STOP_AFTER_STEP","0"))
pause_step=int(os.environ.get("IRIS_WORKER_PAUSE_AFTER_STEP","0"))
if stop_step or pause_step:
    original_callback=train_runner.make_training_progress_callback
    def callback(reporter,trainer):
        publish=original_callback(reporter,trainer)
        def progress(phase,step,total,*args,**kwargs):
            result=publish(phase,step,total,*args,**kwargs)
            if phase=="training" and stop_step and step>=stop_step:
                (trainer.output_dir/".stop_training").touch()
            if phase=="training" and pause_step and step>=pause_step:
                import time
                (trainer.output_dir/".worker_step_ready").touch()
                deadline=time.monotonic()+90
                while not (trainer.output_dir/".stop_training").exists():
                    if time.monotonic()>deadline:raise RuntimeError("Public stop fixture timed out")
                    time.sleep(0.02)
            return result
        return progress
    train_runner.make_training_progress_callback=callback
try:train_runner.main()
finally:
    for trainer,before in created:
        for name,value in before.items():assert torch.equal(value,trainer.transformer.state_dict()[name]),name
        assert all(not parameter.requires_grad and parameter.grad is None for parameter in trainer.transformer.parameters())
    if os.environ.get('IRIS_WORKER_OPTIONS')=='1':
        import json
        for trainer,_ in created:
            tracker=trainer._param_tracker
            assert tracker is not None
            receipt=dict(pixels=training_pixels,tracking_interval=tracker.interval,tracking_components=list(tracker.components))
            (trainer.output_dir/'worker_option_receipt.json').write_text(json.dumps(receipt),encoding='utf-8')
    expected_references=os.environ.get('IRIS_WORKER_REFERENCE_EXPECTED','1')=='1'
    if reference_states:
        names={Path(p).name for batch in reference_training_calls for row in batch for p in row}
        if expected_references:
            assert reference_training_calls,'Real worker did not train with dataset references'
            assert names=={'reference_0.png','reference_1.png'}
        else:
            assert not reference_training_calls,'Normal-only suffix unexpectedly encoded dataset references'
    for vision,before,calls in reference_states:
        if expected_references:assert calls,'Real worker never encoded reference images'
        assert all(not p.requires_grad and p.grad is None for p in vision.parameters())
        for name,value in before.items():assert torch.equal(value,vision.state_dict()[name]),name
    assert not torch.cuda.is_initialized()

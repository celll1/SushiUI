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
def cpu_factory(**kwargs):
    trainer=factory(**(kwargs|dict(device="cpu")))
    created.append((trainer,{name:value.detach().clone() for name,value in trainer.transformer.state_dict().items()}))
    return trainer
train_runner.create_controlnet_trainer=cpu_factory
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
    assert not torch.cuda.is_initialized()

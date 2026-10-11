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
method=os.environ.get('IRIS_WORKER_METHOD','controlnet')
if method=='controlnet':
    factory=train_runner.create_controlnet_trainer
else:
    import importlib
    module_name,class_name={
        'full_finetune':('full_parameter_trainer','FullParameterTrainer'),
        'lora':('lora_trainer','LoRATrainer'),
        'relora':('relora_trainer','ReLoRATrainer'),
    }[method]
    trainer_module=importlib.import_module('core.training.'+module_name)
    factory=getattr(trainer_module,class_name)
created=[]
reference_states=[]
decoder_states=[]
def cpu_factory(**kwargs):
    trainer=factory(**(kwargs|dict(device="cpu")))
    if os.environ.get('IRIS_WORKER_TRANSFORM')=='crop':
        encode=trainer.encode_image
        def transformed(image,**params):
            crop_windows.append(params.get('crop_box'))
            value=encode(image,**params)
            if params.get('crop_box'):
                import numpy as np
                from PIL import Image
                cx,cy,cw,ch=params['crop_box']
                expected=image.convert('RGB').crop((cx,cy,cx+cw,cy+ch)).resize((params['target_width'],params['target_height']),Image.Resampling.LANCZOS)
                pixels=torch.from_numpy(np.asarray(expected).copy().astype(np.float32)/255).permute(2,0,1).unsqueeze(0)*2-1
                torch.testing.assert_close(value,pixels,rtol=0,atol=2e-7)
            return value
        trainer.encode_image=transformed
    if os.environ.get('IRIS_WORKER_ROUTING')=='1':
        decoder=trainer.iris_3b_encoder.decoder
        decoder_states.append((decoder,{name:value.detach().clone() for name,value in decoder.state_dict().items()}))
    selected_source = os.environ.get('IRIS_WORKER_VISION_SOURCE')
    if selected_source:
        from safetensors.torch import load_file
        encoder = trainer.iris_3b_encoder
        assert encoder._iris_training_vision_source == str(Path(selected_source).resolve())
        weights = load_file(str(Path(selected_source)/'model.safetensors'))
        complete_full = method == 'full_finetune' and os.environ.get('IRIS_WORKER_SOURCE_TAMPER') == '1'
        if (os.environ.get('IRIS_WORKER_DENSE_VISION') == '1' or complete_full) and os.environ.get('IRIS_WORKER_FIRST_START') != '1':
            step=int(os.environ['IRIS_WORKER_RESUME_STEP'])
            expected=load_file(str(trainer.output_dir/f'{trainer.run_name}_step_{step:06d}.safetensors'))
            for name,value in encoder.vision.state_dict().items():
                assert torch.equal(value,expected['vision_encoder.'+name]),name
        else:
            for name, value in encoder.vision.state_dict().items():
                assert torch.equal(value, weights['model.visual.'+name]), name
        if os.environ.get('IRIS_WORKER_FIRST_START') == '1':
            original = load_file(str(Path(encoder.cfg.pretrained)/'model.safetensors'))
            value = encoder.decoder.embed_tokens.weight.detach()
            assert torch.equal(value, original['model.language_model.embed_tokens.weight'])
            assert not torch.equal(value, weights['model.language_model.embed_tokens.weight'])
    created.append((trainer,{name:value.detach().clone() for name,value in trainer.transformer.state_dict().items()}))
    if os.environ.get('IRIS_WORKER_REFERENCE')=='1':
        vision=trainer.iris_3b_encoder.vision
        snapshot={name:value.detach().clone() for name,value in vision.state_dict().items()}
        calls=[]
        vision.register_forward_hook(lambda *args:calls.append(True))
        reference_states.append((vision,snapshot,calls))
    return trainer
if method=='controlnet':
    train_runner.create_controlnet_trainer=cpu_factory
else:
    setattr(trainer_module,class_name,cpu_factory)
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
training_shapes=[]
training_phases=[]
crop_windows=[]
vision_step_start=[]
if os.environ.get('IRIS_WORKER_OPTIONS')=='1':
    from core.training.ops import iris_3b_ops
    original_step=iris_3b_ops.train_step
    def tracked_step(trainer,ctx):
        if os.environ.get('IRIS_WORKER_DENSE_VISION') == '1' and not vision_step_start:
            vision_step_start.append({name:value.detach().clone() for name,value in trainer.iris_3b_vision.state_dict().items()})
        training_pixels.append(round(float(ctx.latents[0,0,0,0].detach().cpu()+1)*127.5))
        if os.environ.get('IRIS_WORKER_TRANSFORM'):
            training_shapes.append(list(ctx.latents.shape))
            training_phases.append(getattr(trainer,'_rc_current_phase',None))
            condition=ctx.condition_images
            assert ctx.use_condition_images and condition.shape==(ctx.latents.shape[0],4,*ctx.latents.shape[-2:])
            mask=condition[:,3:4]
            assert bool((mask>=0).all() and (mask<=1).all())
            torch.testing.assert_close(condition[:,:3],(ctx.latents+1)/2*mask+.5*(1-mask),rtol=0,atol=2e-7)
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
    expected_refusal = os.environ.get('IRIS_WORKER_SOURCE_TAMPER') == '1' and method != 'full_finetune' and sys.exc_info()[0] is not None
    if not expected_refusal:
        for trainer,before in created:
            if method=='controlnet':
                for name,value in before.items():assert torch.equal(value,trainer.transformer.state_dict()[name]),name
                assert all(not parameter.requires_grad and parameter.grad is None for parameter in trainer.transformer.parameters())
            else:
                changed=any(not torch.equal(value,trainer.transformer.state_dict()[name]) for name,value in before.items())
                assert changed is bool(trainer.train_unet)
                if not trainer.train_unet:
                    assert all(not p.requires_grad and p.grad is None for p in trainer.transformer.parameters())
        if os.environ.get('IRIS_WORKER_OPTIONS')=='1':
            import json
            for trainer,_ in created:
                tracker=trainer._param_tracker
                assert tracker is not None
                receipt=dict(pixels=training_pixels,tracking_interval=tracker.interval,tracking_components=list(tracker.components),shapes=training_shapes,phases=training_phases,crop_windows=crop_windows)
                if decoder_states:
                    decoder,baseline=decoder_states[0]
                    unchanged=all(torch.equal(value,decoder.state_dict()[name]) for name,value in baseline.items())
                    expected=os.environ.get('IRIS_WORKER_REFERENCE_EXPECTED','1')=='1'
                    assert unchanged is expected
                    from core.models.iris_3b.training_references import routing_enabled
                    receipt.update(routing=routing_enabled(trainer),decoder_unchanged=unchanged)
                if os.environ.get('IRIS_WORKER_VISION_SOURCE'):
                    receipt['vision_source'] = trainer.iris_3b_encoder._iris_training_vision_source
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
            if os.environ.get('IRIS_WORKER_DENSE_VISION') == '1':
                assert all(p.requires_grad for p in vision.parameters())
                assert vision_step_start
                changed=any(not torch.equal(value,vision.state_dict()[name]) for name,value in vision_step_start[0].items())
                assert changed is expected_references
            else:
                assert all(not p.requires_grad and p.grad is None for p in vision.parameters())
                for name,value in before.items():assert torch.equal(value,vision.state_dict()[name]),name
    assert not torch.cuda.is_initialized()

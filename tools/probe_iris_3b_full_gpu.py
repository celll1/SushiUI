"""Bounded official-weight Iris full-parameter updates and named optimizer continuation."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from probe_iris_3b_gpu import owner_state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--image',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'backend'))
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    before=owner_state()
    import torch
    import api.routes
    from PIL import Image
    from core.training.full_parameter_trainer import FullParameterTrainer
    output=Path(args.output).resolve()
    if output.exists():raise ValueError('Use a fresh probe output directory')
    output.mkdir(parents=True)
    source=Path(args.image).resolve()
    with Image.open(source) as image:
        image.convert('RGB').save(output/'input.png')
        width,height=image.size
    data=SimpleNamespace(unique_id='iris-official-full-gpu',dataset_root=output,
        items=[dict(image_path=str(output/'input.png'),caption='a red fox sleeping in fresh snow, golden hour',width=width,height=height)],
        reload_for_epoch=lambda **kwargs:None)
    config=dict(seed=17,text_encoding_mode='pre_encoded_cache',gradient_checkpointing=True,
        text_encoder_path='M:/model/iris-3b/text_encoder',cfg_uncond_drop_rate=0.)
    options=dict(model_path=args.checkpoint,output_dir=str(output/'run'),run_name='iris_full_gpu',device='cuda',
        weight_dtype='bf16',training_dtype='bf16',vae_dtype='bf16',mixed_precision=True,
        output_dtype='bf16',attention_backend='native',
        learning_rate=1e-4,train_config=config)
    records=[]
    def progress(**event):
        owner_state()
        if event.get('phase')=='training':
            if not math.isfinite(float(event['loss'])):raise RuntimeError('Nonfinite loss')
            records.append(dict(event))
            print(json.dumps(event),flush=True)
    def run(owner,total):
        if owner.weight_dtype!=torch.bfloat16 or owner.training_dtype!=torch.bfloat16 or not owner.mixed_precision:
            raise RuntimeError('Precision contract differs')
        if not all(p.requires_grad and p.dtype==torch.bfloat16 for p in owner.transformer.parameters()):
            raise RuntimeError('All full-model parameters must be trainable BF16')
        owner.train([data],num_epochs=total,total_steps=total,batch_size=1,
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
            base_resolutions=[512],text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu',
            optimizer_type='adamw',lr_scheduler_type='constant',progress_callback=progress,
            max_step_saves_to_keep=3,max_optimizer_saves_to_keep=3)
    def parameter_hashes(owner):
        result={}
        for name,tensor in owner.transformer.named_parameters():
            value=tensor.detach().cpu().contiguous()
            if not torch.isfinite(value).all():raise RuntimeError('Nonfinite model parameter')
            result[name]=hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        return result
    def release(owner):
        owner.cleanup()
        owner.transformer.to('cpu');owner.text_encoder.to('cpu')
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    owner=FullParameterTrainer(**options)
    try:
        initial=parameter_hashes(owner)
        run(owner,2)
        saved=parameter_hashes(owner)
        changed=sum(saved[k]!=initial[k] for k in initial)
        if not changed:raise RuntimeError('No model tensors updated')
        checkpoint=owner.output_dir/'iris_full_gpu_step_000002.safetensors'
        if not checkpoint.is_file():raise RuntimeError('Missing checkpoint')
    finally:release(owner)
    del owner
    gc.collect();torch.cuda.empty_cache()
    owner_state()
    resumed=FullParameterTrainer(**options,resume_from_checkpoint=str(checkpoint))
    loaded=[]
    try:
        if parameter_hashes(resumed)!=saved:raise RuntimeError('Full-model restoration differs')
        original=resumed.load_optimizer_state
        def restore(step):
            success=original(step)
            if not success or getattr(resumed,'_optimizer_state_partially_fresh',False):
                raise RuntimeError('Optimizer restoration incomplete')
            payload=torch.load(checkpoint.with_name('iris_full_gpu_step_000002_optimizer.pt'),map_location='cpu',weights_only=False)
            names=resumed._build_ema_param_name_map()
            expected={name:payload['state'].get(index,{}) for group,group_names in zip(payload['param_groups'],payload['_sushi_param_names'])
                for index,name in zip(group['params'],group_names)}
            checked=0
            for parameter,state in resumed.optimizer.state.items():
                entry=expected[names[id(parameter)]]
                if not entry:raise RuntimeError('Missing named saved optimizer entry')
                for key,value in state.items():
                    other=entry[key]
                    if isinstance(value,torch.Tensor):torch.testing.assert_close(value.cpu(),other,rtol=0,atol=0)
                    elif value!=other:raise RuntimeError('Optimizer scalar differs')
                if float(state['step'])!=2:raise RuntimeError('Unexpected restored optimizer counter')
                checked+=1
            if checked!=len(payload['state']):raise RuntimeError('Named state coverage differs')
            loaded.append(dict(success=success,entries=checked,counter=2))
            return success
        resumed.load_optimizer_state=restore
        run(resumed,3)
        final=parameter_hashes(resumed)
        if final==saved:raise RuntimeError('Resumed model did not update')
        counters=sorted(set(float(s['step']) for s in resumed.optimizer.state.values()))
        if counters!=[3.]:raise RuntimeError('Resumed optimizer counters differ')
        if len(loaded)!=1:raise RuntimeError('Resume loader not called exactly once')
        if [event['step'] for event in records]!=[1,2,3]:raise RuntimeError('Training progress did not continue from step two')
        result=dict(scope='official floating base + real local Qwen encoder, standalone shared trainer; no live API/UI or quality acceptance',
            implementation=os.environ.get('IRIS_PROBE_COMMIT'),checkpoint=str(Path(args.checkpoint).resolve()),
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),config=config,trainer_options=options,
            resolution=512,updates=3,first_updates=2,resume_step=2,changed_parameter_tensors_after_two_updates=changed,
            model_parameter_tensors=len(saved),trainable_parameters=sum(p.numel() for p in resumed.transformer.parameters()),optimizer_restoration=loaded,final_optimizer_counters=counters,
            progress=records,seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),torch=torch.__version__,cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(),owner_before=before,owner_after=owner_state())
        final_path=resumed.output_dir/'iris_full_gpu_step_000003.safetensors'
        result['model_path']=str(final_path)
        result['model_sha256']=hashlib.sha256(final_path.read_bytes()).hexdigest()
    finally:release(resumed)
    resumed.load_optimizer_state=original
    del original
    del resumed
    gc.collect();torch.cuda.empty_cache()
    result['allocated_after_cleanup_bytes']=torch.cuda.memory_allocated()
    result['reserved_after_cleanup_bytes']=torch.cuda.memory_reserved()
    (output/'receipt.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()

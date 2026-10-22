"""Bounded official-weight Iris LoRA updates and named optimizer continuation."""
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
    parser.add_argument('--optimizer',choices=['adamw','adamw8bit'],default='adamw')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'backend'))
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    before=owner_state()
    import torch
    import api.routes
    from PIL import Image
    from core.training.lora_trainer import LoRATrainer
    output=Path(args.output).resolve()
    if output.exists():raise ValueError('Use a fresh probe output directory')
    output.mkdir(parents=True)
    source=Path(args.image).resolve()
    with Image.open(source) as image:
        image.convert('RGB').save(output/'input.png')
        width,height=image.size
    data=SimpleNamespace(unique_id='iris-official-lora-gpu',dataset_root=output,
        items=[dict(image_path=str(output/'input.png'),caption='a red fox sleeping in fresh snow, golden hour',width=width,height=height)],
        reload_for_epoch=lambda **kwargs:None)
    config=dict(seed=17,text_encoding_mode='pre_encoded_cache',gradient_checkpointing=True,
        text_encoder_path='M:/model/iris-3b/text_encoder',cfg_uncond_drop_rate=0.)
    options=dict(model_path=args.checkpoint,output_dir=str(output/'run'),run_name='iris_lora_gpu',device='cuda',
        weight_dtype='bf16',training_dtype='bf16',vae_dtype='bf16',mixed_precision=True,
        output_dtype='fp32',attention_backend='native',lora_rank=8,lora_alpha=8,lora_dtype='fp32',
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
        if any(p.dtype!=torch.float32 for layer in owner.lora_layers.values() for p in layer.parameters() if p.requires_grad):
            raise RuntimeError('LoRA masters must be FP32')
        owner.train([data],num_epochs=total,total_steps=total,batch_size=1,
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
            base_resolutions=[512],text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu',
            optimizer_type=args.optimizer,lr_scheduler_type='constant',progress_callback=progress,
            max_step_saves_to_keep=3,max_optimizer_saves_to_keep=3)
    def optimizer_contract(owner):
        module=type(owner.optimizer).__module__
        if args.optimizer=='adamw8bit' and not module.startswith('bitsandbytes.'):
            raise RuntimeError('8-bit optimizer silently fell back')
        dtypes={}
        for state in owner.optimizer.state.values():
            for value in state.values():
                if isinstance(value,torch.Tensor):
                    key=str(value.dtype)
                    dtypes[key]=dtypes.get(key,0)+1
        if args.optimizer=='adamw8bit' and not dtypes.get('torch.uint8'):
            raise RuntimeError('No actual 8-bit optimizer state')
        return dict(requested=args.optimizer,module=module,name=type(owner.optimizer).__name__,
                    state_tensor_dtypes=dtypes)
    def branch_hashes(owner):
        result={}
        for name,layer in owner.lora_layers.items():
            for key,tensor in layer.branch_tensors().items():
                value=tensor.detach().float().cpu().contiguous()
                if not torch.isfinite(value).all():raise RuntimeError('Nonfinite adapter tensor')
                result[name+'.'+key]=hashlib.sha256(value.numpy().tobytes()).hexdigest()
        return result
    def release(owner):
        owner.cleanup()
        owner.transformer.to('cpu');owner.text_encoder.to('cpu')
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    owner=LoRATrainer(**options)
    try:
        initial=branch_hashes(owner)
        run(owner,2)
        saved=branch_hashes(owner)
        first_optimizer=optimizer_contract(owner)
        changed=sum(saved[k]!=initial[k] for k in initial)
        if not changed:raise RuntimeError('No adapter tensors updated')
        checkpoint=owner.output_dir/'iris_lora_gpu_step_000002.safetensors'
        if not checkpoint.is_file():raise RuntimeError('Missing checkpoint')
    finally:release(owner)
    del owner
    gc.collect();torch.cuda.empty_cache()
    owner_state()
    resumed=LoRATrainer(**options,resume_from_checkpoint=str(checkpoint))
    loaded=[]
    try:
        if branch_hashes(resumed)!=saved:raise RuntimeError('Adapter restoration differs')
        original=resumed.load_optimizer_state
        def restore(step):
            success=original(step)
            if not success or getattr(resumed,'_optimizer_state_partially_fresh',False):
                raise RuntimeError('Optimizer restoration incomplete')
            payload=torch.load(checkpoint.with_name('iris_lora_gpu_step_000002_optimizer.pt'),map_location='cpu',weights_only=False)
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
        final=branch_hashes(resumed)
        final_optimizer=optimizer_contract(resumed)
        if final==saved:raise RuntimeError('Resumed adapter did not update')
        counters=sorted(set(float(s['step']) for s in resumed.optimizer.state.values()))
        if counters!=[3.]:raise RuntimeError('Resumed optimizer counters differ')
        if len(loaded)!=1:raise RuntimeError('Resume loader not called exactly once')
        if [event['step'] for event in records]!=[1,2,3]:raise RuntimeError('Training progress did not continue')
        result=dict(scope='official ConvRot base + real local Qwen encoder, standalone shared trainer; no live API/UI or quality acceptance',
            implementation=os.environ.get('IRIS_PROBE_COMMIT'),checkpoint=str(Path(args.checkpoint).resolve()),
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),config=config,trainer_options=options,
            optimizer_contract=dict(first=first_optimizer,final=final_optimizer),
            resolution=512,updates=3,first_updates=2,resume_step=2,changed_tensors_after_two_updates=changed,
            adapter_tensors=len(saved),optimizer_restoration=loaded,final_optimizer_counters=counters,
            progress=records,seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),torch=torch.__version__,cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(),owner_before=before,owner_after=owner_state())
        final_path=resumed.output_dir/'iris_lora_gpu_step_000003.safetensors'
        result['adapter_path']=str(final_path)
        result['adapter_sha256']=hashlib.sha256(final_path.read_bytes()).hexdigest()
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

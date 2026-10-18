"""Count actual concept occurrences on each curriculum crop grid."""
import json
import re
from pathlib import Path
from core.training.concept_batch_order import build_concept_batch_plan


def planning_seed(trainer):
    loaded=getattr(trainer,'_loaded_checkpoint_path',None)
    if not loaded:return trainer._concept_order_seed
    checkpoint=Path(loaded)
    step=re.search(r'_step_(\d+)',checkpoint.stem)
    if step is None:raise ValueError('MOSS concept curriculum requires a numbered loaded checkpoint')
    state=trainer.output_dir/f'{trainer.run_name}_step_{int(step.group(1)):06d}_state.json'
    if not state.is_file():raise ValueError('MOSS concept curriculum requires the loaded checkpoint batch-plan state')
    plan=json.loads(state.read_text(encoding='utf-8')).get('concept_batch_plan')
    if not isinstance(plan,dict) or type(plan.get('seed')) is not int:
        raise ValueError('MOSS concept curriculum requires a saved integer concept-order seed')
    return plan['seed']


def counts(trainer,datasets,epochs,config,batch_size,progress_callback=None,*,planner):
    result=[];stop=getattr(trainer,'_check_stop_requested',None)
    for epoch in range(epochs):
        if stop:stop()
        prepared=[];position=0
        for dataset in datasets:
            for item in dataset.items:
                if stop and position%2048==0:stop()
                position+=1
                ow,oh=trainer._get_original_size_for_item(item)
                spec=planner.spec_for(epoch,item['image_path'],ow,oh)
                if (spec.bucket_w,spec.bucket_h) in trainer._unfittable_buckets:continue
                prepared.append((dict(item,_crop_spec=spec,width=spec.bucket_w,height=spec.bucket_h,
                    bucket_width=spec.bucket_w,bucket_height=spec.bucket_h),dataset))
        result.append(len(build_concept_batch_plan(prepared,batch_size,config,epoch,trainer._concept_order_seed).batches))
        if progress_callback:progress_callback(phase='crop_precompute',step=epoch+1,total=epochs)
    return result

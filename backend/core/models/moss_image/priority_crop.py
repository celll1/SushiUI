"""Priority batches retain MOSS epoch crops and their exact occurrence count."""
from collections import Counter
from dataclasses import asdict
import math
import random
from core.training.priority_training import PriorityTrainingConfig, classify_items, build_priority_batches


def parse(value):
    if not value:return None
    if not isinstance(value,dict):raise ValueError('MOSS crop priority_training must be a mapping')
    if not value.get('_legacy_path') and not isinstance(value.get('entries',[]),list):raise ValueError('MOSS crop priority entries must be a list')
    config=PriorityTrainingConfig.load(value['_legacy_path']) if value.get('_legacy_path') else PriorityTrainingConfig.from_dict(value)
    if type(config.multiplier) is not int or config.multiplier<1 or config.timing!='epoch_start':
        raise ValueError('MOSS crop priority requires a positive integer multiplier and epoch_start timing')
    for entry in config.entries:
        if entry.tags is not None and (not isinstance(entry.tags,list) or any(not isinstance(tag,str) or not tag for tag in entry.tags)):
            raise ValueError('MOSS crop priority tags must be a list of nonempty strings')
        if entry.caption_contains is not None and (not isinstance(entry.caption_contains,str) or not entry.caption_contains):
            raise ValueError('MOSS crop priority caption must be a nonempty string')
    return config if config.entries else None


def contract(config):
    return dict(format='moss-priority-crop-v1',**asdict(config)) if config is not None else None


def prepared(trainer,items,epoch):
    result=[]
    for item,dataset in items:
        ow,oh=trainer._get_original_size_for_item(item)
        spec=trainer.crop_planner.spec_for(epoch,item['image_path'],ow,oh)
        if (spec.bucket_w,spec.bucket_h) in trainer._unfittable_buckets:continue
        result.append((dict(item,_crop_spec=spec,width=spec.bucket_w,height=spec.bucket_h,
            bucket_width=spec.bucket_w,bucket_height=spec.bucket_h),dataset))
    return result


def batches(trainer,items,epoch,config,batch_size):
    priority,normal=classify_items(prepared(trainer,items,epoch),config)
    prioritized=build_priority_batches(priority,batch_size,trainer.crop_planner)
    groups={}
    for item,dataset in normal:groups.setdefault((item['width'],item['height']),[]).append((item,dataset))
    ordinary=[members[i:i+batch_size] for members in groups.values() for i in range(0,len(members),batch_size)]
    random.shuffle(ordinary)
    return priority,normal,prioritized,ordinary


def counts(trainer,datasets,epochs,config,batch_size,progress_callback=None,*,planner=None):
    items=[(item,dataset) for dataset in datasets for item in dataset.items]
    priority,normal=classify_items(items,config) if config is not None else ([],items)
    planner=planner or trainer.crop_planner
    labeled=priority+[(item,dataset,None) for item,dataset in normal]
    stop=getattr(trainer,"_check_stop_requested",None)
    result=[]
    for epoch in range(epochs):
        if stop:stop()
        hist=Counter()
        for position,(item,dataset,index) in enumerate(labeled):
            if stop and position and position%2048==0:stop()
            ow,oh=trainer._get_original_size_for_item(item)
            spec=planner.spec_for(epoch,item['image_path'],ow,oh)
            if (spec.bucket_w,spec.bucket_h) not in trainer._unfittable_buckets:
                hist[index,spec.bucket_w,spec.bucket_h]+=1
        result.append(sum(math.ceil(n/batch_size)*(config.multiplier if index is not None else 1)
            for (index,_,_),n in hist.items()))
        if progress_callback:progress_callback(phase="crop_precompute",step=epoch+1,total=epochs)
    return result

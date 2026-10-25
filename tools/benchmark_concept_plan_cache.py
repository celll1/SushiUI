"""Measure derived planning restore on synthetic scalar metadata; never load a model or image."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace


ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--owner-root',type=Path,required=True)
    parser.add_argument('--items',type=int,default=12000)
    parser.add_argument('--epochs',type=int,default=6)
    parser.add_argument('--repeats',type=int,default=2)
    args=parser.parse_args()
    if not 4<=args.items<=150000 or not 1<=args.epochs<=20 or not 1<=args.repeats<=5:
        parser.error('Use 4..150000 items, 1..20 epochs and 1..5 repeats')
    if args.output.exists():parser.error('Output must be fresh; retain earlier evidence')
    args.output.mkdir(parents=True)
    os.environ.setdefault('OMP_NUM_THREADS','2')
    os.environ['ROOT_DIR']=str(args.owner_root.resolve())
    sys.path.insert(0,str(ROOT/'backend'))
    import torch
    torch.set_num_threads(2)
    torch.cuda.is_available=lambda:False
    torch.cuda.get_device_capability=lambda *a,**k:(8,9)
    torch.cuda._lazy_init=lambda *a,**k:None
    torch._C._cuda_init=lambda *a,**k:None
    import core.training.base_trainer,api.routes
    from core.training import concept_batch_order as order,concept_plan_cache as cache
    from core.training.bucketing import BucketManager
    from core.training.startup_timing import StartupTiming,_active
    from utils.taglist_cache import taglist_cache
    import psutil
    if not taglist_cache._category_map:raise RuntimeError('Owner tag-category table was not loaded')

    config=order.ConceptOrderConfig.parse(dict(enabled=True,min_items_per_concept=1,batch_multiplier=4))
    dataset=SimpleNamespace(unique_id='synthetic',caption_config={})
    manager=BucketManager([512]);rows=[]
    for mode in ('explicit','fallback'):
        pairs=[(dict(image_path=f'synthetic/{index}.png',width=512,height=512,
            bucket_width=512,bucket_height=512,is_tags_format=True,
            raw_caption='calista_vorn, 1girl' if mode=='fallback' else f'hero_{index//16}, synthetic',
            tag_data=None if mode=='fallback' else [dict(tag=f'hero_{index//16}',category='Character')],
            _caption_processing_config={}),dataset) for index in range(args.items)]
        def compute_counts():
            return order.count_concept_epochs(lambda epoch:[(dict(item),ds) for item,ds in pairs],
                range(args.epochs),4,config,185,reuse_geometry=True)
        for repeat in range(args.repeats):
            own=SimpleNamespace(output_dir=args.output/f'{mode}-{repeat}',crop_planner=None,
                _unfittable_buckets=set(),_concept_packing_starts={})
            # Alternate original versus cold/write order; warm necessarily follows its write.
            sequence=('original','cold','warm') if repeat%2==0 else ('cold','warm','original')
            expected={}
            for profile in sequence:
                gc.collect()
                events=[];timing=StartupTiming(emit=events.append);token=_active.set(timing)
                previous=random.getstate();start=time.perf_counter()
                try:
                    if profile=='original':
                        counts=compute_counts()
                        count_end=time.perf_counter()
                        plan=order.build_concept_batch_plan(pairs,4,config,0,185)
                    else:
                        counts=cache.cached_counts(own,pairs,4,config,185,range(args.epochs),manager,compute_counts)
                        count_end=time.perf_counter()
                        plan=cache.cached_epoch_plan(own,pairs,4,config,0,185,build=order.build_concept_batch_plan)
                    elapsed=time.perf_counter()-start
                finally:_active.reset(token)
                assert random.getstate()==previous and not torch.cuda.is_initialized()
                identity=dict(counts=counts,state=plan.state(config,185,None),labels=plan.labels,replay=plan.replay,
                    members=[[(item['image_path'],item.get('_sample_occurrence'),item.get('_concept_exposure_groups'))
                        for item,ds in batch] for batch in plan.batches])
                signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
                expected[profile]=signature
                parsed=[json.loads(event.split('##SUSHI_STARTUP## ',1)[1]) for event in events]
                hits=[event['kind'] for event in parsed if event['event']=='cache' and event['status']=='hit']
                if profile=='warm':assert hits==['counts','epoch'],hits
                rows.append(dict(mode=mode,repeat=repeat,profile=profile,wall_s=elapsed,signature=signature,
                    counts_s=count_end-start,epoch_s=elapsed-(count_end-start),
                    cache_events=[{key:event[key] for key in ('kind','status')} for event in parsed if event['event']=='cache'],
                    phases=[{key:event[key] for key in ('phase','wall_s','process_cpu_s')} for event in parsed if event['event']=='end'],
                    cache_bytes=sum(path.stat().st_size for path in own.output_dir.rglob('*.gz')),
                    process_rss_bytes=psutil.Process().memory_info().rss,rng_unchanged=True,cuda_initialized=False))
                del plan,identity
                print(mode,repeat,profile,round(elapsed,4),flush=True)
            assert len(set(expected.values()))==1,expected
    sources=('backend/core/training/base_trainer.py','backend/core/training/concept_plan_cache.py',
        'backend/core/training/concept_batch_order.py','tools/benchmark_concept_plan_cache.py')
    receipt=dict(scope='CPU synthetic planning only; fallback uses the loaded real tag-category table, no dataset pixels',
        items=args.items,epochs=args.epochs,repeats=args.repeats,rows=rows,cuda_initialized=False,
        tag_category_entries=len(taglist_cache._category_map),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources})
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':main()

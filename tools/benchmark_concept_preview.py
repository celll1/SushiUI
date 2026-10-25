"""Compare exact multi-epoch CPU counts against a committed count implementation."""
import argparse
import cProfile
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import pstats
import random
import statistics
import subprocess
import sys
import time

from benchmark_training_startup import fixture,load_baseline


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--items',type=int,default=12000)
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'backend'))
    from core.training import concept_batch_order as current
    old,baseline_hash=load_baseline(root,args.baseline)
    items=fixture(args.items)
    variants={'uniform':dict(batch_multiplier_mode='uniform_int',batch_multiplier_min=3,batch_multiplier_max=5),
              'fixed':dict(batch_multiplier=4)}
    results={}
    for name,variant in variants.items():
        config=dict(enabled=True,min_items_per_concept=8,focus_batches=8,local_swap_window=2)|variant
        parsed={label:module.ConceptOrderConfig.parse(config) for label,module in [('baseline',old),('candidate',current)]}
        a=old.build_concept_batch_plan(deepcopy(items[:257]),4,parsed['baseline'],1,611809507)
        b=current.build_concept_batch_plan(deepcopy(items[:257]),4,parsed['candidate'],1,611809507)
        assert a.batches==b.batches and a.state(parsed['baseline'],611809507,None)==b.state(parsed['candidate'],611809507,None)
        def run(module,label):
            return module.count_concept_epochs(lambda _:deepcopy(items),range(args.epochs),4,parsed[label],611809507,reuse_geometry=True)
        rows=[];rng=random.getstate()
        for repeat in range(args.repeats):
            for label,module in ([('baseline',old),('candidate',current)] if repeat%2==0 else [('candidate',current),('baseline',old)]):
                gc.collect();start=time.perf_counter();cpu=time.process_time()
                counts=run(module,label)
                rows.append(dict(path=label,repeat=repeat,wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,counts=counts))
        assert all(row['counts']==rows[0]['counts'] for row in rows)
        assert random.getstate()==rng
        medians={label:statistics.median(row['wall_s'] for row in rows if row['path']==label) for label in parsed}
        profile=cProfile.Profile();profile.runcall(run,old,'baseline')
        stats=pstats.Stats(profile)
        top=sorted((dict(function=f'{Path(file).name}:{line}:{func}',calls=entry[1],self_s=entry[2],cumulative_s=entry[3])
                    for (file,line,func),entry in stats.stats.items()),key=lambda row:-row['cumulative_s'])[:25]
        results[name]=dict(rows=rows,medians=medians,reduction_percent=100*(1-medians['candidate']/medians['baseline']),baseline_profile=top)
    result=dict(baseline=args.baseline,baseline_source_sha256=baseline_hash,
        candidate_source_sha256=hashlib.sha256((root/'backend/core/training/concept_batch_order.py').read_bytes()).hexdigest(),
        candidate_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        fixture='Synthetic metadata; fixed geometry; preparation copy included; no pixels',items=args.items,epochs=args.epochs,repeats=args.repeats,
        execution_plan_state_equal=True,counts_equal=True,global_rng_equal=True,torch_imported='torch' in sys.modules,variants=results)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({key:dict(medians=value['medians'],reduction_percent=value['reduction_percent']) for key,value in results.items()}))


if __name__=='__main__':main()

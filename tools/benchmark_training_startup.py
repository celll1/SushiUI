"""Compare exact concept-count preview with a committed full planner (CPU only)."""

import argparse
import cProfile
from copy import deepcopy
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import pstats
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace


def load_baseline(root, ref):
    source = subprocess.check_output(['git', 'show', ref+':backend/core/training/concept_batch_order.py'], cwd=root)
    name = 'core.training._startup_baseline'
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, name, 'exec'), module.__dict__)
    return module, hashlib.sha256(source).hexdigest()


def fixture(count):
    ds = SimpleNamespace(unique_id='synthetic-startup')
    config = {'normalize_tags': True, 'shuffle_tokens': True, 'tag_dropout_rate': 0.1}
    return [({'image_path':f'synthetic/{i}.png', 'width':512, 'height':512,
              'bucket_width':512 if i%3 else 768, 'bucket_height':512,
              'raw_caption':', '.join(['synthetic hero', *[f'tag {j}' for j in range(32)]]),
              'tag_data':[{'tag':f'hero_{i//32}', 'category':'Character'}] if i%5 else [],
              'is_tags_format':True, '_caption_processing_config':config}, ds) for i in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--items', type=int, default=12000)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--baseline', default='a392d4d151c7be37c7057bafeda519c361b76d7e')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'backend'))
    from core.training import concept_batch_order as current
    baseline, baseline_hash = load_baseline(root, args.baseline)
    items = fixture(args.items)
    config_data = dict(enabled=True, min_items_per_concept=8,
        focus_batches=8, local_swap_window=2, background_placement='front', background_interval=8,
        replay_interval=0, batch_multiplier_mode='uniform_int', batch_multiplier_min=3,
        batch_multiplier_max=5)
    config = current.ConceptOrderConfig.parse(config_data)
    old_config = baseline.ConceptOrderConfig.parse(config_data)
    rows = []
    # Verify the actual execution plan, including checkpoint metadata, before timing counts.
    before = baseline.build_concept_batch_plan(deepcopy(items), 4, old_config, 0, 611809507)
    after = current.build_concept_batch_plan(deepcopy(items), 4, config, 0, 611809507)
    assert before.state(old_config,611809507,None) == after.state(config,611809507,None)
    assert before.batches == after.batches
    del before, after
    for repeat in range(args.repeats):
        for name in (('full_baseline','count_preview') if repeat%2==0 else ('count_preview','full_baseline')):
            gc.collect()
            start, cpu = time.perf_counter(), time.process_time()
            counts = []
            for epoch in range(args.epochs):
                if name == 'full_baseline':
                    counts.append(len(baseline.build_concept_batch_plan(items,4,old_config,epoch,611809507).batches))
                else:
                    counts.append(current.count_concept_batches(items,4,config,epoch,611809507))
            rows.append(dict(path=name, repeat=repeat, wall_s=time.perf_counter()-start,
                             cpu_s=time.process_time()-cpu, counts=counts))
    assert all(row['counts']==rows[0]['counts'] for row in rows)
    profile = cProfile.Profile()
    profile.runcall(baseline.build_concept_batch_plan,items,4,old_config,0,611809507)
    stats = pstats.Stats(profile)
    profile_rows = sorted((dict(function=f'{Path(file).name}:{line}:{name}', calls=entry[1],
                               self_s=entry[2], cumulative_s=entry[3])
                           for (file,line,name),entry in stats.stats.items()), key=lambda x:-x['cumulative_s'])[:24]
    medians = {name:statistics.median(row['wall_s'] for row in rows if row['path']==name)
               for name in ('full_baseline','count_preview')}
    result = dict(baseline=args.baseline, baseline_source_sha256=baseline_hash,
                  candidate_source_sha256=hashlib.sha256((root/'backend/core/training/concept_batch_order.py').read_bytes()).hexdigest(),
                  fixture='synthetic metadata only', items=args.items, epochs=args.epochs, repeats=args.repeats,
                  execution_plan_equal=True, cuda_imported='torch' in sys.modules,
                  medians=medians, reduction_percent=100*(1-medians['count_preview']/medians['full_baseline']),
                  rows=rows, baseline_profile=profile_rows)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('medians','reduction_percent','execution_plan_equal','cuda_imported')}))


if __name__=='__main__':main()

"""Synthetic JPEG decode/preprocess overlap only; no model or GPU work."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from core.training.prefill_images import decoded_prefill_images


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.fixtures.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(185);items=[]
    for index in range(8):
        path=args.fixtures/f'synthetic-{index}.jpg'
        image=Image.fromarray(rng.integers(0,256,(768,1024,3),dtype=np.uint8));image.save(path,quality=90);image.close()
        items.append(({'image_path':str(path)},None))
    items=items*4
    def run(enabled):
        hashes=[];started=time.perf_counter()
        with decoded_prefill_images(items,enabled=enabled,loader=Image.open) as stream:
            for (item,_),ready in stream:
                image=ready if ready is not None else Image.open(item['image_path'])
                try:
                    image.load();resized=image.resize((768,768),Image.LANCZOS)
                    array=np.array(resized).astype(np.float32)/255.;array=(array-.5)*2.
                    hashes.append(hashlib.sha256(array.tobytes()).hexdigest());resized.close()
                finally:
                    if ready is None:image.close()
        return time.perf_counter()-started,hashes
    run(False);run(True)
    samples={False:[],True:[]};reference=None;orders=[]
    for repeat in range(3):
        order=[False,True] if repeat%2==0 else [True,False];orders.append(order)
        for enabled in order:
            elapsed,hashes=run(enabled);samples[enabled].append(elapsed)
            if reference is None:reference=hashes
            assert reference==hashes
    medians={str(key):statistics.median(values) for key,values in samples.items()}
    result=dict(complete=True,synthetic=True,items=len(items),distinct_sources=8,repeats=3,orders=orders,
        samples={str(key):values for key,values in samples.items()},medians=medians,
        reduction_percent=100*(1-medians['True']/medians['False']),pixel_hashes_exact=True,
        torch_imported='torch' in sys.modules,scope='Warm synthetic JPEG decode + CPU resize/normalize/hash; no model/GPU throughput claim')
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('CPU_DECODE_BENCHMARK',medians,result['reduction_percent'])


if __name__=='__main__':main()

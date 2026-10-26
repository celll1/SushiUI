"""Process-local profile binding for the isolated prefill acceptance probe."""
import ast
from contextlib import ExitStack
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


BASELINE='3386247486c1b624384336a447656aa2e3fd8eab'
PROFILES=('baseline','telemetry','decode','key','combined')
METHODS=('train','encode_image','encode_caption','encode_captions_batched')
DEPENDENCIES=('optimizer_residency.py','sample_occurrence.py','image_preprocessing.py',
    'full_parameter_trainer.py','arch/anima.py','vae_encode_memory.py')


def sha(value):return hashlib.sha256(value).hexdigest()


def committed(root,ref,path):
    return subprocess.check_output(['git','show',ref+':'+path],cwd=root)


def source_manifest(root,ref):
    ref=subprocess.check_output(['git','rev-parse',ref+'^{commit}'],cwd=root,text=True).strip()
    paths=['backend/core/training/'+name for name in ('base_trainer.py','encoder_reuse.py',*DEPENDENCIES)]
    blobs={name:committed(root,ref,name) for name in paths}
    return ref,blobs,{name:sha(value) for name,value in blobs.items()}


def baseline_methods(root,ref,bt):
    ref,blobs,hashes=source_manifest(root,ref)
    for name in DEPENDENCIES:
        path='backend/core/training/'+name
        if blobs[path].replace(b'\r\n',b'\n')!=(root/path).read_bytes().replace(b'\r\n',b'\n'):
            raise ValueError('Baseline shared dependency changed: '+path)
    name='core.training._prefill_probe_baseline_reuse'
    spec=importlib.util.spec_from_loader(name,loader=None)
    old=importlib.util.module_from_spec(spec)
    exec(compile(blobs['backend/core/training/encoder_reuse.py'],name,'exec'),old.__dict__)
    tree=ast.parse(blobs['backend/core/training/base_trainer.py'])
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='BaseTrainer')
    nodes=[next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name==name) for name in METHODS]
    if any(isinstance(node,ast.Name) and node.id in ('super','__class__') for fn in nodes for node in ast.walk(fn)):
        raise ValueError('Baseline method needs its original class context')
    namespace=dict(vars(bt))
    for node in tree.body:
        if isinstance(node,ast.ImportFrom) and node.module=='core.training.encoder_reuse':
            namespace.update({alias.asname or alias.name:getattr(old,alias.name) for alias in node.names})
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),
        '<committed-prefill-baseline>','exec'),namespace)
    functions={name:namespace[name] for name in METHODS}
    evidence=dict(ref=ref,blob_sha256=hashes,methods={node.name:sha(ast.dump(node).encode()) for node in nodes},
        encoder_reuse_sha256=hashes['backend/core/training/encoder_reuse.py'],binding='Committed methods and committed encoder-reuse globals')
    return functions,evidence


class HostMemorySampler:
    def __init__(self,reader=None,interval=.5):
        self.reader=reader;self.interval=interval;self.peak=0;self.count=0;self.stop=threading.Event();self.thread=None

    def start(self):
        if self.reader is None:
            import psutil
            process=psutil.Process(os.getpid());self.reader=lambda:process.memory_info().rss
        self.sample()
        def run():
            while not self.stop.wait(self.interval):self.sample()
        self.thread=threading.Thread(target=run,name='prefill-host-rss',daemon=True);self.thread.start()

    def sample(self):self.peak=max(self.peak,int(self.reader()));self.count+=1

    def close(self):
        self.stop.set()
        if self.thread is not None:self.thread.join()
        self.sample()
        return dict(peak_rss_bytes=self.peak,samples=self.count,
            scope='This probe process RSS; sampled, not allocator or whole-driver memory')


class PrefillProfiles:
    def __init__(self):
        self.stack=ExitStack();self.events={};self.torch=None;self.sampler=None

    def __enter__(self):return self
    def __exit__(self,*error):
        try:
            if self.sampler is not None:self.sampler.close();self.sampler=None
        finally:self.stack.close()
        return False

    def patch(self,owner,name,value):
        if name in vars(owner):self.stack.callback(setattr,owner,name,vars(owner)[name])
        else:self.stack.callback(delattr,owner,name)
        setattr(owner,name,value)

    def add_arguments(self,parser):
        parser.set_defaults(baseline=BASELINE)
        parser.add_argument('--profile',choices=PROFILES,required=True)
        parser.add_argument('--measurement',choices=('diagnostic','quiet'),default='diagnostic')

    def validate(self,args,root):
        if args.variant is None:args.variant='baseline' if args.profile=='baseline' else 'candidate'
        if args.variant!=('baseline' if args.profile=='baseline' else 'candidate'):
            raise ValueError('Profile and legacy variant disagree')
        if args.case!='subset':raise ValueError('This queue validates matched subset prefill, not another metadata matrix')
        if args.baseline!=BASELINE:raise ValueError('Use the fixed prefill baseline commit')
        if args.measurement=='quiet' and (args.save_final or args.compare_final):
            raise ValueError('Quiet timing must not save or compare full numerical payloads')
        if args.output.exists():raise FileExistsError('Use a fresh probe output directory')
        if args.execute:
            subprocess.run(['git','diff','--quiet','HEAD','--','backend','tools'],cwd=root,check=True)

    def bind(self,args,root,bt,receipt,torch):
        from core.training import prefill_images
        from core.training.concept_plan_cache import suppressed
        self.stack.enter_context(suppressed())
        self.torch=torch;self.execute=args.execute
        functions,evidence=baseline_methods(root,args.baseline,bt)
        if args.profile=='baseline':
            for name,function in functions.items():self.patch(bt.BaseTrainer,name,function)
        else:
            if args.profile in ('telemetry','key'):
                self.patch(prefill_images,'file_prefill_eligible',lambda *a:False)
            if args.profile in ('telemetry','decode'):
                self.patch(bt,'prepared_input_key_allowed',lambda *a:False)
        paths=('backend/core/training/base_trainer.py','backend/core/training/encoder_reuse.py',
            'backend/core/training/prefill_images.py','backend/core/training/prefill_metrics.py',
            'tools/prefill_probe_support.py','tools/probe_prefill_gpu.py','tools/probe_training_startup_gpu.py',
            'backend/core/training/concept_plan_cache.py')
        paths+=('backend/core/training/checkpoint_upload.py','tools/planning_probe_support.py','tools/probe_planning_restore_gpu.py')
        receipt.update(profile=args.profile,measurement=args.measurement,baseline_binding=evidence,planning_cache_suppressed=True,hub_upload_disabled=True,
            detailed_payload_checks=args.measurement=='diagnostic',
            profile_flags=dict(baseline=args.profile=='baseline',decode=args.profile in ('decode','combined'),
                host_key=args.profile in ('key','combined'),workload=args.profile!='baseline'),
            runtime_source_sha256={name:sha((root/name).read_bytes()) for name in paths},
            evidence_identity={name:sha((args.evidence/name).read_bytes()) for name in
                ('initial-private.json','general-fixture-private.json','metadata-sources.json')})
        if args.execute:receipt['evidence_identity']['production-protected.json']=sha((args.evidence/'production-protected.json').read_bytes())
        if args.execute:
            self.sampler=HostMemorySampler();self.sampler.start()

    def observe_owner(self,owner,diagnostic,tree_hash):
        encode=owner.arch.vae_encode
        def observed(current,pixels,**kwargs):
            current._prefill_processed_input_hash=diagnostic(lambda:tree_hash((pixels,
                getattr(current,'_last_micro_cond',None),getattr(current,'_last_source_region',None))))
            return encode(current,pixels,**kwargs)
        self.patch(owner.arch,'vae_encode',observed)

    def record(self,row):
        if not self.execute or row['phase'] not in ('initial_encoder_prefill','text_swap_prefill','latent_swap_prefill'):return
        if row['event'] not in ('begin','end'):return
        event=self.torch.cuda.Event(enable_timing=True);event.record()
        self.events.setdefault(row['phase'],[]).append((row['event'],event))

    def finish(self,receipt):
        self.torch.cuda.synchronize()
        spans={}
        for phase,events in self.events.items():
            if len(events)!=2 or events[0][0]!='begin' or events[1][0]!='end':
                raise ValueError('Incomplete CUDA stream span: '+phase)
            spans[phase]=events[0][1].elapsed_time(events[1][1])/1000.
        receipt['cuda_stream_spans_s']=spans
        receipt['cuda_span_scope']='Stream elapsed spans include host enqueue/idle gaps; read after measured run, not summed kernel time'
        receipt['host_memory']=self.sampler.close();self.sampler=None


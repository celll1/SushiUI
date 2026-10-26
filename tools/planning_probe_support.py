"""Planning-only extension of the same source-bound prefill restart harness."""
import hashlib
from pathlib import Path
import shutil
import subprocess

from prefill_probe_support import BASELINE,PrefillProfiles


class PlanningProfiles(PrefillProfiles):
    def add_arguments(self,parser):
        parser.set_defaults(baseline=BASELINE,variant='candidate',profile='combined')
        parser.add_argument('--measurement',choices=('diagnostic','quiet'),default='diagnostic')
        parser.add_argument('--planning-policy',choices=('recompute','cold','restored'),required=True)
        parser.add_argument('--planning-cache-from',type=Path)

    def validate(self,args,root):
        if args.variant!='candidate' or args.baseline!=BASELINE:raise ValueError('Fixed current candidate required')
        if args.output.exists():raise FileExistsError('Fresh planning output required')
        if args.case=='full_metadata' and args.measurement!='quiet':raise ValueError('Full metadata timing uses quiet mode')
        if args.case=='subset' and args.measurement!='diagnostic':raise ValueError('Subset verifies real GPU numerical updates')
        if args.planning_policy=='restored' and args.planning_cache_from is None:raise ValueError('Cold cache source required')
        if args.execute:subprocess.run(['git','diff','--quiet','HEAD','--','backend','tools'],cwd=root,check=True)

    def bind(self,args,root,bt,receipt,torch):
        super().bind(args,root,bt,receipt,torch)
        from core.training import concept_plan_cache as cache
        self.args,self.bt,self.receipt=args,bt,receipt
        self.seed_installed=False
        self.receipt.update(planning_policy=args.planning_policy,planning_cache_events=[],plans=[])
        if args.planning_policy!='recompute':
            token=cache._suppressed.set(False);self.stack.callback(cache._suppressed.reset,token)
            self.receipt['planning_cache_suppressed']=False
        if args.execute and args.planning_policy=='restored':
            source=args.planning_cache_from/'.startup_plan_cache'
            if not source.is_dir() or not list(source.rglob('epoch-*.gz')):raise ValueError('Completed cold epoch cache required')
            self.receipt['planning_cache_import']={path.relative_to(source).as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in source.rglob('*.gz')}
            shutil.copytree(source,args.output/'.startup_plan_cache')
        original=cache.cached_epoch_plan
        def planned(*a,**kw):
            plan=original(*a,**kw)
            self.receipt['plans'].append(dict(epoch=a[4],seed=a[5],digest=plan.digest,
                classification_hash=plan.classification_hash,batches=len(plan.batches),
                focus_items=plan.focus_items,background_items=plan.background_items,
                partial_batches=plan.partial_batches,replay_batches=plan.replay_batches))
            return plan
        self.patch(cache,'cached_epoch_plan',planned)

    def record(self,row):
        if not self.seed_installed:
            draw=185011 if self.args.case=='full_metadata' and self.args.planning_policy=='restored' else 185010
            self.patch(self.bt,'resolve_run_seed',lambda seed:(draw,True) if int(seed)<0 else (int(seed),False))
            self.receipt['seed_draw']=draw;self.seed_installed=True
        if row['phase']=='concept_plan_cache' and row['event']=='cache':
            self.receipt['planning_cache_events'].append({key:row[key] for key in ('kind','status')})
        super().record(row)

    def finish(self,receipt):
        receipt['planning_cache_bytes']=sum(path.stat().st_size for path in self.args.output.rglob('*.gz'))
        super().finish(receipt)

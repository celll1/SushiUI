"""Disposable CPU planning memo; checkpoint admission and live data stay authoritative."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict,is_dataclass
import gzip
from hashlib import sha256
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import zlib

from .startup_timing import timed_startup

VERSION=1
MAX_PAYLOAD=64*1024*1024
MAX_ENTRIES=8
MAX_DISK=128*1024*1024
MAX_ITEMS=1_000_000
MAX_REFS=2_000_000
_suppressed=ContextVar('concept_plan_cache_suppressed',default=False)
_FILE=re.compile(r'(counts|epoch)-[a-f0-9]{64}\.gz\Z')
_MODULES=('concept_batch_order','sample_occurrence','concept_support','concept_tail_packing',
    'bucketing','caption_processor','tag_group_utils','base_trainer','concept_plan_cache','concept_matching')


class Unsupported(ValueError):pass


@contextmanager
def suppressed():
    token=_suppressed.set(True)
    try:yield
    finally:_suppressed.reset(token)


def _json(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def _scalar(value):
    if value is None or type(value) in (str,int,bool):return value
    if type(value) is float and math.isfinite(value):return value
    if isinstance(value,(list,tuple)):return [_scalar(item) for item in value]
    if isinstance(value,dict) and all(type(key) is str for key in value):return {key:_scalar(item) for key,item in value.items()}
    if is_dataclass(value):return _scalar(asdict(value))
    raise Unsupported('Non-scalar planner input')


def _code(value):
    if isinstance(value,types.CodeType):
        return [value.co_code.hex(),[_code(item) for item in value.co_consts],value.co_names,
            value.co_varnames,value.co_freevars,value.co_cellvars,value.co_argcount,
            value.co_posonlyargcount,value.co_kwonlyargcount,value.co_flags,
            getattr(value,'co_exceptiontable',b'').hex()]
    if isinstance(value,(set,frozenset)):return sorted((_code(item) for item in value),key=lambda item:_json(item))
    if isinstance(value,tuple):return [_code(item) for item in value]
    if isinstance(value,bytes):return ['bytes',value.hex()]
    if value is None or type(value) in (str,int,bool):return value
    return [type(value).__name__,repr(value)]


def _runtime_identity():
    # Files may change while an older worker still has the previous code loaded.
    rows=[]
    for name in _MODULES:
        module=sys.modules.get('core.training.'+name)
        if module is None:rows.append([name,None]);continue
        for key,value in sorted(vars(module).items()):
            functions=[]
            if inspect.isfunction(value):functions=[(key,value)]
            elif inspect.isclass(value) and value.__module__==module.__name__:
                for member,function in sorted(vars(value).items()):
                    if isinstance(function,(staticmethod,classmethod)):function=function.__func__
                    if isinstance(function,property):function=function.fget
                    if inspect.isfunction(function):functions.append((key+'.'+member,function))
            for label,function in functions:rows.append([name,label,_function_code(function)])
    from .concept_batch_order import PLAN_VERSION
    from .sample_occurrence import CAPTION_RNG_VERSION
    return sha256(_json([VERSION,sys.version_info[:3],PLAN_VERSION,CAPTION_RNG_VERSION,rows])).hexdigest()


def _function_code(function):
    rows=[];seen=set()
    while function is not None:
        if id(function) in seen:raise Unsupported('Cyclic wrapper')
        if not hasattr(function,'__code__'):raise Unsupported('Opaque callback')
        seen.add(id(function));rows.append(_code(function.__code__))
        function=getattr(function,'__wrapped__',None)
    return rows


def _tag_dependency(items):
    tags=set()
    for item,_ in items:
        if not item.get('is_tags_format',False):continue
        raw=item.get('tag_data')
        try:parsed=json.loads(raw) if isinstance(raw,str) else raw
        except (ValueError,TypeError):parsed=None
        if not raw or not isinstance(parsed,list):
            tags.update(tag.strip() for tag in (item.get('raw_caption') or '').split(',') if tag.strip())
    if not tags:return None
    from .tag_group_utils import get_tag_group_manager,TagGroupManager
    manager=get_tag_group_manager()
    if type(manager) is not TagGroupManager:raise Unsupported('Custom tag classifier')
    # Only these lookups affect classification; hashing all 1.7M categories wastes restart time.
    return sha256(_json([(tag,manager.get_tag_group(tag)) for tag in sorted(tags)])).hexdigest()


def _inputs(items):
    from .concept_batch_order import _item_id,_bucket_key
    digest=sha256();seen=set()
    for item,dataset in items:
        if type(item) is not dict or '_sample_occurrence' in item or item.get('_danbooru_image_bytes') is not None:
            raise Unsupported('Dynamic/occurrence input')
        identity=_item_id((item,dataset))
        if identity in seen:raise Unsupported('Duplicate source identity')
        seen.add(identity)
        row=[identity,_bucket_key(item),item.get('width'),item.get('height'),item.get('is_tags_format',False),
            item.get('raw_caption',item.get('caption','')),item.get('tag_data'),item.get('_captions_by_type'),
            item.get('reference_images'),item.get('_crop_spec'),item.get('_ming_supervision_identity'),
            item.get('_caption_processing_config',getattr(dataset,'caption_config',{}))]
        digest.update(_json(_scalar(row)));digest.update(b'\n')
    return digest.hexdigest()


def _event(kind,status):
    from .startup_timing import _active
    timing=_active.get()
    if timing is not None and not timing.finished:timing.record('concept_plan_cache','cache',kind=kind,status=status)


def _root(owner,config):
    output=getattr(owner,'output_dir',None)
    if (_suppressed.get() or output is None or config.packed or config.refreshed or getattr(owner,'is_moss_image',False)):
        return None
    return Path(output)/'.startup_plan_cache'/f'v{VERSION}'


@timed_startup('concept_plan_cache_key')
def _key(items,batch_size,config,seed,context,compute):
    if not 0<len(items)<=MAX_ITEMS or batch_size<1:raise Unsupported('Input cardinality')
    inputs=_inputs(items);tags=_tag_dependency(items)
    from .exposure_resolution import for_config
    resolutions=for_config(config)
    if resolutions is not None:context=dict(context,exposure_resolution=resolutions.signature())
    return sha256(_json([VERSION,_runtime_identity(),_function_code(compute),
        inputs,tags,batch_size,config.fingerprint(),seed,_scalar(context)])).hexdigest()


def _link(path):
    info=path.lstat()
    return path.is_symlink() or bool(getattr(info,'st_file_attributes',0)&1024)


class PlanCache:
    def __init__(self,root):self.root=Path(root)

    @timed_startup('concept_plan_cache_read')
    def load(self,kind,key):
        if kind not in ('counts','epoch') or not re.fullmatch('[a-f0-9]{64}',key):return None
        path=self.root/f'{kind}-{key}.gz'
        try:
            if _link(self.root) or _link(path) or path.stat().st_size>MAX_PAYLOAD:return None
            with gzip.open(path,'rb') as stream:raw=stream.read(MAX_PAYLOAD+257)
            if len(raw)>MAX_PAYLOAD+256:return None
            magic,stored,checksum,payload=raw.split(b'\n',3)
            if magic!=f'SUSHI_PLAN_{VERSION}'.encode() or stored!=key.encode() or sha256(payload).hexdigest().encode()!=checksum:return None
            value=json.loads(payload,parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite cache')))
            try:os.utime(path,None)
            except OSError:pass
            return value
        except (OSError,ValueError,EOFError,RecursionError,zlib.error):return None

    @timed_startup('concept_plan_cache_write')
    def save(self,kind,key,value):
        if kind not in ('counts','epoch') or not re.fullmatch('[a-f0-9]{64}',key):return
        temporary=None
        try:
            payload=_json(value)
            if len(payload)>MAX_PAYLOAD:return
            self.root.mkdir(parents=True,exist_ok=True)
            if _link(self.root):return
            header=f'SUSHI_PLAN_{VERSION}\n{key}\n{sha256(payload).hexdigest()}\n'.encode()
            with tempfile.NamedTemporaryFile(dir=self.root,prefix='pending-',suffix='.tmp',delete=False) as stream:
                temporary=Path(stream.name)
                with gzip.GzipFile(fileobj=stream,mode='wb',compresslevel=1,mtime=0) as zipped:zipped.write(header+payload)
            temporary.replace(self.root/f'{kind}-{key}.gz');temporary=None
            self.trim()
        except (OSError,ValueError):pass
        finally:
            if temporary is not None:
                try:temporary.unlink()
                except OSError:pass

    def trim(self):
        entries=[path for path in self.root.iterdir() if _FILE.fullmatch(path.name) and not _link(path) and path.is_file()]
        entries.sort(key=lambda path:path.stat().st_mtime,reverse=True)
        size=0
        for index,path in enumerate(entries):
            size+=path.stat().st_size
            if index>=MAX_ENTRIES or size>MAX_DISK:path.unlink()


def cached_counts(owner,items,batch_size,config,seed,epochs,manager,compute):
    root=_root(owner,config)
    if root is None or getattr(owner,'crop_planner',None) is not None or manager is None or manager.multi_resolution_mode!='max':return compute()
    from .bucketing import BucketManager
    if (type(manager) is not BucketManager or
            getattr(manager.select_bucket,'__func__',None) is not BucketManager.select_bucket):return compute()
    context=dict(epochs=list(epochs),bucket_lists={str(key):[(value.width,value.height) for value in values]
        for key,values in manager.bucket_lists.items()},divisibility=manager.divisibility,
        base_resolutions=manager.base_resolutions,strategy=manager.strategy,
        unfittable=sorted(getattr(owner,'_unfittable_buckets',())),arch=getattr(getattr(owner,'arch',None),'name',None),
        packing_starts=getattr(owner,'_concept_packing_starts',{}))
    try:key=_key(items,batch_size,config,seed,context,compute)
    except (Unsupported,TypeError,ValueError,RuntimeError):return compute()
    cache=PlanCache(root);saved=cache.load('counts',key)
    if isinstance(saved,dict) and set(saved)=={'counts'}:
        counts=saved['counts']
        if isinstance(counts,list) and len(counts)==len(context['epochs']) and all(type(value) is int and value>=0 for value in counts):
            _event('counts','hit');return counts
    _event('counts','miss');counts=compute();cache.save('counts',key,dict(counts=counts));return counts


_META=('classification_hash','digest','concept_count','focus_items','background_items','partial_batches',
    'replay_batches','missing_tag_data','uncategorized_items','missing_includes')


def _encode_plan(plan,items,config,epoch,seed):
    from .concept_batch_order import _item_id
    if plan.tail_packing is not None:raise Unsupported('Packed provenance')
    lookup={_item_id(pair):index for index,pair in enumerate(items)};batches=[];refs=0
    for batch in plan.batches:
        cells=[]
        for pair in batch:
            index=lookup[_item_id(pair)];exposure=pair[0].get('_sample_occurrence')
            if config.occurrences:
                if exposure['epoch']!=epoch or exposure['seed']!=seed:raise Unsupported('Exposure source')
                cells.append([index,exposure['segment'],exposure['index'],exposure['kind'],
                              *([exposure['bucket']] if exposure.get('bucket') else [])])
            else:cells.append([index])
        refs+=len(cells)
        if refs>MAX_REFS:raise Unsupported('Too many references')
        batches.append(cells)
    return dict(meta={name:getattr(plan,name) for name in _META},batches=batches,labels=plan.labels,replay=plan.replay,
        groups=[list(item['_concept_exposure_groups']) for item,_ in items])


@timed_startup('concept_plan_cache_rebind')
def _restore_plan(saved,items,config,epoch,seed,batch_size):
    from .concept_batch_order import ConceptBatchPlan
    from .sample_occurrence import make_occurrence
    if not isinstance(saved,dict) or set(saved)!={'meta','batches','labels','replay','groups'}:raise Unsupported('Plan schema')
    meta=saved['meta'];groups=saved['groups'];cells=saved['batches'];labels=saved['labels'];replay=saved['replay']
    if not isinstance(meta,dict) or set(meta)!=set(_META):raise Unsupported('Plan metadata')
    if any(not isinstance(meta[name],str) or not re.fullmatch('[a-f0-9]{64}',meta[name]) for name in ('classification_hash','digest')):raise Unsupported('Plan digest')
    if any(type(meta[name]) is not int or not 0<=meta[name]<=MAX_REFS for name in _META[2:-1]):raise Unsupported('Plan counters')
    if not isinstance(meta['missing_includes'],list) or not all(isinstance(value,str) for value in meta['missing_includes']):raise Unsupported('Missing includes')
    if not all(isinstance(value,list) for value in (groups,cells,labels,replay)) or len(groups)!=len(items):raise Unsupported('Plan lists')
    if len(cells)!=len(labels) or len(cells)!=len(replay) or len(cells)>MAX_REFS:raise Unsupported('Batch lists')
    if any(value is not None and not isinstance(value,str) for value in labels) or any(type(value) is not bool for value in replay):raise Unsupported('Batch labels')
    if any(not isinstance(group,list) or not all(isinstance(name,str) for name in group) for group in groups):raise Unsupported('Exposure groups')
    # OccurrenceItem copies the raw item; groups must be present before those copies.
    for (item,_),group in zip(items,groups):item['_concept_exposure_groups']=tuple(group)
    batches=[];seen=set();refs=0
    for batch in cells:
        if not isinstance(batch,list) or not 0<len(batch)<=batch_size:raise Unsupported('Batch size')
        members=[]
        for cell in batch:
            if not isinstance(cell,list) or len(cell) not in ((4,5) if config.occurrences else (1,)):raise Unsupported('Member schema')
            index=cell[0]
            if type(index) is not int or not 0<=index<len(items):raise Unsupported('Source index')
            seen.add(index)
            if config.occurrences:
                if not isinstance(cell[1],str) or type(cell[2]) is not int or cell[2]<0 or cell[3] not in ('base','multiplier','replay'):raise Unsupported('Exposure')
            pair=items[index]
            bucket=None
            if len(cell)==5:
                if (not isinstance(cell[4],list) or len(cell[4])!=2 or any(type(v) is not int or v<1 for v in cell[4])
                        or not config.varies_resolution):raise Unsupported('Exposure bucket')
                from .bucketing import BucketResolution
                bucket=BucketResolution(*cell[4])
            if config.occurrences:pair=make_occurrence(pair,epoch=epoch,seed=seed,segment=cell[1],index=cell[2],kind=cell[3],bucket=bucket)
            members.append(pair)
        refs+=len(members)
        if refs>MAX_REFS:raise Unsupported('Reference budget')
        batches.append(members)
    if len(seen)!=len(items) or meta['focus_items']+meta['background_items']!=len(items):raise Unsupported('Source coverage')
    if meta['partial_batches']!=sum(len(batch)<batch_size for batch in batches) or meta['replay_batches']!=sum(replay):raise Unsupported('Plan statistics')
    meta=dict(meta,missing_includes=tuple(meta['missing_includes']))
    return ConceptBatchPlan(batches,labels,replay,**meta)


def cached_epoch_plan(owner,items,batch_size,config,epoch,seed,*,packing_start_batch=0,build,refresh_carry=None):
    root=_root(owner,config)
    if root is None:
        extra=dict(refresh_carry=refresh_carry) if config.refreshed else {}
        return build(items,batch_size,config,epoch,seed,packing_start_batch=packing_start_batch,**extra)
    compute=lambda:build(items,batch_size,config,epoch,seed,packing_start_batch=packing_start_batch)
    try:key=_key(items,batch_size,config,seed,dict(epoch=epoch,packing_start=packing_start_batch),build)
    except (Unsupported,TypeError,ValueError,RuntimeError):return compute()
    cache=PlanCache(root);saved=cache.load('epoch',key)
    if saved is not None:
        try:
            plan=_restore_plan(saved,items,config,epoch,seed,batch_size)
            _event('epoch','hit');return plan
        except (Unsupported,TypeError,KeyError,ValueError):pass
    _event('epoch','miss');plan=compute()
    try:cache.save('epoch',key,_encode_plan(plan,items,config,epoch,seed))
    except (Unsupported,TypeError,KeyError,ValueError):pass
    return plan

"""Disposable CPU planning memo; checkpoint admission and live data stay authoritative."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict,is_dataclass
import gzip
import importlib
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
MAX_PAYLOAD=512*1024*1024
MAX_ENTRIES=8
MAX_DISK=1024*1024*1024
MAX_ITEMS=8_000_000
MAX_REFS=32_000_000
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
        # Planner modules load lazily during a build; import them so the key does not depend on call order.
        if name!='base_trainer':importlib.import_module('core.training.'+name)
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
    if (_suppressed.get() or output is None or getattr(owner,'is_moss_image',False)):
        return None
    return Path(output)/'.startup_plan_cache'/f'v{VERSION}'


@timed_startup('concept_plan_cache_key')
def _key(items,batch_size,config,seed,context,compute):
    if not 0<len(items)<=MAX_ITEMS or batch_size<1:raise Unsupported('Input cardinality')
    inputs=_inputs(items);tags=_tag_dependency(items)
    from .exposure_resolution import for_config
    resolutions=for_config(config)
    if resolutions is not None:context=dict(context,exposure_resolution=resolutions.signature(items))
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


_KINDS=('base','multiplier','replay')
_META=('classification_hash','digest','concept_count','focus_items','background_items','partial_batches',
    'replay_batches','missing_tag_data','uncategorized_items','missing_includes')


def _encode_plan(plan,items,config,epoch,seed):
    from .concept_batch_order import _item_id
    if plan.refresh is not None or plan.exposure_priority is not None or plan.append is not None:raise Unsupported('Post-build pass')
    packed=plan.tail_packing is not None;strings={}
    def text(value):
        if value is None:return -1
        if not isinstance(value,str):raise Unsupported('Label')
        return strings.setdefault(value,len(strings))
    lookup={_item_id(pair):index for index,pair in enumerate(items)};batches=[];source={};refs=0
    for rank,batch in enumerate(plan.batches):
        cells=[]
        for member,pair in enumerate(batch):
            item=pair[0];cell=[lookup[_item_id(pair)]];exposure=item.get('_sample_occurrence')
            if config.occurrences:
                if exposure['epoch']!=epoch or exposure['seed']!=seed:raise Unsupported('Exposure source')
                cell+=[text(exposure['segment']),exposure['index'],_KINDS.index(exposure['kind'])]
            if packed:
                row=item['_concept_tail_provenance'];entry=(row['original_bs'],row['label'],row['replay'])
                if (source.setdefault(row['batch'],entry)!=entry or plan.member_labels[rank][member]!=row['label']
                        or plan.member_replay[rank][member]!=row['replay']):raise Unsupported('Packed provenance')
                cell+=[row['batch'],row['member']]
            if config.occurrences and exposure.get('bucket'):cell.append(exposure['bucket'])
            cells.append(cell)
        refs+=len(cells)
        if refs>MAX_REFS:raise Unsupported('Too many references')
        batches.append(cells)
    packing=None
    if packed:
        if sorted(source)!=list(range(len(source))):raise Unsupported('Packed provenance')
        sizes=[source[rank][0] for rank in range(len(source))];offsets=[0]
        for size in sizes:offsets.append(offsets[-1]+size)
        for batch in plan.batches:
            for item,_ in batch:
                row=item['_concept_tail_provenance']
                if row['source_order']!=offsets[row['batch']]+row['member']:raise Unsupported('Packed provenance')
        packing=dict(stats=plan.tail_packing,sizes=sizes,labels=[text(source[rank][1]) for rank in range(len(sizes))],
            replay=[source[rank][2] for rank in range(len(sizes))])
    return dict(meta={name:getattr(plan,name) for name in _META},batches=batches,
        labels=None if packed else [text(label) for label in plan.labels],replay=None if packed else plan.replay,
        groups=[None if item.get('_concept_exposure_groups') is None else [text(name) for name in item['_concept_exposure_groups']]
            for item,_ in items],
        packing=packing,strings=list(strings))


def _ints(values,low,high):
    return isinstance(values,list) and all(type(value) is int and low<=value<high for value in values)


@timed_startup('concept_plan_cache_rebind')
def _restore_plan(saved,items,config,epoch,seed,batch_size):
    from .concept_batch_order import ConceptBatchPlan
    from .sample_occurrence import make_occurrence
    if not isinstance(saved,dict) or set(saved)!={'meta','batches','labels','replay','groups','packing','strings'}:raise Unsupported('Plan schema')
    meta=saved['meta'];groups=saved['groups'];cells=saved['batches'];strings=saved['strings'];packing=saved['packing']
    if not isinstance(meta,dict) or set(meta)!=set(_META):raise Unsupported('Plan metadata')
    if any(not isinstance(meta[name],str) or not re.fullmatch('[a-f0-9]{64}',meta[name]) for name in ('classification_hash','digest')):raise Unsupported('Plan digest')
    if any(type(meta[name]) is not int or not 0<=meta[name]<=MAX_REFS for name in _META[2:-1]):raise Unsupported('Plan counters')
    if not isinstance(meta['missing_includes'],list) or not all(isinstance(value,str) for value in meta['missing_includes']):raise Unsupported('Missing includes')
    if not isinstance(strings,list) or not all(isinstance(value,str) for value in strings):raise Unsupported('String table')
    text=lambda index:None if index<0 else strings[index]
    if not all(isinstance(value,list) for value in (groups,cells)) or len(groups)!=len(items) or len(cells)>MAX_REFS:raise Unsupported('Plan lists')
    if (packing is None)==config.packed:raise Unsupported('Packing mode')
    if packing is None:
        labels,replay=saved['labels'],saved['replay']
        if not _ints(labels,-1,len(strings)) or len(labels)!=len(cells):raise Unsupported('Batch labels')
        if not isinstance(replay,list) or len(replay)!=len(cells) or any(type(value) is not bool for value in replay):raise Unsupported('Batch labels')
        labels=[text(label) for label in labels]
    else:
        if not isinstance(packing,dict) or set(packing)!={'stats','sizes','labels','replay'} or not isinstance(packing['stats'],dict):raise Unsupported('Packing schema')
        sizes,source_labels,source_replay=packing['sizes'],packing['labels'],packing['replay']
        if (not _ints(sizes,1,batch_size+1) or not _ints(source_labels,-1,len(strings)) or not isinstance(source_replay,list)
                or any(type(value) is not bool for value in source_replay) or not len(sizes)==len(source_labels)==len(source_replay)):
            raise Unsupported('Packing sources')
        offsets=[0]
        for size in sizes:offsets.append(offsets[-1]+size)
        emitted=bytearray(offsets[-1]);member_labels=[];member_replay=[]
    if any(group is not None and not _ints(group,0,len(strings)) for group in groups):raise Unsupported('Exposure groups')
    # OccurrenceItem copies the raw item; groups must be present before those copies.
    for (item,_),group in zip(items,groups):
        if group is not None:item['_concept_exposure_groups']=tuple(strings[index] for index in group)
    width=1+3*config.occurrences+2*config.packed
    batches=[];seen=set();refs=0
    for batch in cells:
        if not isinstance(batch,list) or not 0<len(batch)<=batch_size:raise Unsupported('Batch size')
        members=[]
        if packing is not None:names=[];flags=[];member_labels.append(names);member_replay.append(flags)
        for cell in batch:
            if not isinstance(cell,list) or len(cell) not in ((width,width+1) if config.occurrences else (width,)):raise Unsupported('Member schema')
            index=cell[0]
            if type(index) is not int or not 0<=index<len(items):raise Unsupported('Source index')
            seen.add(index);pair=items[index]
            if config.occurrences:
                segment,position,kind=cell[1],cell[2],cell[3]
                if (type(segment) is not int or type(position) is not int or type(kind) is not int
                        or not 0<=segment<len(strings) or position<0 or not 0<=kind<len(_KINDS)):raise Unsupported('Exposure')
                bucket=None
                if len(cell)==width+1:
                    if (not isinstance(cell[-1],list) or len(cell[-1])!=2 or any(type(v) is not int or v<1 for v in cell[-1])
                            or not config.varies_resolution):raise Unsupported('Exposure bucket')
                    from .bucketing import BucketResolution
                    bucket=BucketResolution(*cell[-1])
                pair=make_occurrence(pair,epoch=epoch,seed=seed,segment=strings[segment],index=position,kind=_KINDS[kind],bucket=bucket)
            if packing is not None:
                rank,member=cell[4],cell[5]
                if type(rank) is not int or type(member) is not int or not 0<=rank<len(sizes) or not 0<=member<sizes[rank]:raise Unsupported('Packed provenance')
                order=offsets[rank]+member
                if emitted[order]:raise Unsupported('Packed provenance')
                emitted[order]=1;label=text(source_labels[rank])
                pair[0]['_concept_tail_provenance']={'batch':rank,'member':member,'label':label,'replay':source_replay[rank],
                    'original_bs':sizes[rank],'source_order':order}
                names.append(label);flags.append(source_replay[rank])
            members.append(pair)
        refs+=len(members)
        if refs>MAX_REFS:raise Unsupported('Reference budget')
        batches.append(members)
    # Refresh-pool items are reachable only through the refresh pass.
    planned=sum(not item.get('_concept_refresh_only') for item,_ in items)
    if len(seen)!=planned or any(items[index][0].get('_concept_refresh_only') for index in seen):raise Unsupported('Source coverage')
    if meta['focus_items']+meta['background_items']!=planned:raise Unsupported('Source coverage')
    if meta['partial_batches']!=sum(len(batch)<batch_size for batch in batches):raise Unsupported('Plan statistics')
    meta=dict(meta,missing_includes=tuple(meta['missing_includes']))
    if packing is None:
        if meta['replay_batches']!=sum(replay):raise Unsupported('Plan statistics')
        return ConceptBatchPlan(batches,labels,replay,**meta)
    stats=packing['stats']
    if (not all(emitted) or stats.get('source_batches')!=len(sizes) or stats.get('execution_batches')!=len(batches)
            or stats.get('sample_count')!=refs):raise Unsupported('Packing statistics')
    labels=[group[0] if len(set(group))==1 else tuple(group) for group in member_labels]
    replay=[all(group) for group in member_replay]
    return ConceptBatchPlan(batches,labels,replay,**meta,tail_packing=stats,member_labels=member_labels,member_replay=member_replay)


def cached_epoch_plan(owner,items,batch_size,config,epoch,seed,*,packing_start_batch=0,build,refresh_carry=None):
    plan=_cached_source_plan(owner,items,batch_size,config,epoch,seed,packing_start_batch,build)
    # Refresh depends on the carried-in gaps, so it runs on the memoized plan rather than inside it.
    if config.refreshed and config.exposure_priority=='off':
        from .concept_batch_order import refresh_concept_plan
        refresh_concept_plan(plan,items,batch_size,config,epoch,seed,refresh_carry)
    return plan


def _cached_source_plan(owner,items,batch_size,config,epoch,seed,packing_start_batch,build):
    extra=dict(refresh=False) if config.refreshed else {}
    compute=lambda:build(items,batch_size,config,epoch,seed,packing_start_batch=packing_start_batch,**extra)
    root=_root(owner,config)
    if root is None:return compute()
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

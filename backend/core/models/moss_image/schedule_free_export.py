"""Separate MOSS Schedule-Free inference artifacts from resumable training y."""
from pathlib import Path
import json
import re
import shutil
import tempfile
import uuid
from time import sleep

KEY='moss_schedule_free_artifact'
FORMAT='moss-schedule-free-artifact-v1'


def read_record(values):
    raw=values.get(KEY)
    if raw is None:return None
    try:record=json.loads(raw)
    except (TypeError,ValueError) as exc:raise ValueError('Invalid MOSS Schedule-Free artifact metadata') from exc
    if (not isinstance(record,dict) or record.get('format')!=FORMAT
            or record.get('weight_mode') not in ('training_y','evaluation_x')
            or not isinstance(record.get('policy'),dict)
            or ('checkpoint_pair' in record and (not isinstance(record['checkpoint_pair'],str)
                or re.fullmatch('[0-9a-f]{32}',record['checkpoint_pair']) is None))):
        raise ValueError('Invalid MOSS Schedule-Free artifact contract')
    return record


def metadata(trainer):
    from .schedule_free import recipe
    policy=recipe(trainer)
    if policy is None:return {}
    source=getattr(trainer,'_moss_sf_export_source',None)
    record=dict(format=FORMAT,weight_mode='training_y' if source is None else 'evaluation_x',policy=policy)
    pair=getattr(trainer,'_moss_sf_checkpoint_pair',None)
    if pair is not None:record['checkpoint_pair']=pair
    if source is not None:record['training_checkpoint']=source
    return {KEY:json.dumps(record,sort_keys=True)}


def refuse_resume(values):
    record=read_record(values)
    if record is not None and record['weight_mode']=='evaluation_x':
        raise ValueError('MOSS Schedule-Free evaluation-x export cannot resume training; select its training-y checkpoint')


def _location(source):
    from core.training.base_trainer import _checkpoint_aux_base
    source=Path(source)
    stem=_checkpoint_aux_base(source)
    if Path(stem).name!=stem or stem in ('','.', '..'):raise ValueError('Invalid MOSS evaluation export name')
    return source.parent/'inference',stem


def _remove_owned(path,root):
    path=Path(path);root=Path(root).resolve()
    if path.is_symlink() or path.resolve().parent!=root:
        raise ValueError('MOSS evaluation cleanup escaped its owned directory')
    if path.exists():shutil.rmtree(path)


def _owned(folder,source):
    try:
        marker=folder/'evaluation.json'
        if marker.is_symlink():return False
        record=json.loads(marker.read_text(encoding='utf-8'))
        return (record.get('format')==FORMAT and record.get('training_checkpoint')==Path(source).name
            and isinstance(record.get('files'),dict)
            and {p.name for p in folder.iterdir()}<=set(record['files'])|{'evaluation.json'})
    except (OSError,ValueError,AttributeError,TypeError):return False


def _replace_directory(source,target):
    for attempt in range(4):
        try:return source.replace(target)
        except PermissionError as error:
            if getattr(error,'winerror',None) not in (5,32,33) or attempt==3:raise
            sleep(.05*2**attempt)


def save(trainer,output_path,write):
    from .schedule_free import selected
    if getattr(trainer,'_moss_sf_evaluation',False):
        raise ValueError('MOSS cannot save training-y while evaluation weights are active')
    if not selected(trainer):return write(Path(output_path))
    sentinel=object();previous=getattr(trainer,'_moss_sf_checkpoint_pair',sentinel)
    trainer._moss_sf_checkpoint_pair=uuid.uuid4().hex
    try:return _save_pair(trainer,output_path,write)
    finally:
        if previous is sentinel:del trainer._moss_sf_checkpoint_pair
        else:trainer._moss_sf_checkpoint_pair=previous


def _save_pair(trainer,output_path,write):
    from .schedule_free import evaluation
    written=write(Path(output_path))
    source=Path(written) if written is not None else Path(output_path)
    from core.training.base_trainer import QUARANTINE_ENTRY_MARKER
    if QUARANTINE_ENTRY_MARKER in source.name:return written
    root,stem=_location(source);root.mkdir(parents=True,exist_ok=True)
    if root.is_symlink():raise ValueError('MOSS inference export directory must not be a symlink')
    target=root/stem
    pending=Path(tempfile.mkdtemp(prefix='.sf-eval-pending-',dir=root))
    backup=None
    try:
        with evaluation(trainer):
            trainer._moss_sf_export_source=source.name
            try:
                result=write(pending/Path(output_path).name)
            finally:
                del trainer._moss_sf_export_source
        entry=Path(result) if result is not None else pending/Path(output_path).name
        if not entry.is_file() or entry.parent.resolve()!=pending.resolve():
            raise ValueError('MOSS evaluation writer did not return its staged artifact')
        manifest=dict(format=FORMAT,entry=entry.name,training_checkpoint=source.name,
            checkpoint_pair=trainer._moss_sf_checkpoint_pair,
            files={p.name:p.stat().st_size for p in pending.iterdir() if p.is_file()})
        (pending/'evaluation.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n',encoding='utf-8')
        if target.exists():
            if target.is_symlink() or target.resolve().parent!=root.resolve() or not _owned(target,source):raise ValueError('Invalid or unowned MOSS inference target')
            backup=root/f'.sf-eval-previous-{uuid.uuid4().hex}'
            _replace_directory(target,backup)
        try:_replace_directory(pending,target)
        except BaseException:
            if backup is not None:_replace_directory(backup,target);backup=None
            raise
        if backup is not None:
            try:_remove_owned(backup,root)
            except OSError as exc:print(f'{trainer.log_prefix} Evaluation export retained its previous backup: {exc}')
            backup=None
        print(f'{trainer.log_prefix} Saved Schedule-Free evaluation weights: {target/entry.name}')
    finally:
        if pending.exists():_remove_owned(pending,root)
    return written


def prune(source):
    root,stem=_location(source)
    target=root/stem
    if root.is_symlink():raise ValueError('MOSS inference cleanup refuses symlink directories')
    if target.exists() and _owned(target,source):_remove_owned(target,root)


def published(source):
    if not Path(source).is_file():return None
    root,stem=_location(source);folder=root/stem
    if root.is_symlink() or folder.is_symlink() or (folder/'evaluation.json').is_symlink() or not (folder/'evaluation.json').is_file():return None
    try:
        record=json.loads((folder/'evaluation.json').read_text(encoding='utf-8'))
        if record.get('format')!=FORMAT or record.get('training_checkpoint')!=Path(source).name:return None
        entry=record.get('entry');files=record.get('files')
        if not isinstance(entry,str) or Path(entry).name!=entry or not isinstance(files,dict) or entry not in files:return None
        if {p.name for p in folder.iterdir()}!=set(files)|{'evaluation.json'}:return None
        for name,size in files.items():
            if (not isinstance(name,str) or Path(name).name!=name or type(size) is not int or size<0
                    or (folder/name).is_symlink() or not (folder/name).is_file() or (folder/name).stat().st_size!=size):return None
        from core.models.common.single_file_format import read_metadata
        metadata=read_record(read_metadata(str(folder/entry)))
        training=read_record(read_metadata(str(source)))
        if (metadata is None or metadata['weight_mode']!='evaluation_x'
                or training is None or training['weight_mode']!='training_y'
                or metadata.get('training_checkpoint')!=Path(source).name):return None
        pairs=[item.get('checkpoint_pair') for item in (training,metadata,record)]
        if any('checkpoint_pair' in item for item in (training,metadata,record)):
            if pairs[0] is None or any(pair!=pairs[0] for pair in pairs):return None
        return dict(path=str(folder.resolve()),filename=stem+'.zip',weight_mode='evaluation_x')
    except (OSError,ValueError,TypeError,AttributeError):return None


def evaluation_entry(source):
    bundle=published(source)
    if bundle is None:raise ValueError('MOSS Schedule-Free has no complete evaluation-x bundle for inference export')
    folder=Path(bundle['path'])
    return folder/json.loads((folder/'evaluation.json').read_text(encoding='utf-8'))['entry']

"""Verified evaluation-x selection for fresh-base materialization."""
import json
from pathlib import Path
from . import schedule_free_export as sf

FORMAT='schedule-free-evaluation-v3'
TRAINING='moss_materialization_training_y'
SELECTION='moss_materialization_evaluation_selection'


def select(source,metadata):
    record=sf.read_record(metadata)
    if record is None:
        if sf.KEY in metadata:raise ValueError('Invalid MOSS Schedule-Free source record')
        return None
    from core.models.common.single_file_format import read_metadata
    requested_mode=record['weight_mode']
    if requested_mode=='evaluation_x':
        name=record.get('training_checkpoint')
        if not isinstance(name,str) or Path(name).name!=name or any(c in name for c in '/\\:'):
            raise ValueError('Schedule-Free evaluation-x requires its training checkpoint identity')
        training=source.parent.parent.parent/name
        if not training.is_file() or sf.evaluation_entry(training).resolve()!=source.resolve():
            raise ValueError('Select a verified Schedule-Free evaluation-x bundle or its training-y checkpoint')
        training_metadata=read_metadata(str(training))
    else:training=source;training_metadata=metadata
    y=sf.read_record(training_metadata)
    if y is None or y['weight_mode']!='training_y':raise ValueError('Schedule-Free materialization requires its training-y checkpoint')
    chosen=sf.evaluation_entry(training).resolve();selected=read_metadata(str(chosen));x=sf.read_record(selected)
    if (x is None or x['weight_mode']!='evaluation_x' or x.get('training_checkpoint')!=training.name or x['policy']!=y['policy']
            or x.get('checkpoint_pair')!=y.get('checkpoint_pair')):
        raise ValueError('Schedule-Free evaluation-x policy or training identity differs')
    for key in ('model_type','step','epoch','moss_image_config','moss_full_dequantized_from_int8'):
        if selected.get(key)!=training_metadata.get(key):raise ValueError('Schedule-Free evaluation-x checkpoint metadata differs: '+key)
    from core.training.moss_full_export import inventory
    y_headers,y_locations,_=inventory(training);x_headers,_,_=inventory(chosen)
    shape=lambda headers:{key:(value['dtype'],value['shape']) for key,value in headers.items()}
    if shape(y_headers)!=shape(x_headers):raise ValueError('Schedule-Free evaluation-x tensor inventory differs')
    selection=dict(training_checkpoint=training.name,evaluation_entry=chosen.relative_to(training.parent).as_posix(),requested_weight_mode=requested_mode)
    training_files={training,*y_locations.values()}
    sidecar=training.with_name(training.name+'.components.json')
    if sidecar.is_file():training_files.add(sidecar)
    return dict(source=chosen,metadata=selected,training_record=training_metadata[sf.KEY],selection=selection,
        training_files=training_files,manifest=chosen.parent/'evaluation.json')


def source_files(plan,files):
    if plan is None:return {path.name:path for path in files}
    result={'evaluation--'+path.name:path for path in files}
    result.update({'training--'+path.name:path for path in plan['training_files']})
    result['evaluation--evaluation.json']=plan['manifest']
    return result


def validate_receipt(value):
    try:
        origin=value['source_execution']
        x=sf.read_record({sf.KEY:origin[sf.KEY]});y=sf.read_record({sf.KEY:origin[TRAINING]})
        selection=json.loads(origin[SELECTION])
        if (not isinstance(selection,dict) or set(selection)!={'training_checkpoint','evaluation_entry','requested_weight_mode'}
                or selection['requested_weight_mode'] not in ('training_y','evaluation_x')
                or x is None or y is None or x['weight_mode']!='evaluation_x' or y['weight_mode']!='training_y'
                or x['policy']!=y['policy'] or x.get('checkpoint_pair')!=y.get('checkpoint_pair')
                or x.get('training_checkpoint')!=selection['training_checkpoint']):raise ValueError()
        training,entry=selection['training_checkpoint'],selection['evaluation_entry']
        if (not isinstance(training,str) or not training or Path(training).name!=training or any(c in training for c in '/\\:')
                or not isinstance(entry,str) or any(c in entry for c in '\\:') or len(entry.split('/'))!=3
                or entry.split('/')[0]!='inference' or any(part in ('','.','..') for part in entry.split('/'))):raise ValueError()
        required={'training--'+training,'evaluation--'+entry.split('/')[-1],'evaluation--evaluation.json'}
        if not required<=set(value['sources']):raise ValueError()
    except (TypeError,ValueError,KeyError) as exc:raise ValueError('Invalid MOSS Schedule-Free materialization receipt') from exc

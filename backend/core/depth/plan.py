"""Validate source-index edits and remap topology boundaries before mutation."""
from copy import deepcopy

from core.rewiring.spec import digest, validate_spec


def _index(value, count, *, boundary=False):
    if type(value) is not int or not 0 <= value < count + int(boundary):
        raise ValueError('Depth indices must be integers in the original block range')
    return value


def stage(spec, index):
    return tuple(r['id'] for r in (spec or {}).get('regions', [])
                 if r['start_block'] <= index < r['end_block'])


def _multiscale(topology, items, architecture, config, count):
    from api.param_defaults import MULTISCALE_REGION_DEFAULTS
    from core.rewiring.multiscale_spec import ARCHITECTURES
    from core.rewiring.spec import OPERATORS
    if not isinstance(items, list) or len(items) > 64:
        raise ValueError('Multiscale conversion requires a bounded region list')
    if not items:
        return deepcopy(topology), []
    if architecture not in ARCHITECTURES:
        raise ValueError('Multiscale conversion requires a native condition port')
    target = deepcopy(topology) if topology is not None else dict(
        schema_version=1, method='residual_delta_unet',architecture=architecture,
        streams=[dict(name='main',block_count=count)],regions=[],
        base_config_sha256=digest(config),block_layout_sha256=digest([dict(name='main',block_count=count)]))
    known = {r['id']:r for r in target['regions']}
    selected, used = [], {r['region'] for r in target.get('multiscale_regions', ())}
    for raw in items:
        if not isinstance(raw,dict) or not {'region'} <= set(raw) or set(raw)-{'region','width','start_block','end_block'}:
            raise ValueError('Multiscale conversion requires region, width and optional interval bounds')
        item = dict(MULTISCALE_REGION_DEFAULTS,**raw)
        if type(item['width']) is not int or not 1 <= item['width'] <= config['dim' if architecture=='moss_image' else 'model_channels']:
            raise ValueError('Multiscale fine width must be within the native stream width')
        name = item['region']
        if not isinstance(name,str) or name in used:
            raise ValueError('Multiscale region IDs must be distinct and not already converted')
        used.add(name)
        start,end = item['start_block'],item['end_block']
        if name not in known:
            if start is None or end is None:
                raise ValueError('New multiscale regions require both interval bounds')
            region = dict(id=name,stream='main',parent=None,start_block=start,end_block=end,
                          down_factor=[2,2],**dict(OPERATORS,up='nearest',position_policy='coarse_integer' if architecture=='moss_image' else 'parent_average'))
            target['regions'].append(region)
            known[name] = region
        elif start is not None or end is not None:
            if (start,end) != (known[name]['start_block'],known[name]['end_block']):
                raise ValueError('Existing multiscale region bounds must remain unchanged')
        selected.append(deepcopy(item))
    target['multiscale_regions'] = list(target.get('multiscale_regions', ())) + [
        dict(region=item['region'],width=item['width']) for item in selected]
    return validate_spec(target), selected


def build_plan(architecture, config, count, operations, topology=None, operators=()):
    from .ports import port_for
    port = port_for(architecture)
    if (not isinstance(operations, dict) or not {'remove', 'insert'} <= set(operations)
            or set(operations)-{'remove', 'insert', 'replace', 'phase_regions', 'multiscale_regions'}):
        raise ValueError('Depth operations require remove/insert and optional replace lists')
    from core.block_ops.ports import normalize
    replaced=normalize(operations.get('replace',[]),architecture,count)
    source_operators=normalize(list(operators),architecture,count)
    removed, insertions = operations['remove'], operations['insert']
    if (not isinstance(removed, list) or any(type(i) is not int for i in removed) or len(removed) != len(set(removed))
            or not isinstance(insertions, list) or len(insertions) > 128):
        raise ValueError('Invalid depth edit lists')
    removed = sorted(_index(i, count) for i in removed)
    if architecture != 'moss_image' and any(item['block'] in removed or item['block'] in {old['block'] for old in operators} for item in replaced):
        raise ValueError('A replacement cannot remove or replace an already converted block')
    if len(removed) == count:
        raise ValueError('Depth conversion must retain at least one original block')
    topology = None if topology is None else validate_spec(topology)
    expanded, multiscale = _multiscale(topology,operations.get('multiscale_regions', []),architecture,config,count)
    selected_regions = {item['region'] for item in multiscale}
    multiscale_windows = [(r['start_block'],r['end_block']-1) for r in (expanded or {}).get('regions', ())
                         if r['id'] in selected_regions]
    phases = operations.get('phase_regions', [])
    if (not isinstance(phases,list) or any(not isinstance(name,str) for name in phases)
            or len(set(phases)) != len(phases)):
        raise ValueError('Phase regions require distinct region IDs')
    available = {r['id'] for r in (topology or {}).get('regions', ())}
    if any(name not in available or name in (topology or {}).get('phase_regions', ()) for name in phases):
        raise ValueError('Phase conversion must select existing pooled regions')
    if topology is not None and topology['streams'] != [{'name': 'main', 'block_count': count}]:
        raise ValueError('Depth port requires one declared main stream')
    entries = []
    inserts = {}
    for item in insertions:
        if not isinstance(item, dict) or set(item) != {'before', 'donor', 'count'}:
            raise ValueError('Insertion requires before, donor and count')
        before = _index(item['before'], count, boundary=True)
        donor = _index(item['donor'], count)
        if type(item['count']) is not int or not 1 <= item['count'] <= 32:
            raise ValueError('Insertion count must be between 1 and 32')
        if stage(topology, before) != stage(topology, donor):
            raise ValueError('Insertion donor must share the target stage contract')
        inserts.setdefault(before, []).extend([donor] * item['count'])
    for index in range(count + 1):
        entries.extend(dict(source=None, donor=donor, anchor=index) for donor in inserts.get(index, ()))
        if index < count and index not in removed:
            entries.append(dict(source=index, donor=None, anchor=index))
    if not removed and not insertions and not replaced and not phases and not multiscale:
        raise ValueError('Depth conversion requires at least one edit')
    if len(entries) > 4096:
        raise ValueError('Converted depth exceeds 4096 blocks')
    mapping = {entry['source']: index for index, entry in enumerate(entries) if entry['source'] is not None}
    target_config = dict(config, **{port.count: len(entries)})
    target_topology = expanded
    if target_topology is not None:
        if phases:target_topology['phase_regions']=sorted(set(topology.get('phase_regions',()))|set(phases))
        for region in target_topology['regions']:
            for key in ('start_block', 'end_block'):
                region[key] = sum(e['anchor'] < region[key] for e in entries)
        target_topology['streams'][0]['block_count'] = len(entries)
        target_topology['base_config_sha256'] = digest(target_config)
        target_topology['block_layout_sha256'] = digest(target_topology['streams'])
        if target_topology['method'] == 'hybrid_unet_ssdit':
            for item in target_topology['refiners']:
                old = item['after_block']
                if old not in mapping:
                    compatible = [i for i in mapping if stage(topology, i) == stage(topology, old)]
                    if not compatible:
                        raise ValueError('Cannot retain a refiner without a compatible stage block')
                    left = [i for i in compatible if i < old]
                    old = max(left) if left else min(compatible)
                item['after_block'] = mapping[old]
            for key, fields in (('skips', ('source_after', 'destination_before')),):
                for item in target_topology[key]:
                    for field in fields:
                        if item[field] not in mapping:
                            raise ValueError('Cannot delete a block owning a hybrid refiner or skip endpoint')
                        item[field] = mapping[item[field]]
            from core.rewiring.hybrid_spec import module_layout
            target_topology['module_layout_sha256'] = digest(module_layout(target_topology))
        target_topology = validate_spec(target_topology)
    windows = []
    for deleted in removed:
        signature=stage(topology,deleted)
        left,right=deleted,deleted
        while left>0 and stage(topology,left-1)==signature:left-=1
        while right+1<count and stage(topology,right+1)==signature:right+=1
        available = [i for i in mapping if left<=i<=right]
        before = [i for i in available if i < deleted]
        after = [i for i in available if i > deleted]
        if not available:
            raise ValueError('Cannot remove every block of a stage')
        lo, hi = (max(before) if before else deleted), (min(after) if after else deleted)
        if windows and lo <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(hi, windows[-1][1]))
        else:
            windows.append((lo, hi))
    if any(stage(topology, lo) != stage(topology, hi) for lo, hi in windows):
        raise ValueError('Local depth repair cannot cross a stage transition')
    for item in replaced:
        if item['block'] not in mapping:raise ValueError('Cannot replace a removed block')
        if not any(lo <= item['block'] <= hi for lo, hi in windows):
            windows.append((item['block'], item['block']))
    if phases:
        windows = [(r['start_block'], r['end_block']-1) for r in topology['regions'] if r['id'] in phases]
        windows.extend((item['block'],item['block']) for item in replaced
                       if not any(lo<=item['block']<=hi for lo,hi in windows))
    if multiscale:
        windows.extend(multiscale_windows)
    old_operators = {item['block']: item for item in operators}
    target_operators = []
    for index, entry in enumerate(entries):
        original = entry['source'] if entry['source'] is not None else entry['donor']
        item = next((item for item in replaced if item['block'] == original), old_operators.get(original))
        if item is not None:
            target_operators.append(dict(item, block=index))
    return dict(version=1, source_operators=source_operators, architecture=architecture, source_count=count, target_count=len(entries),
                source_config=deepcopy(config), target_config=target_config,
                source_topology=topology, target_topology=target_topology,
                entries=entries, removed=removed, replaced=replaced, phase_regions=phases,
                multiscale_regions=multiscale, target_operators=target_operators,
                windows=[list(w) for w in sorted(windows)],
                source_to_target={str(k): v for k, v in mapping.items()})


def parameter_map(plan, source_names, target_names):
    from .ports import port_for
    prefix = port_for(plan['architecture']).blocks + '.'
    mapping = plan['source_to_target']
    result = {}
    for name in source_names:
        if name.startswith('rewiring_multiscale.regions.') and '.steps.' in name:
            stem,tail=name.split('.steps.',1);index,suffix=tail.split('.',1)
            target=mapping.get(index)
            result[name]=None if target is None else f'{stem}.steps.{target}.{suffix}'
        elif name.startswith('rewiring_phase_lift.inputs.'):
            target=mapping.get(name.rsplit('.',1)[1])
            result[name]=None if target is None else f'rewiring_phase_lift.inputs.{target}'
        elif name.startswith(prefix):
            index, suffix = name[len(prefix):].split('.', 1)
            target = mapping.get(index)
            fresh_operator=suffix.startswith('spatial_operator.') and any(item['block']==int(index) for item in plan.get('replaced',()))
            result[name] = None if target is None or fresh_operator else f'{prefix}{target}.{suffix}'
        else:
            result[name] = name
        if result[name] is not None and result[name] not in target_names:
            from core.block_ops.ports import PORTS
            attention = PORTS.get(plan['architecture'], ('',''))[1]
            discarded = plan['architecture'] == 'anima' and any(
                name in {f"{prefix}{item['block']}.{attention}.{suffix}" for suffix in
                    ('q_proj.weight','k_proj.weight','q_norm.weight','k_norm.weight')}
                and item['kind'].endswith('cnn_attention') for item in plan.get('replaced', []))
            if not discarded:
                raise ValueError(f'Depth mapping lost a surviving parameter: {name}')
            result[name] = None
    if len([v for v in result.values() if v is not None]) != len(set(v for v in result.values() if v is not None)):
        raise ValueError('Depth parameter mapping is not one-to-one')
    return result

"""Bounded ridge initialization folded into each replacement's native projection."""
import torch

from core.depth.examples import byte_size, move
from core.depth.fitting import _trace, _check
from core.depth.linear import solve
from core.depth.ports import port_for
from .ports import PORTS


def initialize(teacher, student, plan, training, options, call, *, progress, cancelled):
    port = port_for(plan['architecture'])
    attention = PORTS[plan['architecture']][1]
    device = next(student.parameters()).device
    fitted, records = [], []
    for specification in plan['replaced']:
        source_index = specification['block']
        target_index = plan['source_to_target'][str(source_index)]
        old_block = getattr(teacher, port.blocks)[source_index]
        new_block = getattr(student, port.blocks)[target_index]
        old_attention, new_attention = getattr(old_block, attention), getattr(new_block, attention)
        projection = new_attention.output_proj if plan['architecture'] == 'anima' else new_attention.to_out[0]
        path = 'output_proj' if plan['architecture'] == 'anima' else 'to_out.0'
        samples = []
        with torch.no_grad():
            for row_index, row in enumerate(training):
                _check(cancelled)
                targets = []
                handle = old_attention.register_forward_hook(lambda m,a,y: targets.append(y.detach().float().cpu()))
                try:
                    traces = _trace(teacher, port, row, (source_index, source_index), call,
                        options['max_cache_bytes']-byte_size(training)-byte_size(samples))
                finally:
                    handle.remove()
                if len(targets) != len(traces):
                    raise ValueError('Operator calibration requires one attention call per native block execution')
                for trace, target in zip(traces, targets):
                    args, kwargs = move(trace['args'], device), move(trace['kwargs'], device)
                    actuals = []
                    handle = projection.register_forward_hook(lambda m,a,y: actuals.append(y.detach().float().cpu()))
                    try:
                        call(new_block, args, kwargs)
                    finally:
                        handle.remove()
                    if len(actuals) != 1 or actuals[0].shape != target.shape:
                        raise ValueError('Operator calibration changed the native attention output contract')
                    z, gap = actuals[0].flatten(0,-2), (target-actuals[0]).flatten(0,-2)
                    indices = torch.linspace(0,len(z)-1,min(len(z),options['linear_tokens_per_example'])).long()
                    z, gap = z[indices].clone(), gap[indices].clone()
                    samples.append((z, torch.ones_like(z), gap, 1/max(float(target.square().mean()),1e-8)))
                workspace = 64*projection.out_features**2
                if (byte_size(samples)+workspace+byte_size(training)+byte_size(traces)
                        +byte_size(targets)+byte_size(actuals)>options['max_cache_bytes']):
                    raise ValueError('Operator ridge initialization exceeds the calibration memory budget')
                progress(dict(stage='operator_linear_capture',completed=row_index+1,total=len(training)))
            basis, coefficients, record = solve(samples, options['linear_rank'], options['linear_ridge'],
                options['linear_max_delta_norm'], cancelled=cancelled, progress=progress)
            for name in ('weight','bias'):
                parameter = getattr(projection,name)
                if parameter is None:
                    continue
                value = parameter.detach().float().cpu()
                matrix = value if name == 'weight' else value[:,None]
                value = value + (coefficients.T@(basis.T@matrix)).reshape_as(value)
                if not torch.isfinite(value).all():
                    raise ValueError('Nonfinite replacement projection')
                if parameter.dtype == torch.bfloat16 and options['stochastic_rounding']:
                    from core.training.optimizers.stochastic_rounding import copy_stochastic_bf16
                    copy_stochastic_bf16(parameter,value.to(device))
                else:
                    parameter.copy_(value.to(parameter))
                fitted.append(f'{port.blocks}.{target_index}.{attention}.{path}.{name}')
        record.update(block=source_index,kind=specification['kind'],tokens=sum(len(s[0]) for s in samples))
        records.append(record)
    plan['operator_linear_folds'] = records
    return fitted

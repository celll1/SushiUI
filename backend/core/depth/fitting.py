"""Local interval compression followed by native prediction distillation."""
import inspect
import math

import torch

from core.rewiring.fitting import InitializationCancelled
from .examples import byte_size, evaluate, move, prediction
from .ports import port_for


def _check(cancelled):
    if cancelled():
        raise InitializationCancelled('Depth conversion cancelled')


def _local_safe(plan, window):
    if plan.get('multiscale_regions') or (plan.get('source_topology') or {}).get('multiscale_regions'):
        return False
    if plan.get('phase_regions') or (plan.get('source_topology') or {}).get('phase_regions'):
        return False
    spec = plan['source_topology'] or {}
    lo, hi = window
    return not (any(lo <= r['after_block'] < hi for r in spec.get('refiners', ()))
                or any(lo <= r[key] <= hi for r in spec.get('skips', ())
                       for key in ('source_after', 'destination_before')))


def _trace(teacher, port, row, window, call, max_bytes):
    lo, hi = window
    blocks = getattr(teacher, port.blocks)
    traces, pending = [], []

    def begin(module, args, kwargs):
        pending.append(dict(args=move(args, 'cpu', detach=True), kwargs=move(kwargs, 'cpu', detach=True)))

    def end(module, args, kwargs, output):
        if not pending:
            raise ValueError('Depth interval exit has no matching entry')
        item = pending.pop()
        item['target'] = prediction(output).detach().cpu().clone()
        traces.append(item)
        if byte_size(traces) > max_bytes:
            raise ValueError('Local hidden-state calibration exceeds the CPU memory budget')

    handles = [blocks[lo].register_forward_pre_hook(begin, with_kwargs=True),
               blocks[hi].register_forward_hook(end, with_kwargs=True)]
    try:
        device = next(teacher.parameters()).device
        with torch.no_grad():
            call(teacher, move(row['args'], device), move(row['kwargs'], device))
    finally:
        for handle in handles:
            handle.remove()
    if pending or not traces:
        raise ValueError('Depth calibration did not execute a complete interval')
    return traces


def fit(teacher, student, plan, training, holdout, options, call, *, progress=lambda event: None,
        cancelled=lambda: False, rollout_provider=None,phase_start=None):
    """Both models are caller-owned; only the private student's native blocks are fitted."""
    if not training or not holdout:
        raise ValueError('Depth conversion requires separate fit and holdout native examples')
    if {r.get('prompt') for r in training} & {r.get('prompt') for r in holdout}:
        raise ValueError('Depth holdout prompts must be disjoint from fitting prompts')
    port = port_for(plan['architecture'])
    flags = [(p, p.requires_grad) for p in teacher.parameters()]
    modes = [(m, m.training) for m in teacher.modules()]
    student_flags = [(p, p.requires_grad) for p in student.parameters()]
    device = next(student.parameters()).device
    rng = torch.Generator().manual_seed(options['seed'])
    fitted = set()
    baseline = evaluate(student, holdout, call)
    plan['metrics'] = dict(before=baseline)
    trace_cache = {}
    selection = None
    try:
        teacher.eval().requires_grad_(False)
        student.eval().requires_grad_(False)
        if not plan['removed'] and not plan.get('replaced') and not plan.get('phase_regions') and not plan.get('multiscale_regions'):
            plan['metrics']['after'] = baseline
            plan['fitted_parameters'] = []
            _accept(baseline, options)
            return plan
        method = options['compensation']
        if method in ('linear_fold', 'none'):
            if method == 'linear_fold':
                from .linear import compensate
                linear_options = dict(options, max_cache_bytes=options['max_cache_bytes']-byte_size(holdout))
                compensate(teacher, student, plan, training, linear_options, call, progress=progress, cancelled=cancelled)
            else:
                plan['fitted_parameters'] = []
            metrics = evaluate(student, holdout, call)
            plan['metrics']['after'] = metrics
            _accept(metrics, options)
            return plan
        if method != 'neighbor':
            raise ValueError('Unknown depth compensation method')
        from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
        if plan.get('replaced') and options.get('operator_linear',DEPTH_CONVERSION_DEFAULTS['operator_linear']):
            from core.block_ops.calibration import initialize
            operator_options = dict(options, max_cache_bytes=options['max_cache_bytes']-byte_size(holdout))
            fitted.update(initialize(teacher, student, plan, training, operator_options, call,
                progress=progress, cancelled=cancelled))
            if plan.get('phase_regions'):
                plan['metrics']['after_linear'] = evaluate(student,holdout,call)
        if options.get('keep_best', DEPTH_CONVERSION_DEFAULTS['keep_best']):
            from .selection import FitSelection, split
            training, selection_rows, reused = split(training)
            def selection_call(model, args, kwargs):
                _check(cancelled)
                return call(model, args, kwargs)
            selection = FitSelection(student, selection_rows, selection_call)
            plan['fit_selection'] = dict(rows=len(selection_rows), reused_single_example=reused,
                                         source='fitting_prompts_only')
        blocks = getattr(student, port.blocks)
        local_windows = [w for w in plan['windows'] if _local_safe(plan, w)]
        total_updates = 0
        for phase, updates in (('local', options['local_updates']), ('global', options['global_updates'])):
            if not updates:
                continue
            if phase == 'local' and not local_windows:
                phase = 'global_fallback'
            if phase_start is not None:phase_start(phase)
            active = set(range(len(blocks))) if phase != 'local' and options['global_scope']=='all' else {
                index for index, entry in enumerate(plan['entries'])
                if any(lo <= entry['anchor'] <= hi for lo, hi in (local_windows if phase=='local' else plan['windows']))}
            if plan.get('phase_regions') and not plan['removed'] and options['global_scope']!='all':active={plan['source_to_target'][str(item['block'])] for item in plan.get('replaced',())}
            student.requires_grad_(False)
            parameters = []
            for index in sorted(active):
                if not plan['removed'] and plan.get('replaced') and options['global_scope']!='all':
                    from core.block_ops.calibration import attention_parameters
                    selected=attention_parameters(blocks[index])
                    for p in selected:p.requires_grad_(True)
                    parameters.extend(selected)
                else:
                    blocks[index].requires_grad_(True)
                    parameters.extend(blocks[index].parameters())
            if plan.get('phase_regions'):
                gates = getattr(student, 'rewiring_phase_lift')
                gates.requires_grad_(True)
                parameters.extend(gates.parameters())
            compact = getattr(student,'rewiring_multiscale',None)
            if compact is not None:
                compact.requires_grad_(True)
                parameters.extend(compact.parameters())
            if any(p.dtype==torch.float16 for p in parameters):
                raise ValueError('Depth fitting requires FP32 or BF16 weights; promote FP16 weights before fitting')
            parameter_ids = {id(p) for p in parameters}
            fitted.update(name for name, p in student.named_parameters() if id(p) in parameter_ids)
            if selection is not None:
                selection.track(parameters)
            if options['stochastic_rounding'] and any(p.dtype == torch.bfloat16 for p in parameters):
                from .repair_optimizer import StochasticAdamW
                optimizer=StochasticAdamW(parameters,lr=options['learning_rate'],weight_decay=options['weight_decay'])
            else:
                optimizer = torch.optim.AdamW(parameters, lr=options['learning_rate'], weight_decay=options['weight_decay'],foreach=False)
            rows = list(training)
            for step in range(updates):
                _check(cancelled)
                if phase == 'global' and step == updates // 2 and rollout_provider is not None:
                    extra = rollout_provider(student)
                    if not extra or {r.get('prompt') for r in extra} & {r.get('prompt') for r in holdout}:
                        raise ValueError('Student rollout examples must use fitting prompts only')
                    if selection is not None:
                        reserved = {(r.get('prompt'),r.get('ordinal')) for r in selection.rows}
                        extra = [r for r in extra if (r.get('prompt'),r.get('ordinal')) not in reserved]
                    if byte_size(rows)+byte_size(extra)+byte_size(holdout)>options['max_cache_bytes']:
                        raise ValueError('Student rollouts exceed the calibration CPU memory budget')
                    rows.extend(extra)
                    plan['student_rollout_examples'] = len(extra)
                index = int(torch.randint(len(rows), (1,), generator=rng))
                row = rows[index]
                optimizer.zero_grad(set_to_none=True)
                if phase == 'local':
                    window = local_windows[step % len(local_windows)]
                    key = (index, tuple(window))
                    if key not in trace_cache:
                        remaining=options['max_cache_bytes']-byte_size(training)-byte_size(holdout)
                        traces = _trace(teacher, port, row, window, call, remaining)
                        if byte_size(trace_cache) + byte_size(traces) > remaining:
                            trace_cache.clear()
                        trace_cache[key] = traces
                    traces = trace_cache[key]
                    item = traces[step % len(traces)]
                    args, kwargs = move(item['args'], device), move(item['kwargs'], device)
                    bound = inspect.signature(getattr(teacher, port.blocks)[window[0]].forward).bind(*args, **kwargs)
                    if port.state_argument not in bound.arguments:
                        raise ValueError('Native local interval state argument is missing')
                    hidden = bound.arguments[port.state_argument]
                    for position, entry in enumerate(plan['entries']):
                        if window[0] <= entry['anchor'] <= window[1]:
                            bound.arguments[port.state_argument] = hidden
                            hidden = prediction(call(blocks[position], (), dict(bound.arguments)))
                    actual, target = hidden, item['target'].to(device)
                else:
                    actual = prediction(call(student, move(row['args'], device), move(row['kwargs'], device)))
                    target = row['target'].to(device)
                if actual.shape != target.shape:
                    raise ValueError('Depth fitting target layout changed')
                loss = (actual.float() - target.float()).square().mean()/target.float().square().mean().clamp_min(1e-8)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite depth distillation loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, options['clip_norm'], error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                total_updates += 1
                if selection is not None and (total_updates % options.get('selection_interval',
                        DEPTH_CONVERSION_DEFAULTS['selection_interval']) == 0 or step+1 == updates):
                    metrics = selection.consider(total_updates)
                    progress(dict(stage='fit_selection', completed=total_updates,
                                  selected_update=selection.selected_update, metrics=metrics))
                progress(dict(stage=phase, completed=step + 1, total=updates,
                              loss=float(loss.detach()), grad_norm=float(norm)))
            del optimizer
            trace_cache.clear()
        if selection is not None:
            plan['metrics']['last_fit_selection'] = selection.measure()
            selection.restore()
            plan['fit_selection'].update(selection.report())
        plan['fitted_parameters'] = sorted(fitted)
        metrics = evaluate(student, holdout, call)
        plan['metrics']['after'] = metrics
        progress(dict(stage='heldout_validation',completed=1,total=1,metrics=metrics))
        _accept(metrics, options)
        return plan
    finally:
        trace_cache.clear()
        for p, flag in flags:
            p.requires_grad_(flag)
        for m, mode in modes:
            m.training = mode
        for p, flag in student_flags:
            p.grad = None
            p.requires_grad_(flag)


def _accept(metrics, options):
    if not metrics:
        raise ValueError('Depth conversion has no held-out prediction metrics')
    key,worst=max(metrics.items(),key=lambda item:item[1]['relative_rms'])
    if not math.isfinite(worst['relative_rms']) or worst['relative_rms']>options['max_relative_rms']:
        raise ValueError(f"Depth conversion exceeded held-out prediction tolerance: {key} relative RMS "
                         f"{worst['relative_rms']:.6g} > {options['max_relative_rms']:.6g}; source is unchanged")

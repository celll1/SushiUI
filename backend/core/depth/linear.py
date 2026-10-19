"""Gate-aware ridge compensation folded into native terminal output projections."""
import inspect

import torch

from .examples import byte_size, move, prediction
from .plan import stage
from .ports import port_for


def intervals(plan, *, following=False):
    """Each contiguous removal owns one existing terminal projection in its stage."""
    removed = plan['removed']
    groups = []
    for index in removed:
        if groups and index == groups[-1][-1] + 1:
            groups[-1].append(index)
        else:
            groups.append([index])
    result = []
    for group in groups:
        lo, hi = group[0], group[-1]
        signature = stage(plan['source_topology'], lo)
        if any(stage(plan['source_topology'], i) != signature for i in group):
            raise ValueError('Analytical folding cannot cross a stage transition')
        survivors = [int(i) for i in plan['source_to_target']
                     if stage(plan['source_topology'], int(i)) == signature]
        anchor = lo - 1 if lo - 1 in survivors else hi + 1
        if anchor not in survivors:
            raise ValueError('Analytical folding needs an adjacent surviving block in the same stage')
        window = (min(lo, anchor), max(hi, anchor))
        if any(window[0] <= e['anchor'] <= window[1] for e in plan['entries'] if e['source'] is None):
            raise ValueError('Analytical folding cannot include an inserted block in its interval')
        from .fitting import _local_safe
        if not _local_safe(plan, window):
            raise ValueError('Analytical folding cannot cross hybrid refiners or skip endpoints')
        if any(anchor == item[2] for item in result):
            raise ValueError('Analytical removal intervals cannot share a folded projection')
        result.append((*window, anchor))
    if not following:
        return result
    anchors = {item[2] for item in result}
    expanded = []
    for lo, hi, anchor in result:
        expanded.append((lo, hi, anchor))
        after = hi + 1
        if (str(after) in plan['source_to_target'] and after not in anchors
                and stage(plan['source_topology'], after) == stage(plan['source_topology'], anchor)
                and _local_safe(plan, (lo, after))
                and not any(lo <= e['anchor'] <= after for e in plan['entries'] if e['source'] is None)):
            expanded.append((lo, after, after))
            anchors.add(after)
    return expanded


def solve(samples, rank, ridge, max_delta_norm, *, cancelled=lambda: False, progress=lambda event: None):
    """Solve gated channel-wise ridge systems; never divide targets by small gates."""
    from .fitting import _check
    width = samples[0][0].shape[-1]
    rank = min(rank, width)
    covariance = torch.zeros(width, width, dtype=torch.float64)
    for z, gate, delta, weight in samples:
        covariance.addmm_(z.double().T, z.double(), alpha=weight)
    _, vectors = torch.linalg.eigh(covariance)
    basis = vectors[:, -rank:].clone()
    del covariance, vectors
    features = [(z.double() @ basis, gate, delta, weight) for z, gate, delta, weight in samples]
    coefficients = torch.empty(rank, width, dtype=torch.float64)
    identity = torch.eye(rank, dtype=torch.float64)
    for start in range(0, width, 16):
        _check(cancelled)
        end = min(width, start + 16)
        gram = torch.zeros(end-start, rank, rank, dtype=torch.float64)
        rhs = torch.zeros(rank, end-start, dtype=torch.float64)
        for h, gate, delta, weight in features:
            g = gate[:, start:end].double()
            d = delta[:, start:end].double()
            if torch.equal(g, g[:1].expand_as(g)):
                gram += g[0, :, None, None].square() * (h.T @ h)[None] * weight
            else:
                for offset in range(0, len(h), 256):
                    a = h[offset:offset+256]
                    gram += torch.einsum('nr,nc,ns->crs', a, g[offset:offset+256].square(), a) * weight
            rhs.addmm_(h.T, g*d, alpha=weight)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
        gram += (ridge * scale)[:, None, None] * identity
        coefficients[:, start:end] = torch.linalg.solve(gram, rhs.T[..., None]).squeeze(-1).T
        progress(dict(stage='linear_solve', completed=end, total=width))
    norm = float(torch.linalg.svdvals(coefficients)[0])
    coefficients *= min(1., max_delta_norm / max(norm, 1e-30))
    if not torch.isfinite(coefficients).all():
        raise ValueError('Analytical depth compensation produced nonfinite coefficients')
    return basis.float(), coefficients.float(), dict(rank=rank, unclipped_delta_norm=norm,
        delta_norm=min(norm, max_delta_norm), ridge=ridge)


def compensate(teacher, student, plan, training, options, call, *, progress, cancelled):
    from .fitting import _trace, _check
    port = port_for(plan['architecture'])
    source_blocks = getattr(teacher, port.blocks)
    target_blocks = getattr(student, port.blocks)
    windows = intervals(plan, following=options['linear_following'])
    # Validate every folding contract before changing any private weights.
    for _, _, anchor in windows:
        port.linear_projection(target_blocks[plan['source_to_target'][str(anchor)]])
    fitted, records = [], []
    device = next(student.parameters()).device
    budget = options['max_cache_bytes'] - byte_size(training)
    with torch.no_grad():
        for lo, hi, anchor in windows:
            index = plan['source_to_target'][str(anchor)]
            block = target_blocks[index]
            path, projection = port.linear_projection(block)
            width = projection.out_features
            if any(p.dtype == torch.float16 for p in projection.parameters()):
                raise ValueError('Analytical folding requires FP32 or BF16 native weights')
            samples = []
            for row_index, row in enumerate(training):
                _check(cancelled)
                traces = _trace(teacher, port, row, (lo, hi), call, max(1, budget-byte_size(samples)))
                for trace in traces:
                    args, kwargs = move(trace['args'], device), move(trace['kwargs'], device)
                    bound = inspect.signature(source_blocks[lo].forward).bind(*args, **kwargs)
                    bound.apply_defaults()
                    captured = []
                    handle = projection.register_forward_hook(lambda m, a, out: captured.append(out.detach().float().cpu()))
                    try:
                        hidden = bound.arguments[port.state_argument]
                        for position, entry in enumerate(plan['entries']):
                            if lo <= entry['anchor'] <= hi:
                                bound.arguments[port.state_argument] = hidden
                                hidden = prediction(call(target_blocks[position], (), dict(bound.arguments)))
                        actual = hidden.detach().float().cpu()
                    finally:
                        handle.remove()
                    if len(captured) != 1:
                        raise ValueError('Analytical folding requires one terminal projection call per interval')
                    with torch.autocast(device.type, dtype=torch.bfloat16,
                                        enabled=options['precision']=='bf16' and not bound.arguments.get('use_fp32', False)):
                        gate = port.terminal_gate(block, bound.arguments).detach().float().cpu()
                    delta = trace['target'].float() - actual
                    if captured[0].shape != actual.shape or actual.shape[-1] != width:
                        raise ValueError('Analytical terminal projection changed the native hidden layout')
                    gate = gate.expand_as(actual).reshape(-1, width)
                    z, delta = captured[0].reshape(-1, width), delta.reshape(-1, width)
                    indices = torch.linspace(0, len(z)-1, min(len(z), options['linear_tokens_per_example'])).long()
                    weight = 1. / max(float(trace['target'].float().square().mean()), 1e-8)
                    samples.append((z[indices].clone(), gate[indices].clone(), delta[indices].clone(), weight))
                    rank = min(width, options['linear_rank'])
                    workspace = (32*width*width + 8*sum(len(s[0]) for s in samples)*rank
                                 + 16*rank*rank*8 + 32*width*rank)
                    if byte_size(samples) + workspace + byte_size(traces) > budget:
                        raise ValueError('Analytical calibration exceeds its CPU memory budget; reduce tokens or rank')
                progress(dict(stage='linear_capture', completed=row_index+1, total=len(training)))
            basis, coefficients, record = solve(samples, options['linear_rank'], options['linear_ridge'],
                options['linear_max_delta_norm'], cancelled=cancelled, progress=progress)
            tokens = sum(len(s[0]) for s in samples)
            samples.clear()
            _check(cancelled)
            for name in ('weight', 'bias'):
                parameter = getattr(projection, name)
                if parameter is None:
                    continue
                value = parameter.detach().float().cpu()
                delta = coefficients.T @ (basis.T @ value) if name == 'weight' else coefficients.T @ (basis.T @ value[:, None])[:, 0]
                value = value + delta
                if not torch.isfinite(value).all():
                    raise ValueError('Folded native projection has nonfinite weights')
                if parameter.dtype == torch.bfloat16 and options['stochastic_rounding']:
                    from core.training.optimizers.stochastic_rounding import copy_stochastic_bf16
                    copy_stochastic_bf16(parameter, value.to(device))
                else:
                    parameter.copy_(value.to(device=device, dtype=parameter.dtype))
                fitted.append(f'{port.blocks}.{index}.{path}.{name}')
            record.update(source_interval=[lo,hi], source_anchor=anchor, target_block=index,
                          tokens=tokens, folded_projection=path)
            records.append(record)
            progress(dict(stage='linear_fold', completed=len(records), total=len(windows), record=record))
    plan['linear_folds'] = records
    plan['fitted_parameters'] = sorted(fitted)

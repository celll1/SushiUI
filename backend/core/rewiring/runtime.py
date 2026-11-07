"""Residual stream execution with architecture-owned block and position callbacks."""
from __future__ import annotations

import inspect
import torch
import torch.nn.functional as F

from .spec import preview_plan, validate_spec


def run_rewired_stream(hidden, spec, stream, height, width, prefix, context,
                       execute_block, coarse_context, *, grid_groups=1, extensions=None, stop_after=None,
                       preservation=None, auxiliary=None, owner=None, context_image_first=False, context_sequence_axis=None,
                       _parent_active=False, _native_prefix=None, extension_factory=None,
                       detail_condition=None, checkpoint_detail=False, _stage=None):
    """Callbacks own native attention, checkpointing, and block-swap execution."""
    spec = validate_spec(spec)
    grid_parameter = inspect.signature(execute_block).parameters.get('grid')
    accepts_grid = grid_parameter is not None and grid_parameter.kind == inspect.Parameter.KEYWORD_ONLY
    if spec.get('parent_grid') and not _parent_active:
        if owner is None or extensions is not None or stop_after is not None:
            raise ValueError('Native parent grids require their model IO and a complete residual stream')
        from .parent_grid import begin_stream, finish_stream, transport_context
        native_h, native_w = height//grid_groups, width
        module, state, lifted, h, w, fine_prefix = begin_stream(owner, hidden, native_h, native_w, prefix, groups=grid_groups)
        original_context = context

        def parent_context(previous, value, current_h, current_w, current_prefix, **kwargs):
            return transport_context(original_context, native_h, native_w, prefix,
                current_h//grid_groups, current_w, current_prefix, groups=grid_groups, image_first=context_image_first, sequence_axis=context_sequence_axis)

        context = transport_context(context, native_h, native_w, prefix, h, w, fine_prefix,
                                    groups=grid_groups, image_first=context_image_first, sequence_axis=context_sequence_axis)
        output = run_rewired_stream(lifted, spec, stream, h*grid_groups, w, fine_prefix, context,
            execute_block, parent_context, grid_groups=grid_groups, auxiliary=auxiliary,
            _parent_active=True, _native_prefix=prefix, context_sequence_axis=context_sequence_axis, extension_factory=extension_factory, owner=owner,
            detail_condition=detail_condition, checkpoint_detail=checkpoint_detail, context_image_first=context_image_first)
        return finish_stream(module, state, output, native_h, native_w, prefix, h, w, fine_prefix, groups=grid_groups)
    if bool(spec.get('preserve_output')) != (preservation is not None):
        raise ValueError('Output-preserving topology requires its saved region gates')
    detail_gates = getattr(owner, 'rewiring_detail_gates', None)
    if spec.get('detail_skip') == 'adaptive_parent_v1' and detail_gates is None:
        raise ValueError('Adaptive detail skips require their saved structural gates')
    if spec["method"] != "residual_delta_unet":
        raise ValueError("Hybrid topology must execute through its installed learned modules")
    if type(height) is not int or type(grid_groups) is not int or grid_groups < 1 or height % grid_groups:
        raise ValueError("Rewired grid groups must evenly divide the token height")
    preview_plan(spec, height // grid_groups, width)
    declaration = next((s for s in spec["streams"] if s["name"] == stream), None)
    if declaration is None:
        raise ValueError("Unknown rewired stream")
    first, last = (0, declaration['block_count']) if _stage is None else _stage
    if (type(first) is not int or type(last) is not int
            or not 0 <= first < last <= declaration['block_count']):
        raise ValueError('Invalid rewired stage block range')
    if _stage is not None and (spec.get('parent_grid') or spec.get('phase_regions')
                              or preservation is not None or stop_after is not None):
        raise ValueError('Rewired stages require native grids without replay or preservation')
    if stop_after is not None and (type(stop_after) is not int or not 0 <= stop_after < declaration["block_count"]):
        raise ValueError("Invalid encoder replay stop block")
    if (hidden.ndim != 3 or type(prefix) is not int or prefix < 0
            or hidden.shape[1] != prefix + height * width):
        raise ValueError("Rewired stream requires a contiguous token-grid tail")
    callback_args = set(inspect.signature(execute_block).parameters)

    def execute(index, value, current):
        geometry = dict(prefix=prefix, height=height, width=width)
        kwargs={key:item for key,item in geometry.items() if key in callback_args}
        if accepts_grid:kwargs['grid']=(height//grid_groups,width,prefix)
        return execute_block(index, value, current, **kwargs)

    batch, channels = hidden.shape[0], hidden.shape[2]
    if extension_factory is not None:
        if extensions is not None:
            raise ValueError('Choose installed extensions or an extension factory')
        extensions = extension_factory(hidden, height, width, prefix, context,
            execute_block, coarse_context, _parent_active, _native_prefix)
    regions = [r for r in spec["regions"] if r["stream"] == stream]
    from .multiscale import NAME as MULTISCALE_NAME
    multiscale = getattr(owner, MULTISCALE_NAME, None)
    compact_regions = {item['region'] for item in spec.get('multiscale_regions', ())}
    if compact_regions and (multiscale is None or prefix and spec['architecture']!='moss_image' or grid_groups != 1):
        raise ValueError('Multiscale regions require saved modules and an explicit native image condition port')
    starts = {r["start_block"]: r for r in regions}
    stack = []
    for index in range(first, last + int(_stage is not None)):
        while stack and index == stack[-1]["end"]:
            entry = stack.pop()
            saved, low_in = entry["saved"], entry["low_in"]
            phase = 'phase_mean' in entry
            low_out = entry['phase_mean'] if phase else hidden[:, prefix:]
            low_h, low_w = (height//2,width//2) if phase else (height,width)
            delta = (low_out.float() - low_in.float()).transpose(1, 2)
            delta = delta.reshape(batch, channels, grid_groups, low_h // grid_groups, low_w)
            delta = delta.permute(0, 2, 1, 3, 4).reshape(batch * grid_groups, channels, low_h // grid_groups, low_w)
            height, width = entry["grid"]
            mode = entry['region']['up']
            kwargs = dict(align_corners=False) if mode == 'bilinear' else {}
            update = F.interpolate(delta, size=(height // grid_groups, width), mode=mode, **kwargs)
            if extensions is not None:
                update = extensions.up(entry["region"], update)
                phase_up = getattr(extensions, "up_from_coarse", None)
                if phase_up is not None:
                    correction = phase_up(entry["region"], delta, update)
                    if correction is not None:
                        if correction.shape != update.shape:
                            raise ValueError("Coarse up correction changed the restored grid layout")
                        update = update + correction.to(update)
                fusion = getattr(extensions, "boundary_fusion", None)
                if fusion is not None:
                    correction = fusion(entry["region"], saved, low_in, update, height, width)
                    if correction is not None:
                        if correction.shape != update.shape:
                            raise ValueError("Boundary fusion changed the restored grid layout")
                        update = update + correction.to(update)
                feature_fusion = getattr(extensions, "boundary_features", None)
                if feature_fusion is not None:
                    correction = feature_fusion(entry["region"], saved, low_in,
                        low_out, update, height, width)
                    if correction is not None:
                        if correction.shape != update.shape:
                            raise ValueError("Boundary feature fusion changed the restored grid layout")
                        update = update + correction.to(update)
            if spec.get('detail_skip') == 'adaptive_parent_v1':
                fine = saved.transpose(1, 2).reshape(batch, channels, grid_groups, height // grid_groups, width)
                fine = fine.permute(0, 2, 1, 3, 4).flatten(0, 1)
                fh, fw = entry['region']['down_factor']
                coarse = low_out.transpose(1, 2).reshape(batch, channels, grid_groups, height // grid_groups // fh, width // fw)
                coarse = coarse.permute(0, 2, 1, 3, 4).flatten(0, 1)
                update = update + detail_gates.regions[entry['region']['id']](fine, coarse, (fh, fw))
            update = update.reshape(batch, grid_groups, channels, height // grid_groups, width)
            update = update.permute(0, 2, 1, 3, 4).flatten(2).transpose(1, 2)
            if phase:
                from .phase import detail_image
                update = update + detail_image(entry['phase_detail']-entry['phase_initial_detail'],height,width)
            if 'fine_state' in entry:
                stage = multiscale.regions[entry['region']['id']]
                update = update + stage.decode(entry['fine_initial'], entry['fine_state']).to(update)
            text = hidden[:, :prefix]
            if _parent_active:
                from .parent_grid import resize_prefix
                text = entry['prefix_saved']+(resize_prefix(text-entry['prefix_low'], entry['prefix_count'],token_count=_native_prefix)).to(text)
                prefix = entry['prefix_count']
            hidden = torch.cat((text,
                                (saved.float() + update).to(saved.dtype)), dim=1)
            context = entry["context"]
            if preservation is not None:
                gate = preservation.regions[entry['region']['id']]
                if not bool(gate.coarse_only):
                    coarse_auxiliary = auxiliary.capture() if auxiliary is not None else None
                    if auxiliary is not None:
                        auxiliary.restore(entry['auxiliary'])
                    torch.set_rng_state(entry['rng'])
                    if hidden.is_cuda:
                        torch.cuda.set_rng_state(entry['cuda_rng'], hidden.device)
                    teacher = entry['full_hidden']
                    for replay in range(entry['region']['start_block'], entry['end']):
                        teacher = execute(replay, teacher, context)
                    hidden = gate(teacher, hidden)
                    if auxiliary is not None:
                        auxiliary.blend(coarse_auxiliary, gate)
        if index == last:
            break
        region = starts.get(index)
        if region is not None:
            saved = hidden[:, prefix:]
            grid = saved.transpose(1, 2).reshape(batch, channels, grid_groups, height // grid_groups, width)
            grid = grid.permute(0, 2, 1, 3, 4).reshape(batch * grid_groups, channels, height // grid_groups, width)
            factor = tuple(region["down_factor"])
            phase = region['id'] in spec.get('phase_regions', ())
            if phase and ((prefix or _parent_active) and spec['architecture']!='moss_image' or grid_groups != 1):
                raise ValueError('Phase regions require a supported native image condition port')
            if phase:
                from .phase import mean, broadcast, detail_coefficients, detail_image
                packed_mean = mean(saved, height, width)
                pooled = packed_mean.transpose(1,2).reshape(batch, channels, height//2,width//2)
            else:
                pooled = F.avg_pool2d(grid, factor)
            if region["down"] == "rms_pool":
                source_energy = F.avg_pool2d(grid.float().square(), factor).mean(1, keepdim=True)
                pooled_energy = pooled.float().square().mean(1, keepdim=True)
                gain = (source_energy.clamp_min(1e-12) / pooled_energy.clamp_min(1e-12)).sqrt()
                gain = torch.where(pooled_energy > 1e-12, gain, torch.ones_like(gain))
                pooled = (pooled.float() * gain).to(pooled.dtype)
            if extensions is not None:
                pooled = extensions.down(region, grid, pooled)
            low_in = pooled.reshape(batch, grid_groups, channels, height // grid_groups // factor[0], width // factor[1])
            low_in = low_in.permute(0, 2, 1, 3, 4).flatten(2).transpose(1, 2)
            stack.append(dict(end=region["end_block"], saved=saved, low_in=low_in,
                              grid=(height, width), context=context, region=region))
            if region['id'] in compact_regions:
                stage = multiscale.regions[region['id']]
                fine = stage.encode(saved, low_in, height, width)
                stack[-1].update(fine_state=fine, fine_initial=fine)
            text = hidden[:, :prefix]
            if _parent_active:
                from .parent_grid import resize_prefix
                copies = 1 if not _native_prefix else max(1, prefix//_native_prefix)
                new_prefix = _native_prefix*max(1, copies//(factor[0]*factor[1]))
                low_text = resize_prefix(text, new_prefix,token_count=_native_prefix)
                stack[-1].update(prefix_saved=text, prefix_low=low_text, prefix_count=prefix)
                text, prefix = low_text, new_prefix
            if preservation is not None:
                stack[-1].update(full_hidden=hidden, rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(hidden.device) if hidden.is_cuda else None,
                    auxiliary=auxiliary.capture() if auxiliary is not None else None)
            height, width = height // factor[0], width // factor[1]
            hidden = torch.cat((text, low_in), dim=1)
            kwargs = dict(region=region) if region['position_policy'] == 'parent_average' else {}
            context = coarse_context(context, hidden, height, width, prefix, **kwargs)
            if phase:
                from .parent_grid import transport_context
                entry = stack[-1]
                fine_h,fine_w = entry['grid']
                detail = detail_coefficients(saved,fine_h,fine_w)
                entry.update(phase_mean=low_in, phase_detail=detail, phase_initial_detail=detail,phase_prefix=prefix,phase_text=text)
                context = transport_context(context,height,width,prefix,fine_h,fine_w,prefix,image_first=context_image_first,sequence_axis=context_sequence_axis)
                height,width = fine_h,fine_w
                image = (broadcast(low_in,height,width).float()+detail_image(detail,height,width)).to(saved.dtype)
                hidden = torch.cat((text,image),1)
        if stack and 'phase_mean' in stack[-1]:
            from .phase import execute as execute_phase
            module = getattr(owner, 'rewiring_phase_lift', None)
            if module is None:
                raise ValueError('Phase-lift region requires its saved input gates')
            hidden = execute_phase(stack[-1],index,context,execute,extensions,module)
            if index == stop_after:
                raise ValueError('Phase regions cannot stop before restoring their boundary')
            continue
        if extensions is not None:
            hidden = extensions.before(index, hidden, prefix, height, width)
        compact = stack[-1] if stack and 'fine_state' in stack[-1] else None
        if compact is not None:
            stage = multiscale.regions[compact['region']['id']]
            image = stage.down(index, hidden[:,prefix:], compact['fine_state'], checkpoint=checkpoint_detail)
            hidden = torch.cat((hidden[:,:prefix],image),1)
        hidden = execute(index, hidden, context)
        if hidden.shape != (batch, prefix + height * width, channels):
            raise ValueError("Block changed the declared stream token layout")
        if extensions is not None:
            hidden = extensions.after(index, hidden, prefix, height, width)
        if compact is not None:
            compact['fine_state'] = stage.step(index, compact['fine_state'], hidden[:,prefix:],
                detail_condition, checkpoint=checkpoint_detail)
        if index == stop_after:
            if compact is not None:
                raise ValueError('Multiscale regions cannot stop before restoring their boundary')
            return hidden
    if stack:
        raise RuntimeError("Rewired stream did not restore its original grid")
    return hidden

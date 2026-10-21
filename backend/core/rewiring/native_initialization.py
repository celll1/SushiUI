"""Offline output calibration with transactional candidate and replay state."""
from contextlib import contextmanager
import math

import torch

from .fitting import FitExample, InitializationCancelled
from .spec import validate_spec


def protected_spec(spec):
    value = validate_spec(spec)
    if value.get('token_lift') or value.get('parent_grid'):
        raise ValueError('Native preservation requires the original independent token grid')
    if not value['regions']:
        raise ValueError('Native preservation requires at least one pooled region')
    return validate_spec(dict(value, preserve_output='gated_teacher_v1'))


@contextmanager
def coarse_execution(model):
    """An offline student pass must not accidentally fit its replayed teacher."""
    previous = [(gate, bool(gate.coarse_only)) for module in model.modules()
                if (preservation := getattr(module, 'rewiring_preservation', None)) is not None
                for gate in preservation.regions.values()]
    try:
        for gate, _ in previous:
            gate.coarse_only.fill_(True)
        yield
    finally:
        for gate, value in previous:
            gate.coarse_only.fill_(value)


def calibrate_native_unet(model, examples, held_out, predict, *,
                          parameters, updates, learning_rate, max_relative_rms,
                          accept_rollout, cancelled=None, progress=None,
                          optimizer_factory=None, review_candidate=None, prediction_transform=None,
                          reference_model=None, reference_predict=None, output_contract=None):
    """Fit a caller-owned isolated candidate; failure restores weights and replay.

    ``predict(model, args, kwargs)`` returns the architecture's physical prediction.
    Calibration and held-out examples must be distinct native (x_t,t,conditioning)
    records. A mandatory caller-owned rollout check compares cached original
    generations; no source model, target latent or teacher output enters inference.
    """
    explicit = reference_model is not None
    if explicit:
        if (reference_model is model or not isinstance(reference_model, torch.nn.Module)
                or not callable(reference_predict) or not isinstance(output_contract, str)
                or not output_contract.strip()):
            raise ValueError('Explicit calibration requires an independent source, predictor and physical output contract')
    elif reference_predict is not None or output_contract is not None:
        raise ValueError('A source predictor and output contract require an explicit reference model')
    declaration = getattr(model, '_residual_unet_spec', None)
    spec = validate_spec(declaration) if declaration is not None else {}
    if not explicit:
        if spec.get('token_lift') or spec.get('parent_grid') or not spec.get('regions'):
            raise ValueError('Install an independent native pooled topology before calibration')
        if any(getattr(module, '_block_operators', None) or getattr(module, '_depth_conversion', None)
               for module in model.modules()):
            raise ValueError('Operator/depth changes require an explicit unconverted reference model')
    protected_owners = []
    for module in model.modules():
        replay = bool((getattr(module, '_residual_unet_spec', None) or {}).get('preserve_output'))
        if replay != (getattr(module, 'rewiring_preservation', None) is not None):
            raise ValueError('Declared replay must match the installed preservation parameters')
        if replay:protected_owners.append(module)
    protected = bool(protected_owners)
    offloaders = [getattr(module, key, None)
        for network in (model, reference_model) if network is not None
        for module in network.modules() for key in ('_block_offloader', '_layer_offload_conductor')]
    if any(value is not None and not getattr(value, '_closed', False) for value in offloaders):
        raise ValueError('Native initialization requires resident blocks')
    if type(updates) is not int or updates < 1:
        raise ValueError('Native initialization requires a positive update count')
    if (isinstance(learning_rate, bool) or not math.isfinite(learning_rate) or learning_rate <= 0
            or max_relative_rms is not None and (isinstance(max_relative_rms, bool)
                or not math.isfinite(max_relative_rms) or max_relative_rms <= 0)):
        raise ValueError('Initialization rates and acceptance bounds must be finite and positive')
    if not callable(accept_rollout):
        raise ValueError('Native initialization requires an independent generation acceptance callback')
    examples, held_out, parameters = tuple(examples), tuple(held_out), tuple(parameters)
    if (not examples or not held_out or any(not isinstance(e, FitExample) or e.target is not None
            for e in (*examples, *held_out)) or {id(e) for e in examples} & {id(e) for e in held_out}):
        raise ValueError('Use disjoint fit and held-out native inputs without supplied teacher targets')
    owned = {id(p) for p in model.parameters()}
    selected = {id(p) for p in parameters}
    if not selected or len(selected) != len(parameters) or not selected <= owned:
        raise ValueError('Initialization parameters must be distinct parameters of the candidate')
    if any(p.dtype not in (torch.float32, torch.bfloat16) for p in parameters):
        raise ValueError('Output calibration requires FP32 or BF16 selected weights')
    if explicit:
        storage = lambda p: (p.device, p.untyped_storage().data_ptr())
        writable = {storage(p) for p in parameters if p.numel()}
        if any(storage(p) in writable for p in (*reference_model.parameters(), *reference_model.buffers()) if p.numel()):
            raise ValueError('Reference weights must not alias selected candidate storage')
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError('Initialize at an optimizer boundary without pending gradients')
    if protected and any(bool(g.coarse_only) or float(g.gate.detach()) != 0
                         for module in protected_owners for g in module.rewiring_preservation.regions.values()):
        raise ValueError('Fresh native preservation requires unretired zero gates')
    snapshot = [(p, p.detach().cpu().clone()) for p in parameters]
    preservation_snapshots = [(module.rewiring_preservation,
        {key: value.detach().cpu().clone() for key,value in module.rewiring_preservation.state_dict().items()})
        for module in protected_owners]
    flags = [(p, p.requires_grad) for p in model.parameters()]
    modes = [(module, module.training) for module in model.modules()]
    reference_modes = [] if not explicit else [(module,module.training) for module in reference_model.modules()]
    devices = sorted({p.device.index for network in (model,reference_model) if network is not None
        for p in (*network.parameters(),*network.buffers()) if p.is_cuda})
    accepted, records = False, []

    def check_cancel():
        if cancelled is not None and cancelled():
            raise InitializationCancelled('Native U-Net calibration cancelled')

    def prediction(value):
        if isinstance(value, torch.Tensor):
            if not value.is_floating_point():
                raise ValueError('Output calibration requires floating predictions')
            return value
        from core.depth.examples import prediction as extract
        return extract(value)

    def evaluate(items):
        values = []
        with torch.no_grad():
            for example, target in items:
                check_cancel()
                actual = prediction(predict(model, example.args, example.kwargs)).float()
                if actual.shape != target.shape or not torch.isfinite(actual).all():
                    raise ValueError('Native calibration predictions must remain finite and match the target')
                error = (actual.double()-target.to(actual.device).double()).square().mean()
                energy = target.double().square().mean().clamp_min(1e-12)
                values.append(float((error/energy).sqrt()))
        return values

    try:
        with torch.random.fork_rng(devices=devices):
            model.eval()
            if explicit:reference_model.eval()
            for p in model.parameters():
                p.requires_grad_(id(p) in selected)
            # Capture all references before changing any shared native weight.
            owners = [] if explicit else [(module, module._residual_unet_spec) for module in model.modules()
                      if getattr(module, '_residual_unet_spec', None) is not None]
            for module, _ in owners:
                module._residual_unet_spec = None
            try:
                with torch.no_grad():
                    for example in (*examples, *held_out):
                        check_cancel()
                        output = (reference_predict(reference_model, example.args, example.kwargs) if explicit
                                  else predict(model, example.args, example.kwargs))
                        target = prediction(output).detach().float().cpu().clone()
                        if not target.numel():
                            raise ValueError('Original native prediction is empty')
                        if not torch.isfinite(target).all():
                            raise ValueError('Original native prediction is nonfinite')
                        records.append((example, target))
            finally:
                for module, original in owners:
                    module._residual_unet_spec = original
            if {id(p) for p in model.parameters()} != owned:
                raise ValueError('Topology callback replaced candidate parameters during calibration')
            fit, validation = records[:len(examples)], records[len(examples):]
            with coarse_execution(model):
                before = evaluate(validation)
                if optimizer_factory is None:
                    factory = torch.optim.AdamW
                    if any(p.dtype == torch.bfloat16 for p in parameters):
                        from core.depth.repair_optimizer import StochasticAdamW
                        factory = StochasticAdamW
                    optimizer = factory(parameters, lr=learning_rate, weight_decay=0)
                else:optimizer = optimizer_factory(parameters, learning_rate)
                if not isinstance(optimizer, torch.optim.Optimizer):
                    raise ValueError('Native calibration requires a fresh torch optimizer')
                optimizer_ids = [id(p) for group in optimizer.param_groups for p in group['params']]
                if (optimizer.state or len(optimizer_ids) != len(selected) or set(optimizer_ids) != selected
                        or any(group['lr'] != learning_rate for group in optimizer.param_groups)):
                    raise ValueError('Native calibration requires a fresh optimizer owning exactly the selected parameters')
                for index in range(updates):
                    check_cancel()
                    example, target = fit[index % len(fit)]
                    optimizer.zero_grad(set_to_none=True)
                    actual = prediction(predict(model, example.args, example.kwargs))
                    if actual.shape != target.shape:
                        raise ValueError('Student and native target shapes differ')
                    reference = target.to(actual.device)
                    if prediction_transform is None:
                        loss = (actual.float()-reference).square().mean()
                    else:
                        student, teacher = prediction_transform(actual.float()), prediction_transform(reference)
                        if student.shape != teacher.shape or not student.numel():
                            raise ValueError('Transformed native prediction shapes must match and be nonempty')
                        loss = (student-teacher).square().mean()
                    if not torch.isfinite(loss):
                        raise ValueError('Native U-Net initialization loss is nonfinite')
                    loss.backward(inputs=parameters)
                    torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                    optimizer.step()
                    if any(not torch.isfinite(p).all() for p in parameters):
                        raise ValueError('Nonfinite fitted native weights')
                    if progress is not None:
                        progress(dict(update=index+1, updates=updates, loss=float(loss.detach())))
                optimizer.zero_grad(set_to_none=True)
                del optimizer, actual, loss, reference
                if prediction_transform is not None:del student, teacher
                after = evaluate(validation)
                prediction_accepted = max_relative_rms is None or max(after) <= max_relative_rms
                if review_candidate is not None:
                    review_candidate(model, dict(before=before, after=after, prediction_accepted=prediction_accepted))
                check_cancel()
                rollout_accepted = bool(accept_rollout(model)) if prediction_accepted else False
                check_cancel()
            if prediction_accepted and rollout_accepted:
                if protected:
                    from .preservation import retire_teacher
                    for module in protected_owners:
                        retire_teacher(module)
                check_cancel()
                accepted = True
            return dict(accepted=accepted, updates=updates, held_out_before=before, held_out_after=after,
                        max_relative_rms=max_relative_rms, rollout_accepted=rollout_accepted,
                        runtime_teacher=protected and not accepted, source_weights_restored=not accepted,
                        candidate_weights_restored=not accepted,
                        topology_restored=False, approximate_output=True,
                        reference='explicit_source' if explicit else 'native_topology_bypass',
                        output_contract=output_contract)
    finally:
        if not accepted:
            with torch.no_grad():
                for p, value in snapshot:
                    p.copy_(value.to(p))
                for module, values in preservation_snapshots:
                    module.load_state_dict(values, strict=True)
        for p, flag in flags:
            p.grad = None
            p.requires_grad_(flag)
        for module, training in modes:
            module.training = training
        for module, training in reference_modes:
            module.training = training


def calibrate_architecture_output(model, reference_model, examples, held_out, predict, *,
                                  reference_predict, output_contract, **options):
    """Fit an isolated converted model against source predictions in declared coordinates.

    Callbacks own codec/head/input mappings; equal shapes alone are insufficient.
    Publication and genuinely separate data/generation review remain caller-owned.
    """
    return calibrate_native_unet(model, examples, held_out, predict,
        reference_model=reference_model, reference_predict=reference_predict,
        output_contract=output_contract, **options)

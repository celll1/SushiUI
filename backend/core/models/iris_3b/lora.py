"""Iris adapter targets and request-scoped shared session."""
from contextlib import contextmanager
from core.adapters.groups import declared_groups, group_adapter_tensors
from core.adapters.targets import is_lora_wrappable_linear

TEXT_ADAPTER_CONFIG = "iris_text_adapter_config"


def flatten_to_key(path, component="transformer"):
    prefix = "lora_te1_" if component == "text_encoder" else "lora_unet_"
    if component not in ("transformer", "text_encoder"):
        raise ValueError("Unknown Iris adapter component")
    return prefix + path.replace(".", "__")


def _stem(raw):
    if raw.startswith("lora_unet_"):
        return raw[len("lora_unet_"):].replace("__", ".")
    if raw.startswith("lora_te1_"):
        return "text_encoder." + raw[len("lora_te1_"):].replace("__", ".")
    return None


def normalise_lora_state_dict(raw):
    return group_adapter_tensors(raw, _stem).groups


def declared_branch_count(raw, components=None):
    def selected(stem):
        path = _stem(stem)
        if path is None or components is None:
            return path
        component = "text_encoder" if path.startswith("text_encoder.") else "transformer"
        return path if component in components else None
    return len(declared_groups(raw, selected))


def validate_text_adapter_identity(decoder, metadata):
    import json
    from .text_artifacts import decoder_config
    if decoder is None:
        raise ValueError("Iris text adapters require the loaded Qwen3-VL decoder")
    try:
        recorded = decoder_config(json.loads(metadata[TEXT_ADAPTER_CONFIG]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Iris text adapter requires its decoder configuration") from exc
    if recorded != decoder_config(decoder.config):
        raise ValueError("Iris text adapter decoder configuration does not match")


def validate_text_adapter_resume(trainer, metadata, tensors):
    saved = any(name.startswith("lora_te1_") for name in tensors)
    selected = any(name.startswith("lora_te1_") for name in trainer.lora_layers)
    if saved != selected:
        raise ValueError("Iris text adapter resume component selection does not match this run")
    if TEXT_ADAPTER_CONFIG in metadata and not saved:
        raise ValueError("Iris text adapter configuration has no declared decoder branches")
    if saved:
        validate_text_adapter_identity(trainer.text_encoder, metadata)
        from .relora_artifacts import META_BASE
        if META_BASE in metadata:
            import json
            required = json.loads(metadata[META_BASE])["sha256"]
            if getattr(trainer.text_encoder,"_iris_relora_base_sha256",None) != required:
                raise ValueError("Iris ReLoRA text adapter requires its recorded merged decoder base")


def iter_text_lora_slots(decoder):
    from core.adapters import is_adapter_covered
    for parent, attribute, path in iter_lora_slots(decoder):
        parts = path.split(".")
        if (len(parts) == 4 and parts[0] == "layers" and parts[1].isdigit()
                and parts[2] in ("self_attn", "mlp")
                and (is_lora_wrappable_linear(getattr(parent, attribute))
                     or is_adapter_covered(getattr(parent, attribute)))):
            yield parent, attribute, path


def iter_lora_slots(model):
    from core.adapters import is_adapter_covered
    def visit(module,prefix):
        for attribute,child in module.named_children():
            path=f"{prefix}.{attribute}" if prefix else attribute
            # Shared modulation cores have hidden aliases; replacing only the owner is unsafe.
            if path in {"modulation_cores", "rewiring_modules", "iris_partition_global_adapter", "_iris_partition_global_delta"}:continue
            if is_lora_wrappable_linear(child) or is_adapter_covered(child):
                yield module,attribute,path
            else:
                yield from visit(child,path)
    yield from visit(model,"")


@contextmanager
def generation_adapters(model,configs,*,resolve_path,warn=None,decoder=None,encoder=None,image_prefix=True):
    from core.adapters import (AdapterComponent,AdapterSession,AdapterIncompatible,
        PreparedBranch,SHAPE_MISMATCH,build_adapter_branch,lora_branch_dtype)
    def prepare(file):
        if file.metadata.get("model_type")!="iris_3b":
            raise AdapterIncompatible("Iris adapters require model_type=iris_3b metadata")
        from .reference_adapters import validate_generation
        try:validate_generation(encoder,file.metadata,image_prefix=image_prefix)
        except ValueError as exc:raise AdapterIncompatible(str(exc)) from exc
        from .relora_artifacts import META_BASE,resolve_base
        if META_BASE in file.metadata:
            resolve_base(file.path,file.metadata)
            import json
            required=json.loads(file.metadata[META_BASE])["sha256"]
            if getattr(model,"_iris_relora_base_sha256",None)!=required:
                raise AdapterIncompatible("Iris ReLoRA adapter requires its recorded merged base checkpoint")
        if file.apply_to_text_encoder and any(key.startswith("lora_te1_") for key in file.tensors):
            try:
                validate_text_adapter_identity(decoder,file.metadata)
                if META_BASE in file.metadata and getattr(decoder,"_iris_relora_base_sha256",None) != required:
                    raise ValueError("Iris ReLoRA text adapter requires its recorded merged decoder base")
            except ValueError as exc:
                raise AdapterIncompatible(str(exc)) from exc
        return normalise_lora_state_dict(file.tensors)
    def build(request):
        path = "text_encoder." + request.module_path if request.component == "text_encoder" else request.module_path
        group=request.prepared.get(path)
        if group is None:return None
        branch=build_adapter_branch(request.base,group,lora_dtype=getattr(request.base,"compute_dtype",lora_branch_dtype(request.base)),
            lora_name=request.module_path)
        return branch if branch is SHAPE_MISMATCH else PreparedBranch(branch,request.file.strength)
    session=AdapterSession(resolve_path=resolve_path,warn=warn,architecture="iris_3b",
        label="Iris adapter",prepare_file=prepare,
        count_declared_branches=declared_branch_count)
    components=[AdapterComponent(name="transformer",module=model,
        iter_targets=iter_lora_slots,build_branch=build)]
    if decoder is not None:
        components.append(AdapterComponent(name="text_encoder",module=decoder,
            kind="text_encoder",iter_targets=iter_text_lora_slots,build_branch=build))
    transaction=None
    previous_forward=model.__dict__.get("forward")
    previous_global=getattr(model,"_iris_global_generation",None)
    def restore_transaction():
        if previous_global is None:model.__dict__.pop("_iris_global_generation",None)
        else:model._iris_global_generation=previous_global
        if transaction is not None:transaction.restore()
        if previous_forward is None:model.__dict__.pop("forward",None)
        else:model.forward=previous_forward
    try:
        files=session.parse(configs)
        from .partition_global import generation_entries
        global_entries=generation_entries(model,files)
        from .residual_unet import native_config,validate_topology_identity,restore_topology
        from core.rewiring.adapters import resolve_adapter_topology, HybridPayloadTransaction
        model.config=native_config(model.cfg)
        required=resolve_adapter_topology(model,files,validate_topology_identity)
        transaction=HybridPayloadTransaction(model,files,required,restore_topology)
        from .training_quantization import generation_policy
        with generation_policy(model,files):
            session.load(files,components)
            text_files = [owned.file for owned in session.state("text_encoder").owned] if decoder is not None else []
            session.has_text_adapters = bool(text_files)
            def text_adapter_state(current_step,total_steps):
                return tuple(file.step_range is None or
                    int(file.step_range[0]/1000*total_steps) <= current_step <= int(file.step_range[1]/1000*total_steps)
                    for file in text_files)
            session.text_adapter_state = text_adapter_state
            session.forecast_identity=lambda current_step,total_steps:tuple(file.step_range is None or
                int(file.step_range[0]/1000*total_steps)<=current_step<=int(file.step_range[1]/1000*total_steps)
                for file in files)
            transaction.install()
            model._iris_global_generation=global_entries
            native_set_step=session.set_step
            def set_step(current_step,total_steps):
                native_set_step(current_step,total_steps)
                if total_steps>0:
                    for entry in global_entries:
                        span=entry["file"].step_range
                        if span is not None and len(span)==2:
                            entry["active"]=int(span[0]/1000*total_steps)<=current_step<=int(span[1]/1000*total_steps)
            session.set_step=set_step
            session.own_cleanup(components[0],restore_transaction)
            yield session
    finally:
        session.release()
        restore_transaction()

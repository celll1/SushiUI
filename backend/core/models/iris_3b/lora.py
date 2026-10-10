"""Iris adapter targets and request-scoped shared session."""
from contextlib import contextmanager
from core.models.krea2.krea2_lora import (
    flatten_to_key, normalise_lora_state_dict, declared_branch_count)


def iter_lora_slots(model):
    from core.adapters import is_adapter_covered
    from core.adapters.targets import is_lora_wrappable_linear
    def visit(module,prefix):
        for attribute,child in module.named_children():
            path=f"{prefix}.{attribute}" if prefix else attribute
            # Shared modulation cores have hidden aliases; replacing only the owner is unsafe.
            if path in {"modulation_cores", "rewiring_modules", "iris_partition_global_adapter"}:continue
            if is_lora_wrappable_linear(child) or is_adapter_covered(child):
                yield module,attribute,path
            else:
                yield from visit(child,path)
    yield from visit(model,"")


@contextmanager
def generation_adapters(model,configs,*,resolve_path,warn=None):
    from core.adapters import (AdapterComponent,AdapterSession,AdapterIncompatible,
        PreparedBranch,SHAPE_MISMATCH,build_adapter_branch,lora_branch_dtype)
    def prepare(file):
        if file.metadata.get("model_type")!="iris_3b":
            raise AdapterIncompatible("Iris adapters require model_type=iris_3b metadata")
        from .relora_artifacts import META_BASE,resolve_base
        if META_BASE in file.metadata:
            resolve_base(file.path,file.metadata)
            import json
            required=json.loads(file.metadata[META_BASE])["sha256"]
            if getattr(model,"_iris_relora_base_sha256",None)!=required:
                raise AdapterIncompatible("Iris ReLoRA adapter requires its recorded merged base checkpoint")
        return normalise_lora_state_dict(file.tensors)
    def build(request):
        group=request.prepared.get(request.module_path)
        if group is None:return None
        branch=build_adapter_branch(request.base,group,lora_dtype=getattr(request.base,"compute_dtype",lora_branch_dtype(request.base)),
            lora_name=request.module_path)
        return branch if branch is SHAPE_MISMATCH else PreparedBranch(branch,request.file.strength)
    session=AdapterSession(resolve_path=resolve_path,warn=warn,architecture="iris_3b",
        label="Iris adapter",prepare_file=prepare,
        count_declared_branches=lambda tensors,_:declared_branch_count(tensors))
    components=[AdapterComponent(name="transformer",module=model,
        iter_targets=iter_lora_slots,build_branch=build)]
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

"""Released directions must not keep fused CPU master planes alive."""
import gc
from copy import deepcopy
import pytest
import torch
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef
from core.models.moss_image.decomposed_materialization import compact_released_cpu_storage


def test_compaction_preserves_aliases_strides_alignment_and_identity():
    master = torch.arange(8192, dtype=torch.float32)
    module = nn.Module()
    module.weight = nn.Parameter(master[101:149].reshape(6, 8).t(), requires_grad=False)
    module.register_buffer('overlap', master[107:127:2].detach())
    module.register_buffer('empty', master[200:200].detach())
    tensors = [module.weight, module.overlap, module.empty]
    before = [(id(t), t.clone(), t.stride(), t.data_ptr() % 64) for t in tensors]
    storage = master.untyped_storage()
    reference = StorageWeakRef(storage)
    released = {storage._cdata}
    del master, storage
    compact_released_cpu_storage(module, released)
    gc.collect()
    assert reference.expired()
    for tensor, (identity, value, stride, alignment) in zip(tensors, before):
        assert id(tensor) == identity and tensor.stride() == stride
        assert tensor.data_ptr() % 64 == alignment
        assert torch.equal(tensor, value)
    module.weight[6, 0] = -9
    assert module.overlap[0].item() == -9
    assert module.weight.untyped_storage().nbytes() < 512


@pytest.mark.parametrize('family', ['lora', 'loha', 'lokr'])
def test_session_release_frees_fused_direction_storage(tmp_path, family):
    from moss_image_decomposed_materialization_test import source, owner, train, dataset, session_parts
    from core.models.moss_image.topology_adapter import load_session
    from core.memory_management.frozen_module_offload_conductor import _FrozenBundleStore, _owned_tensors
    source(tmp_path)
    trainer = owner(tmp_path, tmp_path/'run', 'joint', family, decompose=True)
    train(trainer, dataset(tmp_path), total_steps=2, text_encoding_mode='onthefly_gpu')
    parts, session, dit, text = session_parts(tmp_path)
    model = parts['transformer']
    snapshot = deepcopy(model.state_dict())
    identities = {name: id(tensor) for name, tensor in model.named_parameters()}
    load_session(session, [dict(path=str(tmp_path/'run/run_step_000002.safetensors'))], model, dit, [text])
    store = _FrozenBundleStore(device=torch.device('cpu'), use_pinned_memory=True)
    store._empty_cpu = lambda n, dtype: torch.empty(n, dtype=dtype)
    store.add(1, list(_owned_tensors(model.layers[1])))
    reference = StorageWeakRef(store.masters[1][torch.float32].untyped_storage())
    session.release()
    del store
    gc.collect()
    assert reference.expired()
    assert identities == {name: id(tensor) for name, tensor in model.named_parameters()}
    for name, value in snapshot.items(): assert torch.equal(value, model.state_dict()[name]), name
    assert not torch.cuda.is_initialized()

"""RGB summary numerical oracle, explicit forward payload and artifact contract."""
from copy import deepcopy
from types import MethodType
import json
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_rewiring_test import fixture
from core.models.iris_3b.partition_global import (
    IrisPartitionGlobalAdapter, NAME, METADATA_KEY, declaration, install)
from core.models.iris_3b.partition import IrisPartitionInput
from core.models.iris_3b.loader import save_model, load_model
from core.models.iris_3b.residual_unet import restore_topology, stream_widths
from core.rewiring.hybrid_spec import default_hybrid_spec
from core.training.partition import PartitionBox


def attach(model):
    adapter = install(model, declaration(model, rank=3, summary_tokens=2))
    torch.nn.init.normal_(adapter.out.weight, std=.03)
    return adapter


@pytest.mark.parametrize('box', [None, PartitionBox(0, 1, 2, 3), PartitionBox(1, 0, 2, 2)])
def test_rgb_patch_order_coordinates_output_and_all_gradients(box):
    torch.manual_seed(811)
    adapter = IrisPartitionGlobalAdapter(2, 5, rank=3, summary_tokens=2)
    torch.nn.init.normal_(adapter.out.weight, std=.1)
    reference = deepcopy(adapter)
    pixels = torch.randn(2, 3, 4, 6, requires_grad=True)
    other = pixels.detach().clone().requires_grad_()
    actual = adapter(pixels, box)
    rows = []
    for y in range(2):
        for x in range(3):
            patch = other[:, :, 2*y:2*y+2, 2*x:2*x+2].reshape(2, -1)
            coords = other.new_tensor([2*y-1, x-1]).expand(2, -1)
            rows.append(torch.cat((patch, coords), -1))
    full = torch.stack(rows, 1)
    selected = PartitionBox(0, 0, 2, 3) if box is None else box
    indices = [y*3+x for y in range(selected.top, selected.bottom)
               for x in range(selected.left, selected.right)]
    key, value = reference.key(full), reference.value(full)
    summary_weights = (reference.summary_queries @ key.transpose(1, 2) / 3**.5).softmax(-1)
    summaries = summary_weights @ value
    query = reference.query(full[:, indices])
    local_weights = (query @ summaries.transpose(1, 2) / 3**.5).softmax(-1)
    expected = reference.out(local_weights @ summaries)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    actual.square().sum().backward(); expected.square().sum().backward()
    torch.testing.assert_close(pixels.grad, other.grad, rtol=1e-5, atol=1e-7)
    for a, b in zip(adapter.parameters(), reference.parameters()):
        assert a.grad is not None and torch.isfinite(a.grad).all()
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize('profile', ['native', 'residual', 'hybrid'])
@pytest.mark.parametrize('checkpoint', [False, True])
@pytest.mark.parametrize('region', [False, True])
def test_full_and_region_gradients_against_explicit_embedding_residual(profile, checkpoint, region):
    model, cfg, spec = fixture()
    if profile != 'native':
        restore_topology(model, default_hybrid_spec(spec, stream_widths(cfg.model)) if profile == 'hybrid' else spec)
    model.activation_checkpointing = 'full' if checkpoint else 'none'
    attach(model)
    reference = deepcopy(model)
    full = torch.randn(1, 3, 32, 48, requires_grad=True)
    other = full.detach().clone().requires_grad_()
    box = PartitionBox(2, 4, 6, 10) if region else PartitionBox(0, 0, 8, 12)
    crop = lambda value: value[..., 4*box.top:4*box.bottom, 4*box.left:4*box.right]
    geometry = IrisPartitionInput(8, 12, box, full) if region else None
    ref_geometry = IrisPartitionInput(8, 12, box) if region else None
    ref_adapter = getattr(reference, NAME)
    delattr(reference, NAME)
    reference.add_module('_reference_global', ref_adapter)
    original = reference.s_embedder.forward
    def embedding(_, patches):
        return original(patches) + ref_adapter(other, box)
    reference.s_embedder.forward = MethodType(embedding, reference.s_embedder)
    time = torch.tensor([200.]); text = torch.randn(1, 8, 2, 32)
    actual = model(crop(full), time, text, partition_input=geometry, y_mask=torch.tensor([[1]*6+[0]*2])).x
    expected = reference(crop(other), time, text, partition_input=ref_geometry, y_mask=torch.tensor([[1]*6+[0]*2])).x
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    actual.square().mean().backward(); expected.square().mean().backward()
    torch.testing.assert_close(full.grad, other.grad, rtol=1e-5, atol=1e-7)
    params = dict(reference.named_parameters())
    for name, value in model.named_parameters():
        ref = params[name.replace(NAME, '_reference_global')]
        assert (value.grad is None) == (ref.grad is None)
        if value.grad is not None:
            torch.testing.assert_close(value.grad, ref.grad, rtol=1e-5, atol=1e-7)
    # A region's summary carries gradients from pixels beyond that region.
    if region:
        assert full.grad[..., :8, :].abs().sum() > 0
    assert not hasattr(model, '_iris_partition_input')
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile', ['native', 'residual', 'hybrid'])
def test_zero_initialization_and_saved_generation_restore(tmp_path, profile):
    model, cfg, spec = fixture()
    if profile != 'native':
        restore_topology(model, default_hybrid_spec(spec, stream_widths(cfg.model)) if profile == 'hybrid' else spec)
    model.eval()
    pixels, time, text = torch.randn(1, 3, 16, 24), torch.tensor([200.]), torch.randn(1, 8, 2, 32)
    original = model(pixels, time, text, y_mask=torch.tensor([[1]*6+[0]*2])).x.detach()
    adapter = install(model, declaration(model, rank=3, summary_tokens=2))
    assert torch.equal(model(pixels, time, text, y_mask=torch.tensor([[1]*6+[0]*2])).x, original)
    torch.nn.init.normal_(adapter.out.weight, std=.3)
    expected = model(pixels, time, text, y_mask=torch.tensor([[1]*6+[0]*2])).x.detach()
    assert not torch.equal(expected, original)
    path = save_model(model, cfg, tmp_path / 'global.safetensors')
    loaded, _ = load_model(path, dtype=torch.float32)
    loaded.eval()
    for name, value in model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[name]), name
    actual = loaded(pixels, time, text, y_mask=torch.tensor([[1]*6+[0]*2])).x
    print("restore_max_abs", profile, float((actual.detach()-expected).abs().max()))
    torch.testing.assert_close(actual, expected, rtol=0, atol=2*torch.finfo(torch.float32).eps)
    assert getattr(loaded, NAME).metadata() == adapter.metadata()


@pytest.mark.parametrize('change', ['missing_weight', 'missing_declaration', 'geometry', 'algorithm', 'nonfinite', 'rank', 'null', 'version'])
def test_corrupt_summary_artifacts_refuse(tmp_path, change):
    from safetensors.torch import load_file, save_file
    from core.models.common.single_file_format import read_metadata
    model, cfg, _ = fixture(); attach(model)
    path = save_model(model, cfg, tmp_path / 'global.safetensors')
    state, meta = load_file(str(path)), read_metadata(str(path))
    key = 'transformer.' + NAME + '.out.weight'
    if change == 'missing_weight': del state[key]
    elif change == 'missing_declaration': del meta[METADATA_KEY]
    elif change == 'nonfinite': state[key][0, 0] = float('nan')
    elif change == 'null': meta[METADATA_KEY] = 'null'
    else:
        spec = json.loads(meta[METADATA_KEY])
        spec[{'geometry':'patch_size','algorithm':'algorithm','rank':'rank','version':'schema_version'}[change]] = {
            'geometry':8,'algorithm':'anima_partition_global','rank':True,'version':True}[change]
        meta[METADATA_KEY] = json.dumps(spec)
    save_file(state, str(path), metadata=meta)
    with pytest.raises(ValueError, match='Iris'):
        load_model(path, dtype=torch.float32)


@pytest.mark.parametrize('payload', ['absent', 'shape', 'dtype'])
def test_region_summary_requires_matching_full_noisy_canvas(payload):
    model, _, _ = fixture(); attach(model)
    full = None if payload == 'absent' else torch.randn(1, 3, 32, 48)
    if payload == 'shape': full = full[..., :16, :24]
    if payload == 'dtype': full = full.double()
    geometry = IrisPartitionInput(8, 12, PartitionBox(2, 4, 6, 10), full)
    with pytest.raises(ValueError, match='matching full-canvas'):
        model(torch.randn(1, 3, 16, 24), torch.tensor([200.]), torch.randn(1, 8, 2, 32), partition_input=geometry)


@pytest.mark.parametrize('rank,tokens', [(True,2),(0,2),(513,2),(3,False),(3,0),(3,257)])
def test_summary_resource_bounds_refuse(rank, tokens):
    model, _, _ = fixture()
    with pytest.raises(ValueError, match='Iris'):
        install(model, declaration(model, rank=rank, summary_tokens=tokens))


@pytest.mark.parametrize('count', [2, 4])
def test_sequential_core_backward_restored_summary_gradients(count, monkeypatch):
    import iris_3b_partition_training_test as region_tests
    original = region_tests.fixture
    def with_summary():
        owner, context, positive, negative = original()
        attach(owner.transformer)
        return owner, context, positive, negative
    monkeypatch.setattr(region_tests, 'fixture', with_summary)
    region_tests.test_core_weighted_loss_all_parameter_and_bridge_gradients(count, 0, .35, monkeypatch)


@pytest.mark.parametrize('format', ['fp8', 'fp8_e5m2'])
def test_floating_summaries_survive_packed_base_checkpoint(tmp_path, format):
    from core.models.iris_3b.quantization import convert_model
    model, cfg, _ = fixture(); adapter = attach(model)
    report = convert_model(model, format=format)
    assert report['converted'] > 0
    assert all(value.dtype == torch.float32 for value in adapter.parameters())
    model.eval()
    pixels, time, text = torch.randn(1, 3, 16, 24), torch.tensor([200.]), torch.randn(1, 8, 2, 32)
    mask = torch.tensor([[1]*6+[0]*2])
    expected = model(pixels, time, text, y_mask=mask).x.detach()
    path = save_model(model, cfg, tmp_path / 'packed_global.safetensors')
    loaded, _ = load_model(path, dtype=torch.float32); loaded.eval()
    for name, value in model.state_dict().items():
        restored = loaded.state_dict()[name]
        assert value.dtype == restored.dtype
        assert torch.equal(value.view(torch.uint8), restored.view(torch.uint8)), name
    torch.testing.assert_close(loaded(pixels, time, text, y_mask=mask).x, expected,
                               rtol=0, atol=2*torch.finfo(torch.float32).eps)

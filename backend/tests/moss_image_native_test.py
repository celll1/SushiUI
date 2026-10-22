"""Native MOSS fixtures: padding/gradient, precise RoPE and strict artifacts."""
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from core.models.moss_image.model import (
    MOSSImageTransformer, MOSSImageScheduler, validate_config,
    is_moss_signature, linear_shapes, load_transformer,
)

CONFIG = dict(dim=32, ffn_dim=64, freq_dim=8, latent_channels=8,
              num_heads=2, num_layers=2, rope_base=10000., text_dim=16)


@pytest.fixture
def model():
    torch.manual_seed(87)
    return MOSSImageTransformer(**CONFIG)


def inputs(batch=1):
    generator = torch.Generator().manual_seed(91)
    return (torch.randn(batch, 8, 2, 3, generator=generator), torch.ones(batch)*400,
            torch.randn(batch, 5, 16, generator=generator))


def save_native(tmp_path, model, **kwargs):
    state = kwargs.pop('state', model.state_dict())
    target = tmp_path / 'model.safetensors'
    save_file(state, str(target), metadata=dict(model_type='moss_image', moss_image_config=json.dumps(CONFIG)))
    return target


def test_native_load_is_exact_and_preserves_float32_rope(tmp_path, model):
    path = save_native(tmp_path, model)
    loaded = load_transformer(path, dtype=torch.float32)
    assert is_moss_signature(loaded.state_dict())
    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, loaded.state_dict()[key]), key
    torch.testing.assert_close(model(*inputs()).sample, loaded(*inputs()).sample, atol=1e-6, rtol=0)
    bf16 = load_transformer(path, dtype=torch.bfloat16)
    assert bf16.rope.bands.dtype == torch.float32
    assert torch.equal(bf16.rope.bands, model.rope.bands)


def test_padding_exclusion_and_backward(model):
    image, time, text = inputs(2)
    mask = torch.tensor([[1, 1, 0, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    batched = model(image, time, text, mask).sample
    for index in range(2):
        single = model(image[index:index+1], time[index:index+1], text[index:index+1, mask[index]]).sample
        torch.testing.assert_close(single, batched[index:index+1], rtol=0, atol=1e-6)
    mutated = text.clone()
    mutated[~mask] = 10000
    assert torch.equal(batched, model(image, time, mutated, mask).sample)
    batched.square().mean().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    assert model.layers[0].proj['q'].weight.grad.abs().sum() > 0


def test_skip_executes_only_selected_blocks(model):
    calls = []
    hooks = [layer.register_forward_hook(lambda module, args, output, i=i: calls.append(i))
             for i, layer in enumerate(model.layers)]
    baseline = model(*inputs()).sample
    calls.clear()
    skipped = model(*inputs(), skip_layers=[1]).sample
    assert calls == [0]
    assert not torch.equal(baseline, skipped)
    for hook in hooks:
        hook.remove()


@pytest.mark.parametrize('skips', [[-1], [2], [True], [1.0]])
def test_bad_skip_refused(model, skips):
    with pytest.raises(ValueError, match='indices'):
        model(*inputs(), skip_layers=skips)


@pytest.mark.parametrize('change', [dict(dim=0), dict(num_heads=3), dict(freq_dim=3),
                                   dict(rope_base=float('nan')), dict(num_layers=True), dict(extra=1)])
def test_invalid_config_refused(change):
    with pytest.raises(ValueError):
        validate_config({**CONFIG, **change})


def test_linear_inventory_matches_module_types(model):
    shapes = linear_shapes(CONFIG)
    assert shapes['layers.0.proj.ffn_up_gate'] == (128, 32)
    assert shapes['text_embedder.blocks.0.qkv'] == (96, 32)
    assert set(shapes) == {name for name, layer in model.named_modules() if isinstance(layer, torch.nn.Linear)}


@pytest.mark.parametrize('damage', ['missing', 'nan', 'shape', 'codes', 'marker', 'scale'])
def test_invalid_state_refused(tmp_path, model, damage):
    state = dict(model.state_dict())
    key = 'layers.0.proj.q.weight'
    if damage == 'missing': del state[key]
    elif damage == 'nan': state[key] = state[key] * float('nan')
    elif damage == 'shape': state[key] = state[key][:1]
    elif damage == 'codes': state[key] = state[key].to(torch.int8)
    elif damage == 'marker': state['layers.0.proj.q.comfy_quant'] = torch.tensor([123,125], dtype=torch.uint8)
    else: state['layers.0.proj.q.weight_scale'] = torch.ones(32)
    path = save_native(tmp_path, model, state=state)
    with pytest.raises((ValueError, RuntimeError)):
        load_transformer(path, dtype=torch.float32)


def test_official_schedule_nearest_grid():
    scheduler = MOSSImageScheduler(shift=5.)
    scheduler.set_timesteps(50)
    total = 1000
    lower = 5 / (total + 5 - 1)
    requested = torch.linspace(1, lower, 50)
    requested = 5 * requested / (1 + 4 * requested)
    training = torch.linspace(1, 1/total, total).flip(0)
    indices = (requested[:, None] - training[None, :]).abs().argmin(1)
    expected = torch.unique_consecutive(training[indices])
    torch.testing.assert_close(scheduler.sigmas[:-1], expected, atol=0, rtol=0)
    assert scheduler.sigmas[-1] == 0
    assert torch.all(scheduler.sigmas[1:] <= scheduler.sigmas[:-1])
    latent = torch.ones(1, 8, 2, 3)
    velocity = torch.ones_like(latent) * 2
    initial = latent.clone()
    for time in scheduler.timesteps:
        latent = scheduler.step(velocity, time, latent, return_dict=False)[0]
    torch.testing.assert_close(latent, initial - 2, atol=1e-6, rtol=0)


def test_shard_index_rejects_path_escape(tmp_path):
    (tmp_path/'config.json').write_text(json.dumps(CONFIG))
    (tmp_path/'diffusion_pytorch_model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'../secret.safetensors'}}))
    with pytest.raises(ValueError, match='basenames'):
        load_transformer(tmp_path)


def test_converted_shard_roundtrip_and_gradient(tmp_path):
    from core.models.moss_image.conversion import convert_shard, eligible_linears, sha256_file
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    config = {**CONFIG, 'dim':256, 'num_heads':4, 'ffn_dim':256, 'num_layers':1}
    torch.manual_seed(86)
    original = MOSSImageTransformer(**config)
    source = tmp_path/'source.safetensors'
    destination = tmp_path/'converted.safetensors'
    save_file(original.state_dict(), str(source))
    row = convert_shard(source, destination, config, expected_keys=original.state_dict(), provenance={'test':True})
    assert row['sha256'] == sha256_file(destination)
    assert source.is_file()
    assert {item['name'] for item in row['layers']} == set(eligible_linears(config))
    assert max(item['rel_l2'] for item in row['layers']) < .02
    loaded = load_transformer(destination, dtype=torch.float32)
    assert isinstance(loaded.layers[0].proj['q'], ConvRotInt8Linear)
    assert loaded.layers[0].proj['q'].weight.dtype == torch.int8
    assert loaded.layers[0].proj['q'].weight_scale.dtype == torch.float32
    initial_codes = loaded.layers[0].proj['q'].weight.clone()
    x, time, text = inputs()
    output = loaded(x.requires_grad_(True), time, text).sample
    reference = original(x, time, text).sample
    relative = (output-reference).norm()/reference.norm()
    assert relative < .04
    output.square().mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert torch.equal(initial_codes, loaded.layers[0].proj['q'].weight)
    bf16 = load_transformer(destination, dtype=torch.bfloat16)
    assert bf16.layers[0].proj['q'].weight_scale.dtype == torch.float32


def test_sharded_index_roundtrip_and_missing_key(tmp_path, model):
    state = model.state_dict()
    keys = list(state)
    first = {key:state[key] for key in keys[:len(keys)//2]}
    second = {key:state[key] for key in keys[len(keys)//2:]}
    save_file(first, str(tmp_path/'one.safetensors'))
    save_file(second, str(tmp_path/'two.safetensors'))
    (tmp_path/'config.json').write_text(json.dumps(CONFIG))
    mapping = {**{key:'one.safetensors' for key in first}, **{key:'two.safetensors' for key in second}}
    index = tmp_path/'diffusion_pytorch_model.safetensors.index.json'
    index.write_text(json.dumps({'weight_map':mapping}))
    loaded = load_transformer(index, dtype=torch.float32)
    for key, tensor in state.items():
        assert torch.equal(tensor, loaded.state_dict()[key])
    mapping['missing.weight'] = 'one.safetensors'
    index.write_text(json.dumps({'weight_map':mapping}))
    with pytest.raises(ValueError, match='missing tensors'):
        load_transformer(index)


def test_conversion_rejects_wrong_source_keys_and_existing_target(tmp_path, model):
    from core.models.moss_image.conversion import convert_shard
    source = tmp_path/'source.safetensors'
    output = tmp_path/'converted.safetensors'
    save_file(model.state_dict(), str(source))
    with pytest.raises(ValueError, match='pinned index'):
        convert_shard(source, output, CONFIG, expected_keys=['wrong'], provenance={})
    assert not output.exists()
    output.write_text('existing owner artifact')
    with pytest.raises(FileExistsError):
        convert_shard(source, output, CONFIG, expected_keys=model.state_dict(), provenance={})
    assert output.read_text() == 'existing owner artifact'


def test_acquisition_verifies_deletes_source_and_resumes(tmp_path, monkeypatch):
    import hashlib
    import importlib.util
    import io
    import sys
    from safetensors.torch import save
    tool_path = Path(__file__).resolve().parents[2]/'tools/convert_moss_image.py'
    spec = importlib.util.spec_from_file_location('moss_convert_tool', tool_path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    config = {**CONFIG, 'dim':256, 'num_heads':4, 'ffn_dim':256, 'num_layers':1}
    source = save(MOSSImageTransformer(**config).state_dict())
    source_name = 'diffusion_pytorch_model-00001-of-00001.safetensors'
    repo, revision = tool.RELEASES['base']
    base = f'https://huggingface.co/{repo}/resolve/{revision}/'
    weight_map = {key:source_name for key in MOSSImageTransformer(**config).state_dict()}
    info = dict(sha=revision, siblings=[dict(rfilename='transformer/'+source_name,
                lfs=dict(size=len(source),sha256=hashlib.sha256(source).hexdigest()))])
    responses = {
        f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true': json.dumps(info).encode(),
        base+'LICENSE': b'Apache License Version 2.0', base+'README.md': b'license: apache-2.0',
        base+'transformer/config.json': json.dumps(config).encode(),
        base+'transformer/diffusion_pytorch_model.safetensors.index.json': json.dumps({'weight_map':weight_map}).encode(),
        base+'transformer/'+source_name:source,
    }
    seen = []
    def open_url(url, **kwargs):
        seen.append(url)
        return io.BytesIO(responses[url])
    monkeypatch.setattr(tool.urllib.request, 'urlopen', open_url)
    monkeypatch.setattr(sys,'argv',['convert_moss_image','--variant','base','--output-root',str(tmp_path),'--threads','1'])
    tool.main()
    root = tmp_path/'base'
    assert not (root/'.source-staging').exists()
    manifest = json.loads((root/'conversion_manifest.json').read_text())
    assert manifest['status'] == 'converted_shards_verified'
    assert manifest['shards'][0]['source_sha256'] == hashlib.sha256(source).hexdigest()
    load_transformer(root, dtype=torch.float32)
    seen.clear()
    tool.main()
    assert seen == [f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true']
    output = root/'transformer'/source_name
    with open(output,'ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(ValueError, match='converted shard differs'):
        tool.main()


def test_download_resumes_only_matching_range(tmp_path,monkeypatch):
    import importlib.util
    import io
    tool_path=Path(__file__).resolve().parents[2]/'tools/convert_moss_image.py'
    spec=importlib.util.spec_from_file_location('moss_range_tool',tool_path)
    tool=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    target=tmp_path/'partial'
    target.write_bytes(b'abc')
    class Response(io.BytesIO):
        status=206
        headers={'Content-Range':'bytes 3-5/6'}
    requests=[]
    def opener(request,**kwargs):
        requests.append(request)
        return Response(b'def')
    monkeypatch.setattr(tool.urllib.request,'urlopen',opener)
    tool.fetch('https://example.test/pinned',target,expected_size=6)
    assert target.read_bytes()==b'abcdef'
    assert requests[0].get_header('Range')=='bytes=3-'
    target.write_bytes(b'abc')
    Response.headers={'Content-Range':'bytes 2-5/6'}
    with pytest.raises(ValueError,match='staged offset'):
        tool.fetch('https://example.test/pinned',target,expected_size=6)
    assert target.read_bytes()==b'abc'
    Response.status=200
    monkeypatch.setattr(tool.urllib.request,'urlopen',lambda *a,**k:Response(b'abcdef'))
    tool.fetch('https://example.test/pinned',target,expected_size=6)
    assert target.read_bytes()==b'abcdef'


def test_conversion_lock_refuses_second_writer_and_cleans_up(tmp_path):
    import importlib.util
    tool_path=Path(__file__).resolve().parents[2]/'tools/convert_moss_image.py'
    spec=importlib.util.spec_from_file_location('moss_lock_tool',tool_path)
    tool=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    with tool.artifact_lock(tmp_path):
        assert (tmp_path/'.conversion.lock').is_file()
        with pytest.raises(FileExistsError):
            with tool.artifact_lock(tmp_path):
                raise AssertionError('Second writer entered the lock')
    assert not (tmp_path/'.conversion.lock').exists()
    with pytest.raises(RuntimeError):
        with tool.artifact_lock(tmp_path):
            raise RuntimeError('conversion failed')
    assert not (tmp_path/'.conversion.lock').exists()

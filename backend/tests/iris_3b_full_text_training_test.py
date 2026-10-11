"""Public Full TE ownership, actual local Qwen gradients, previews and latest continuation."""


def _shared_repo_path(relative):
    from pathlib import Path
    import subprocess
    checkout = next(parent for parent in Path(__file__).resolve().parents if (parent / ".git").exists())
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=checkout, text=True,
    ).strip()
    return str(Path(common).parent / relative)

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from iris_3b_full_trainer_test import cpu_threads
from iris_3b_text_artifacts_test import fixture
from core.models.iris_3b.loader import save_model, load_components
from core.training.full_parameter_trainer import FullParameterTrainer


def setup(tmp_path, monkeypatch):
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache, 'get_cache_base_dir', lambda: str(tmp_path / 'cache'))
    model, cfg, encoder = fixture(tmp_path)
    root = save_model(model, cfg, tmp_path / 'base.safetensors')
    items = []
    for index, caption in enumerate(('red fox', 'blue dog')):
        path = tmp_path / f'image_{index}.png'
        Image.new('RGB', (32, 32), (100 + 20 * index, 80, 60)).save(path)
        items.append(dict(image_path=str(path), caption=caption, width=32, height=32))
    data = SimpleNamespace(unique_id='iris-full-te', dataset_root=tmp_path, items=items,
                           reload_for_epoch=lambda **kwargs: None)
    return root, data


def construct(root, output, mode, denoiser=True, **config):
    return FullParameterTrainer(model_path=root, output_dir=str(output), device='cpu',
        weight_dtype='fp32', training_dtype='fp32', mixed_precision=False, attention_backend='native',
        train_unet=denoiser, train_text_encoder=True, text_encoder_lr=.0003,
        train_config=(dict(seed=17, text_encoding_mode=mode, text_encoder_lr=.0003,
                          cfg_uncond_drop_rate=0., gradient_checkpointing=True) | config))


def train(owner, data, steps, mode, mnt, gas):
    owner.train([data], num_epochs=4, total_steps=steps, batch_size=2,
        optimizer_type='adamw', gradient_accumulation_steps=gas, multi_noise_timesteps=mnt,
        save_every_n_steps=2, sample_every_n_steps=2,
        sample_prompts=[dict(positive='red fox', negative='blue dog')], sample_width=32,
        sample_height=32, sample_steps=2, sample_sampler='euler', sample_guidance_scale=3.,
        sample_seed=17, enable_bucketing=False, base_resolutions=[32],
        text_encoding_mode=mode, latent_encoding_mode='onthefly_gpu')


@pytest.mark.parametrize('mode', ['onthefly_gpu', 'pre_encoded_cache', 'cpu_prefetch', 'swap_onthefly'])
@pytest.mark.parametrize('denoiser,mnt,gas', [(True, 1, 1), (False, 2, 2)])
def test_actual_full_te_updates_preview_save_latest_and_rng_continuation(tmp_path, monkeypatch, mode, denoiser, mnt, gas):
    root, data = setup(tmp_path, monkeypatch)
    sharded = mode == 'onthefly_gpu' and denoiser
    if sharded:
        from core.models.iris_3b import loader
        original_save = loader.save_model
        def save_sharded(*args, **kwargs):
            kwargs.setdefault('max_shard_bytes', 100000)
            return original_save(*args, **kwargs)
        monkeypatch.setattr(loader, 'save_model', save_sharded)
    expected = construct(root, tmp_path / 'reference', mode, denoiser)
    owner = None
    resumed = None
    try:
        train(expected, data, 4, mode, mnt, gas)
        expected_rng = torch.get_rng_state().clone()
        owner = construct(root, tmp_path / 'run', mode, denoiser)
        before_te = {k: p.detach().clone() for k, p in owner.text_encoder.named_parameters()}
        before_dit = {k: p.detach().clone() for k, p in owner.transformer.named_parameters()}
        calls = []
        encode = owner.iris_3b_encoder.encode_training
        def recorded(prompts):
            result = encode(prompts)
            calls.append((tuple(prompts), result.embeddings.requires_grad))
            return result
        monkeypatch.setattr(owner.iris_3b_encoder, 'encode_training', recorded)
        train(owner, data, 2, mode, mnt, gas)
        assert owner._text_encoding_mode == 'onthefly_gpu'
        assert calls and all(grad for _, grad in calls)
        assert any(not torch.equal(before_te[k], p) for k, p in owner.text_encoder.named_parameters())
        if not denoiser:
            assert all(torch.equal(before_dit[k], p) for k, p in owner.transformer.named_parameters())
        assert owner.text_encoder.training and owner.text_encoder.is_gradient_checkpointing
        groups = {g['component']: g for g in owner.optimizer.param_groups}
        assert set(groups) == ({'unet', 'text_encoder_1'} if denoiser else {'text_encoder_1'})
        assert groups['text_encoder_1']['lr'] == pytest.approx(.0003)
        assert list(owner.output_dir.rglob('step_*_sample_*.png'))
        checkpoint = owner.output_dir / 'run_step_000002.safetensors'
        if sharded:
            assert Path(str(checkpoint)+'.index.json').is_file() and not checkpoint.is_file()
        loaded = load_components(checkpoint, dtype=torch.float32)
        for k, p in owner.text_encoder.state_dict().items():
            assert torch.equal(p, loaded['text_encoder'].decoder.state_dict()[k])
        resumed = FullParameterTrainer(model_path=root, output_dir=str(owner.output_dir),
            device='cpu', weight_dtype='fp32', training_dtype='fp32', mixed_precision=False,
            attention_backend='native', train_unet=denoiser, train_text_encoder=True, text_encoder_lr=.0003,
            resume_from_checkpoint='latest', train_config=deepcopy(owner.config))
        for k, p in owner.text_encoder.state_dict().items():
            assert torch.equal(p, resumed.text_encoder.state_dict()[k])
        train(resumed, data, 4, mode, mnt, gas)
        assert torch.equal(expected_rng, torch.get_rng_state())
        for current, reference in ((resumed.text_encoder, expected.text_encoder), (resumed.transformer, expected.transformer)):
            for k, p in current.state_dict().items():
                torch.testing.assert_close(p, reference.state_dict()[k], rtol=2e-5, atol=1e-6)
        assert {float(state['step']) for state in resumed.optimizer.state.values()} == {float(4 // gas)}
    finally:
        for current in (resumed, owner, expected):
            if current is not None: current.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('sigma_schedule', [False, True])
def test_actual_trainable_decoder_with_guidance_and_live_null(tmp_path, monkeypatch, sigma_schedule):
    root, data = setup(tmp_path, monkeypatch)
    owner = construct(root, tmp_path / 'guided', 'onthefly_gpu',
        qwen_guidance_loss_weight=.6, qwen_guidance_loss_mix_mode='stochastic',
        qwen_cfg_null_sigma_schedule=sigma_schedule, cfg_uncond_drop_rate=1. if sigma_schedule else .3,
        cfg_uncond_drop_per_mnt=sigma_schedule)
    try:
        before = {key: value.clone() for key, value in owner.text_encoder.state_dict().items()}
        captured = []
        encode = owner.iris_3b_encoder.encode_training
        def traced(prompts):
            encoded = encode(prompts)
            captured.append((tuple(prompts), encoded.embeddings.requires_grad))
            return encoded
        monkeypatch.setattr(owner.iris_3b_encoder, 'encode_training', traced)
        train(owner, data, 4, 'onthefly_gpu', 2, 2)
        assert captured and all(grad for _, grad in captured)
        assert any(not torch.equal(value, owner.text_encoder.state_dict()[key]) for key, value in before.items())
        if sigma_schedule: assert any(prompts == ('',) for prompts, _ in captured)
    finally: owner.cleanup()


def test_teacher_null_tracks_updated_and_frozen_after_training_decoder(tmp_path, monkeypatch):
    from core.models.iris_3b.training_guidance import teacher_prediction
    root, _ = setup(tmp_path, monkeypatch)
    owner = construct(root, tmp_path / 'teacher', 'onthefly_gpu')
    try:
        owner._qwen_guidance_blank_encoding = owner.encode_caption('')
        original = owner._qwen_guidance_blank_encoding[0].clone()
        with torch.no_grad(): owner.text_encoder.embed_tokens.weight.add_(.1)
        noisy = torch.randn(1,3,8,12); time = torch.tensor([500.]); selected = torch.ones(1,dtype=torch.bool)
        for frozen in (False, True):
            owner.text_encoder.requires_grad_(not frozen)
            current, mask = owner.encode_caption('')
            assert not torch.equal(current, original)
            with torch.no_grad(): expected = owner.transformer(noisy,time,current,y_mask=mask[None]).x.float()
            actual = teacher_prediction(owner,noisy,time,selected)
            assert torch.equal(actual,expected) and not actual.requires_grad
    finally: owner.cleanup()


@pytest.mark.parametrize('strict', [False, True])
@pytest.mark.parametrize('method', ['full_finetune','lora','relora','controlnet'])
def test_public_te_api_yaml_scope_roundtrip(tmp_path, monkeypatch, strict, method):
    import yaml
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _assert_training_scope_is_nonempty
    root, _ = setup(tmp_path, monkeypatch)
    values = dict(base_model_path=root, training_method=method, train_unet=False,
        train_adapter=False, train_text_encoder=True, text_encoder_lr=.0003, total_steps=2,
        text_encoding_mode='pre_encoded_cache', strict_validation=strict)
    if method not in ('full_finetune','lora','controlnet'):
        with pytest.raises(ValueError, match='Iris train_text_encoder integration is pending'):
            TrainingRunCreateRequest(**values)
        return
    request = TrainingRunCreateRequest(**values)
    generator=TrainingConfigGenerator()
    generate = dict(lora=generator.generate_lora_config,controlnet=generator.generate_controlnet_config,
                    full_finetune=generator.generate_full_finetune_config)[method]
    rendered = generate(request.model_dump(),
        run_name='decoder', base_model_path=root, output_dir=str(tmp_path/'out'),
        dataset_configs=[dict(dataset_id=1,path=str(tmp_path))])
    process = yaml.safe_load(rendered)['config']['process'][0]
    _assert_training_scope_is_nonempty(method,process['train'],architecture='iris_3b')
    restored = _extract_request_params_from_yaml(process,job=method)
    for key in ('train_text_encoder','train_unet','train_adapter','text_encoder_lr','text_encoding_mode'):
        assert restored[key] == values[key]


def test_openapi_te_descriptions_and_method_capabilities_match():
    import yaml
    from api.routes import TrainingRunCreateRequest
    from api.arch_capabilities import TRAINING_FEATURE_UNSUPPORTED, TRAINING_FEATURE_ADVISORY
    spec = yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    public = spec['components']['schemas']['TrainingRunCreateRequest']
    runtime = TrainingRunCreateRequest.model_json_schema()
    assert public['description'] == runtime['description']
    for key in ('train_text_encoder','training_export_format'):
        for field in ('default','description'):
            assert public['properties'][key][field] == runtime['properties'][key][field]
    caps = spec['components']['schemas']['ArchCapabilities']['properties']
    assert caps['training_feature_unsupported']['example']['iris_3b']['text_encoder_training'] == TRAINING_FEATURE_UNSUPPORTED['iris_3b']['text_encoder_training']
    assert caps['training_feature_advisory']['example']['iris_3b']['text_encoder_training'] == TRAINING_FEATURE_ADVISORY['iris_3b']['text_encoder_training']



def test_served_te_capabilities_reach_frontend_method_and_restore_paths(tmp_path):
    import asyncio, json, os, subprocess
    import httpx
    from fastapi import FastAPI
    from api.schema_routes import router
    app = FastAPI(); app.include_router(router,prefix='/api/v1')
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            response = await client.get('/api/v1/schema/arch-capabilities')
            assert response.status_code == 200
            return response.json()
    path = tmp_path/'capabilities.json'; path.write_text(json.dumps(asyncio.run(request())),encoding='utf-8')
    environment = dict(os.environ,SUSHIUI_IRIS_CAPABILITIES_JSON=str(path),
                       SUSHIUI_TEST_TYPESCRIPT_PATH=_shared_repo_path('frontend/node_modules/typescript'))
    result = subprocess.run(['C:/Program Files/nodejs/node.exe','--test','frontend/tests/iris-full-text-training.test.cjs'],
                            env=environment,capture_output=True,text=True,timeout=60)
    assert result.returncode == 0,result.stdout+result.stderr
    assert '# pass 6' in result.stdout and '# skipped 0' in result.stdout


def test_frozen_bundled_decoder_is_preserved_in_subsequent_full_checkpoint(tmp_path, monkeypatch):
    from core.models.iris_3b.text_artifacts import decoder_artifact
    model, cfg, encoder = fixture(tmp_path)
    with torch.no_grad(): encoder.decoder.embed_tokens.weight.add_(.1)
    root = save_model(model,cfg,tmp_path/'bundle.safetensors',text_decoder=decoder_artifact(encoder.decoder))
    owner = FullParameterTrainer(model_path=root,output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',train_text_encoder=False)
    try:
        owner.save_checkpoint(step=1,epoch=1)
        path = owner.output_dir / f"{owner.run_name}_step_000001.safetensors"
        loaded = load_components(path,dtype=torch.float32)
        for key,value in encoder.decoder.state_dict().items():
            assert torch.equal(value,loaded['text_encoder'].decoder.state_dict()[key])
    finally: owner.cleanup()


@pytest.mark.parametrize('rate', [None, 0.])
def test_full_decoder_lr_fallback_and_explicit_zero(tmp_path, monkeypatch, rate):
    root, data = setup(tmp_path, monkeypatch)
    owner = FullParameterTrainer(model_path=root,output_dir=str(tmp_path/'rates'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
        train_text_encoder=True,learning_rate=.0002,text_encoder_lr=rate,
        train_config=dict(seed=17,cfg_uncond_drop_rate=0.))
    try:
        before = {key:value.clone() for key,value in owner.text_encoder.state_dict().items()}
        train(owner,data,2,'onthefly_gpu',1,1)
        group = next(group for group in owner.optimizer.param_groups if group['component']=='text_encoder_1')
        assert group['lr'] == pytest.approx(.0002 if rate is None else rate)
        changed = any(not torch.equal(value,owner.text_encoder.state_dict()[key]) for key,value in before.items())
        assert changed == (rate is None)
    finally: owner.cleanup()


def test_preview_cancellation_restores_trainable_decoder_mode_and_device(tmp_path,monkeypatch):
    from core.training.arch.base_arch import SampleContext
    root,_ = setup(tmp_path,monkeypatch)
    owner = construct(root,tmp_path/'cancel','onthefly_gpu')
    original_device = next(owner.text_encoder.parameters()).device
    def cancelled(): raise RuntimeError('owner cancelled')
    monkeypatch.setattr(owner,'_check_stop_requested',cancelled)
    try:
        ctx=SampleContext(prompt='red fox',width=32,height=32,num_inference_steps=2,guidance_scale=3.,seed=17)
        with pytest.raises(RuntimeError,match='owner cancelled'): owner.arch.sample(owner,ctx)
        assert owner.text_encoder.training and owner.transformer.training
        assert next(owner.text_encoder.parameters()).device == original_device
        assert all(parameter.requires_grad for parameter in owner.text_encoder.parameters())
    finally: owner.cleanup()

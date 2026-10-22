"""Public request/YAML and actual runner construction use native ReLoRA bundles."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
import yaml
from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
from api.param_defaults import TRAINING_DEFAULTS
from core.training.training_config import TrainingConfigGenerator
from core.training import train_runner
from core.training.train_runner import _prepare_training_process_config
from core.models.iris_3b.relora_bundle import validate_bundle
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_full_text_training_test import setup
from iris_3b_control_text_training_test import close
from iris_3b_relora_text_training_test import public_relora_te,run


@pytest.mark.parametrize('te',[False,True])
@pytest.mark.parametrize('strategy',['full_reset','magnitude_pruning','random_pruning'])
def test_public_yaml_runner_merge_ema_and_external_resume(tmp_path,monkeypatch,public_relora_te,te,strategy):
    root,data=setup(tmp_path,monkeypatch)
    from core.training import relora_trainer
    native=relora_trainer.ReLoRATrainer
    def construct(**kwargs):return native(**(kwargs|dict(device='cpu')))
    monkeypatch.setattr(relora_trainer,'ReLoRATrainer',construct)
    tree=ast.parse(Path('backend/core/training/train_runner.py').read_text(encoding='utf-8'))
    main=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='main')
    branch=next(node for node in ast.walk(main) if isinstance(node,ast.If) and ast.unparse(node.test)=="network_type == 'relora'")
    statements=[]
    for node in branch.body:
        statements.append(node)
        if isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='trainer' for target in node.targets):break
    def make(output,resume=None):
        request=TrainingRunCreateRequest(base_model_path=str(root),training_method='relora',
            train_text_encoder=te,train_unet=True,train_adapter=False,lora_rank=4,lora_alpha=6,
            text_encoder_lr=.0002,text_encoder_1_lr=.0003,optimizer='adamw',
            relora_merge_every=2,relora_merge_unit='steps',restart_warmup_steps=2,
            optimizer_reset_strategy=strategy,optimizer_pruning_ratio=.5,
            attention_backend='native',attention_impl='conduit',weight_dtype='fp32',training_dtype='fp32',
            output_dtype='fp32',mixed_precision=False,gradient_checkpointing=True,
            text_encoding_mode='pre_encoded_cache',use_ema=True,ema_decay=.5,ema_device='cpu',
            seed=17,cfg_uncond_drop_rate=0.,total_steps=8,resume_from_checkpoint=resume)
        values=request.model_dump();values['_explicit_fields']=sorted(request.model_fields_set)
        rendered=TrainingConfigGenerator.generate_relora_config(values,run_name='public',base_model_path=str(root),output_dir=str(output))
        process,train,network,method=_prepare_training_process_config(yaml.safe_load(rendered),str(root))
        assert method=='relora' and train['train_text_encoder']==te
        restored=_extract_request_params_from_yaml(process,job=method)
        for key in ('train_text_encoder','text_encoder_1_lr','relora_merge_every','relora_merge_unit','restart_warmup_steps','optimizer_reset_strategy','optimizer_pruning_ratio','lora_rank','lora_alpha','lora_dtype'):
            assert restored[key]==values[key]
        scope=dict(vars(train_runner),process_config=process,train_config=train,network_config=network,run_id=44,
            TRAINING_DEFAULTS=TRAINING_DEFAULTS,run=SimpleNamespace(base_model_path=str(root),output_dir=str(output),run_name='public'))
        exec(compile(ast.Module(body=statements,type_ignores=[]),'actual-relora-runner','exec'),scope)
        owner=scope['trainer']
        assert owner.relora_merge_every==2 and owner.optimizer_reset_strategy==strategy
        assert owner.text_encoder_1_lr==.0003 and owner.train_text_encoder==te
        return owner
    def snapshot(owner):
        return dict(model=deepcopy(owner.transformer.state_dict()),decoder=deepcopy(owner.text_encoder.state_dict()),
            optimizer=deepcopy(owner.optimizer.state_dict()),ema=deepcopy(owner.ema_shadow),
            ema_steps=owner._ema_step_counter,merges=owner.merge_count,epoch=owner.lr_scheduler.last_epoch,rng=torch.get_rng_state().clone())
    owner=make(tmp_path/'source');resumed=None
    try:
        run(owner,data,'pre_encoded_cache',2,2)
        final=snapshot(owner)
        assert owner.merge_count>0
        checkpoint=owner.output_dir/'public_step_000006.safetensors'
        assert validate_bundle(checkpoint)['ema']
        resumed=make(tmp_path/'destination',str(checkpoint))
        run(resumed,data,'pre_encoded_cache',2,2)
        close(snapshot(resumed),final)
    finally:
        for actual in (resumed,owner):
            if actual is not None:actual.cleanup()


@pytest.mark.parametrize('format',['int8','int8_convrot'])
def test_decoder_only_packed_transformer_refuses_before_training(tmp_path,monkeypatch,public_relora_te,format):
    from iris_3b_text_artifacts_test import fixture
    from core.models.iris_3b.vendor.models import IrisDiT
    from core.models.iris_3b.quantization import convert_model
    from core.models.iris_3b.loader import save_model
    from core.training.relora_trainer import ReLoRATrainer
    _,cfg,_=fixture(tmp_path)
    cfg.model.hidden_size=256;cfg.model.num_heads=8;cfg.model.num_kv_heads=2
    model=IrisDiT(cfg.model)
    assert convert_model(model,format)['converted']>0
    path=save_model(model,cfg,tmp_path/'packed.safetensors')
    with pytest.raises(ValueError,match='floating transformer companion'):
        ReLoRATrainer(model_path=str(path),output_dir=str(tmp_path/'run'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
            train_unet=False,train_text_encoder=True,lora_rank=4,lora_alpha=6)


@pytest.mark.parametrize('algorithm,decompose',[('loha',False),('lokr',False),('lora',True),('loha',True),('lokr',True)])
def test_direct_algebra_refusal_before_native_loader(tmp_path,monkeypatch,algorithm,decompose):
    from core.training.relora_trainer import ReLoRATrainer
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',lambda *a,**k:pytest.fail('Refusal loaded weights'))
    with pytest.raises(ValueError,match='ordinary LoRA without weight decomposition'):
        ReLoRATrainer(model_path='unopened',output_dir=str(tmp_path),adapter_algorithm=algorithm,weight_decompose=decompose)

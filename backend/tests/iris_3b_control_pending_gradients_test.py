"""Control TE exposure checkpoints resume gradients inside GAS windows."""
from copy import deepcopy
import json
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_full_text_training_test import setup
from iris_3b_control_text_training_test import public_control_te,make,close
from core.models.iris_3b.control_bundle import validate_bundle,bundle_path


@pytest.mark.parametrize('kind',['lllite','standard'])
@pytest.mark.parametrize('ema',[False,True])
def test_actual_control_te_pending_gradients_resume_matches_continuous(tmp_path,monkeypatch,public_control_te,kind,ema):
    root,data=setup(tmp_path,monkeypatch)
    for item in data.items:item['reference_images']=[item['image_path']]
    concept=dict(enabled=True,min_items_per_concept=1,focus_batches=2,local_swap_window=0,
                 batch_multiplier=2,batch_multiplier_mode='fixed',batch_multiplier_min=2,batch_multiplier_max=3)
    mode='cpu_prefetch' if ema else 'onthefly_gpu'
    def owner(folder,resume=None):
        from core.training.iris_3b_control_trainer import Iris3BControlTrainer
        return Iris3BControlTrainer(model_path=str(root),output_dir=str(folder),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
            controlnet_type=kind,lllite_conditioning_channels=5,lllite_rank=3,
            text_encoder_lr=.0002,text_encoder_1_lr=.0003,resume_from_checkpoint=resume,
            train_config=dict(seed=17,train_text_encoder=True,gradient_checkpointing=True,
                cfg_uncond_drop_rate=0.,text_encoding_mode=mode,use_ema=ema,ema_decay=.5,ema_device='cpu',
                concept_batch_order=concept,gradient_accumulation_steps=3))
    def train(actual):
        actual.train([data],num_epochs=4,total_steps=8,batch_size=2,optimizer_type='adamw',
                     gradient_accumulation_steps=3,multi_noise_timesteps=2,save_every_n_steps=2,
                     sample_every_n_steps=0,max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20,
                     enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='onthefly_gpu',
                     text_encoding_mode=mode,concept_batch_order=concept,resume_from_checkpoint=actual.resume_from_checkpoint)
    from core.training.ops import iris_3b_ops
    trace=[];original=iris_3b_ops.train_step
    def record(*args,**kwargs):
        trace.append(torch.get_rng_state().clone())
        return original(*args,**kwargs)
    monkeypatch.setattr(iris_3b_ops,'train_step',record)
    baseline=owner(tmp_path/'baseline/run');resumed=None
    try:
        budgets=[];estimate=baseline._estimate_checkpoint_set_bytes
        def record_budget(parts):
            result=estimate(parts)
            if not parts:budgets.append(result)
            return result
        monkeypatch.setattr(baseline,'_estimate_checkpoint_set_bytes',record_budget)
        train(baseline)
        checkpoint=baseline.output_dir/'run_step_000002.safetensors'
        baseline_trace=list(trace);trace.clear()
        rng_before=torch.get_rng_state().clone()
        record=validate_bundle(checkpoint,baseline)
        torch.testing.assert_close(torch.get_rng_state(),rng_before,rtol=0,atol=0)
        assert record['schema_version']==3 and record['gradients']
        receipt=bundle_path(checkpoint);original_receipt=receipt.read_bytes()
        legacy=deepcopy(record);legacy['schema_version']=2;legacy.pop('repa')
        receipt.write_text(json.dumps(legacy),encoding='utf-8')
        assert validate_bundle(checkpoint,baseline)['schema_version']==2
        receipt.write_bytes(original_receipt)
        assert budgets and budgets[0]>=sum((checkpoint.parent/name).stat().st_size for name in record['files'])
        state=json.loads(checkpoint.with_name(checkpoint.stem+'_state.json').read_text(encoding='utf-8'))
        reference=state['occurrence_gradients'];assert reference and reference['gas']==3
        assert reference['file'] in record['files']
        configured=baseline.config['concept_batch_order'];baseline.config['concept_batch_order']=None
        with pytest.raises(ValueError,match='multiplier selection'):validate_bundle(checkpoint,baseline)
        baseline.config['concept_batch_order']=configured
        gradient_file=checkpoint.parent/reference['file'];original_gradient=gradient_file.read_bytes()
        gradient_file.write_bytes(original_gradient+b'corrupt')
        with pytest.raises(ValueError,match='SHA-256'):validate_bundle(checkpoint,baseline)
        gradient_file.write_bytes(original_gradient)
        pending=torch.load(checkpoint.parent/reference['file'],map_location='cpu',weights_only=True)
        assert pending['gradients'] and all(torch.isfinite(g).all() for g in pending['gradients'].values())
        expected=dict(control=deepcopy(baseline.controlnet.state_dict()),decoder=deepcopy(baseline.text_encoder.state_dict()),
                      optimizer=deepcopy(baseline.optimizer.state_dict()),shadow=deepcopy(baseline.ema_shadow),
                      rng=torch.get_rng_state().clone(),scheduler=baseline.lr_scheduler.last_epoch,counter=baseline._ema_step_counter)
        resumed=owner(tmp_path/'resumed/run',str(checkpoint))
        # A same-named destination sidecar must never shadow the explicit source.
        destination=resumed.output_dir/reference['file']
        wrong=deepcopy(pending)
        for g in wrong['gradients'].values():g.zero_()
        torch.save(wrong,destination)
        train(resumed)
        assert len(trace)==len(baseline_trace)-2
        for actual,wanted in zip(trace,baseline_trace[2:]):
            torch.testing.assert_close(actual,wanted,rtol=0,atol=0)
        close(dict(control=deepcopy(resumed.controlnet.state_dict()),decoder=deepcopy(resumed.text_encoder.state_dict()),
                   optimizer=deepcopy(resumed.optimizer.state_dict()),shadow=deepcopy(resumed.ema_shadow),
                   rng=torch.get_rng_state().clone(),scheduler=resumed.lr_scheduler.last_epoch,counter=resumed._ema_step_counter),expected)
        assert bundle_path(resumed.output_dir/'run_step_000004.safetensors').is_file()
    finally:
        for actual in (resumed,baseline):
            if actual is not None:actual.cleanup()

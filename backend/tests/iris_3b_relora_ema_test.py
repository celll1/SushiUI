"""Iris ReLoRA EMA follows effective dense weights through basis changes."""
from copy import deepcopy
from contextlib import ExitStack
import pytest
import torch
from core.training.relora_trainer import ReLoRATrainer
from core.training.ema_stash import EmaParameterStash
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_relora_text_training_test import experimental_te


def effective_ema_prediction(owner,*,conditioning=False):
    stash=EmaParameterStash(owner._ema_param_order)
    training=owner.transformer.training
    try:
        stash.capture();stash.mutating=True
        with torch.no_grad():
            for name,param in owner._ema_param_order:
                param.copy_(owner.ema_shadow[name].to(param))
            owner.transformer.eval()
            pixels=torch.linspace(-1,1,3*16*16).reshape(1,3,16,16)
            with ExitStack() as stack:
                if hasattr(owner,"_iris_relora_ema_targets"):
                    from core.models.iris_3b.relora_ema import zero_adapter_ups
                    stack.enter_context(zero_adapter_ups(owner))
                encoded=owner.iris_3b_encoder.encode(["red fox"])
                value=owner.transformer(pixels,torch.tensor([400.]),encoded.embeddings,y_mask=encoded.mask).x.clone()
                return (value,encoded.embeddings.clone(),encoded.mask.clone()) if conditioning else value
    finally:
        stash.restore();stash.close()
        owner.transformer.train(training)


def test_merge_itself_preserves_effective_ema_prediction(tmp_path,monkeypatch):
    initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    monkeypatch.setattr(ReLoRATrainer,"_refuse_unsupported_relora",staticmethod(lambda _:None))
    owner=ReLoRATrainer(model_path=str(root),output_dir=str(tmp_path/"run"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,attention_backend="native",
        lora_rank=4,lora_alpha=6,learning_rate=.01,relora_merge_every=2,restart_warmup_steps=0,
        train_config=dict(seed=17,use_ema=True,ema_decay=.5,ema_device="cpu"))
    merge=owner.perform_merge_reinit_cycle
    changes=[]
    def cycle(*args):
        before=effective_ema_prediction(owner)
        result=merge(*args)
        after=effective_ema_prediction(owner)
        changes.append((before,after))
        torch.testing.assert_close(after,before,rtol=2e-5,atol=1e-6)
        return result
    monkeypatch.setattr(owner,"perform_merge_reinit_cycle",cycle)
    try:
        owner.train([data],num_epochs=4,total_steps=4,batch_size=1,save_every_n_steps=2,
            sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
        assert len(changes)==2
    finally:
        owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("te,hybrid,cadence,denoiser,repa_enabled",[
    (False,False,1,True,False),(False,True,2,True,False),
    (True,False,1,True,False),(True,False,2,True,False),
    (True,False,1,False,False),(False,True,2,True,True)])
def test_dense_ema_oracle_export_and_continuation(tmp_path,monkeypatch,experimental_te,
                                                te,hybrid,cadence,denoiser,repa_enabled):
    from iris_3b_full_text_training_test import setup as text_setup
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.loader import save_model,load_components
    from core.models.iris_3b.residual_unet import stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.models.iris_3b.relora_artifacts import resolve_base
    from core.models.iris_3b.lora import generation_adapters
    from safetensors import safe_open
    root,data=text_setup(tmp_path,monkeypatch)
    config=dict(seed=17,use_ema=True,ema_decay=.5,ema_update_every=cadence,ema_device="cpu",
                gradient_checkpointing=True,cfg_uncond_drop_rate=0.)
    if hybrid:
        model,cfg,spec=fixture()
        root=save_model(model,cfg,tmp_path/"base.safetensors")
        config.update(dit_rewiring_mode="configure",dit_rewiring_spec=default_hybrid_spec(spec,stream_widths(cfg.model)))
    if repa_enabled:
        from core.training import repa
        from iris_3b_repa_test import Teacher
        monkeypatch.setattr(repa,"assert_repa_teacher_fixed_resolution",lambda *a,**k:16)
        monkeypatch.setattr(repa,"load_repa_encoder",lambda *a,**k:(Teacher(),3,16))
        config.update(repa_enable=True,repa_encoder_source="siglip2",repa_siglip2_repo="tiny-test",
                      repa_align_depth=1,repa_encoder_resolution=16,repa_weight=.6,repa_proj_lr_factor=2.)
    args=dict(model_path=root,device="cpu",weight_dtype="fp32",training_dtype="fp32",
        mixed_precision=False,attention_backend="native",lora_rank=4,lora_alpha=6,
        train_unet=denoiser,train_text_encoder=te,learning_rate=.001,relora_merge_every=2,restart_warmup_steps=2,
        train_config=config)
    train=dict(num_epochs=10,total_steps=8,batch_size=2,multi_noise_timesteps=2,
        save_every_n_steps=2,sample_every_n_steps=0,max_step_saves_to_keep=20,
        max_optimizer_saves_to_keep=20,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode="onthefly_gpu" if te else "pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
    owner=ReLoRATrainer(**args,output_dir=str(tmp_path/"run"))
    resumed=None
    update=owner._update_ema
    observations=[]
    def oracle():
        expected={name:value.clone() for name,value in owner.ema_shadow.items()}
        count=owner._ema_step_counter+1
        if count%cadence==0:
            decay=.5**cadence
            for name,param in owner._ema_param_order:
                layer=owner._iris_relora_ema_targets.get(name)
                if layer is not None:
                    value=layer.original_module.weight.detach().float()+float(layer.scale)*torch.matmul(
                        layer.lora_up.weight.detach().float(),layer.lora_down.weight.detach().float())
                else:
                    value=param.detach().float()
                expected[name]=decay*expected[name]+(1-decay)*value.cpu()
        update()
        for name,value in owner.ema_shadow.items():
            torch.testing.assert_close(value,expected[name],rtol=2e-5,atol=1e-6)
        observations.append(count)
    monkeypatch.setattr(owner,"_update_ema",oracle)
    try:
        owner.train([data],**train)
        assert observations==list(range(1,9)) and owner.merge_count==4
        from core.models.iris_3b.relora_artifacts import native_base,bundled_decoder
        with native_base(owner.transformer) as base:
            size=sum(value.numel()*value.element_size() for value in base.state_dict().values())
        decoder=bundled_decoder(owner)
        if decoder is not None:
            with native_base(decoder) as base:
                size+=sum(value.numel()*value.element_size() for value in base.state_dict().values())
        assert owner._estimate_checkpoint_set_bytes([])>=2*size+sum(
            value.numel()*value.element_size() for value in owner.ema_shadow.values())
        shadow=deepcopy(owner.ema_shadow)
        final_weights=[deepcopy(module.state_dict()) for module in (owner.transformer,owner.text_encoder)]
        rng=torch.get_rng_state().clone()
        optimizer=deepcopy(owner.optimizer.state_dict())
        projector=deepcopy(owner.repa_projector.state_dict()) if repa_enabled else None
        expected,embeddings,mask=effective_ema_prediction(owner,conditioning=True)
        path=owner.output_dir/"run_ema_step_000008.safetensors"
        with safe_open(path,framework="pt") as handle:
            metadata=handle.metadata()
        loaded=load_components(resolve_base(path,metadata),dtype=torch.float32)
        with generation_adapters(loaded["transformer"],[dict(path=str(path))],
                                 decoder=loaded["text_encoder"].decoder,resolve_path=lambda value:value):
            encoded=loaded["text_encoder"].encode(["red fox"])
            torch.testing.assert_close(encoded.embeddings,embeddings,rtol=2e-5,atol=1e-6)
            assert torch.equal(encoded.mask,mask)
            pixels=torch.linspace(-1,1,3*16*16).reshape(1,3,16,16)
            with torch.no_grad():
                actual=loaded["transformer"](pixels,torch.tensor([400.]),encoded.embeddings,y_mask=encoded.mask).x
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=1e-6)
        if repa_enabled:
            from core.training.repa import repa_sidecar_path
            from safetensors.torch import load_file
            saved_projector=load_file(repa_sidecar_path(path))
            names={id(param):name for name,param in owner._ema_param_order}
            for name,param in owner.repa_projector.named_parameters():
                torch.testing.assert_close(saved_projector[name],shadow[names[id(param)]],rtol=0,atol=0)
        live=owner.output_dir/"run_step_000006.safetensors"
        resumed=ReLoRATrainer(**args,output_dir=str(tmp_path/"resume"/"run"),resume_from_checkpoint=str(live))
        resumed.train([data],**train)
        assert torch.equal(rng,torch.get_rng_state())
        assert resumed._ema_step_counter==8 and resumed.merge_count==4
        assert set(resumed.ema_shadow)==set(shadow)
        for name,value in resumed.ema_shadow.items():
            torch.testing.assert_close(value,shadow[name],rtol=2e-5,atol=1e-6)
        current=resumed.optimizer.state_dict()
        assert current["param_groups"]==optimizer["param_groups"]
        assert current["state"].keys()==optimizer["state"].keys()
        for index,state in current["state"].items():
            for name,value in state.items():
                reference=optimizer["state"][index][name]
                if torch.is_tensor(value):
                    torch.testing.assert_close(value,reference,rtol=2e-5,atol=1e-6)
                else:
                    assert value==reference
        if projector is not None:
            for name,value in resumed.repa_projector.state_dict().items():
                torch.testing.assert_close(value,projector[name],rtol=2e-5,atol=1e-6)
        for module,reference in zip((resumed.transformer,resumed.text_encoder),final_weights):
            for name,value in module.state_dict().items():
                torch.testing.assert_close(value,reference[name],rtol=2e-5,atol=1e-6)
    finally:
        for active in (resumed,owner):
            if active is not None:
                active.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("te",[False,True])
def test_dense_shadow_validation_and_ema_export_failure_preserve_live_state(tmp_path,monkeypatch,experimental_te,te):
    from core.models.iris_3b.relora_ema import restore
    if te:
        from iris_3b_full_text_training_test import setup as text_setup
        root,data=text_setup(tmp_path,monkeypatch)
    else:
        initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    monkeypatch.setattr(ReLoRATrainer,"_refuse_unsupported_relora",staticmethod(lambda _:None))
    owner=ReLoRATrainer(model_path=str(root),output_dir=str(tmp_path/"run"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,attention_backend="native",
        train_text_encoder=te,lora_rank=4,lora_alpha=6,relora_merge_every=2,restart_warmup_steps=0,
        train_config=dict(seed=17,use_ema=True,ema_decay=.5,ema_device="cpu"))
    try:
        owner.train([data],num_epochs=1,total_steps=1,batch_size=1,save_every_n_steps=1,
            sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
        shadows=deepcopy(owner.ema_shadow)
        live=[deepcopy(module.state_dict()) for module in (owner.transformer,owner.text_encoder)]
        counter=owner._ema_step_counter
        name=next(iter(shadows))
        for fault in ("missing","extra","shape","dtype","nonfinite","counter","legacy"):
            saved=dict(shadow=deepcopy(shadows),step_counter=counter)
            if fault=="missing":saved["shadow"].pop(name)
            if fault=="extra":saved["shadow"]["extra"]=torch.ones(1)
            if fault=="shape":saved["shadow"][name]=torch.ones(1)
            if fault=="dtype":saved["shadow"][name]=saved["shadow"][name].double()
            if fault=="nonfinite":saved["shadow"][name].flatten()[0]=float("nan")
            if fault=="counter":saved["step_counter"]=True
            if fault=="legacy":saved["shadow"]={"old_lora_up":torch.ones(1)}
            path=tmp_path/f"{fault}.pt";torch.save(saved,path)
            with pytest.raises(ValueError,match="Iris ReLoRA"):
                restore(owner,path,1)
            assert owner._ema_step_counter==counter
            for key,value in owner.ema_shadow.items():
                torch.testing.assert_close(value,shadows[key],rtol=0,atol=0)
        attempts=[]
        def fail(*args):
            attempts.append(True)
            raise OSError("injected EMA export failure")
        monkeypatch.setattr(owner.adapter,"save_checkpoint",fail)
        owner._save_ema_checkpoint(1,0)
        assert attempts==[True]
        for module,reference in zip((owner.transformer,owner.text_encoder),live):
            for key,value in module.state_dict().items():
                torch.testing.assert_close(value,reference[key],rtol=0,atol=0)
        for key,value in owner.ema_shadow.items():
            torch.testing.assert_close(value,shadows[key],rtol=0,atol=0)
    finally:
        owner.cleanup()
    assert not torch.cuda.is_initialized()

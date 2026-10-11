"""Real ReLoRA fused updates through the CPU mutable-transfer engine oracle."""
from copy import deepcopy
import pytest
import torch
from core.training.relora_trainer import ReLoRATrainer
from core.training.base_trainer import all_optimizers
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_memory_test import cpu_conductor
from iris_3b_checkpoint_offload_test import options as checkpoint_options


def states(owner):
    names={id(param):name for name,param in owner.transformer.named_parameters()}
    result={}
    for optimizer in all_optimizers(owner):
        for param,state in optimizer.state.items():
            if state:
                name=names[id(param)]
                assert name not in result
                result[name]=deepcopy(state)
    return result


def close(actual,expected,path="root"):
    if torch.is_tensor(expected):
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=1e-6,msg=lambda message:path+": "+message)
    elif isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for name,value in expected.items():close(actual[name],value,path+"."+str(name))
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for index,(left,right) in enumerate(zip(actual,expected)):close(left,right,path+"."+str(index))
    else:
        assert actual==expected


@pytest.mark.parametrize("optimizer,ema,offload,residual,strategy",[
    ("adafactor",False,"off",False,"full_reset"),
    ("adafactor",True,"blocking",True,"magnitude_pruning"),
    ("adamw_groups",False,"pinned",False,"random_pruning"),
    ("adamw_groups",True,"both",True,"full_reset")])
def test_real_fused_merge_offload_and_resume(tmp_path,monkeypatch,optimizer,ema,offload,residual,strategy):
    initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    from iris_3b_full_trainer_test import Encoder
    class LayeredEncoder(Encoder):
        def encode(self,prompts):
            encoding=super().encode(prompts)
            states=encoding.embeddings
            offsets=torch.arange(states[0].numel(),dtype=states.dtype).reshape(states.shape[1:])
            states.add_(offsets.mul(.17).sin())
            states.mul_(encoding.mask[...,None,None])
            return encoding
    monkeypatch.setattr('core.models.iris_3b.text_encoder.IrisTextEncoder',lambda cfg,**kwargs:LayeredEncoder(cfg))
    data.items=data.items*4
    if residual:
        from iris_3b_rewiring_test import fixture
        from core.models.iris_3b.residual_unet import restore_topology
        from core.models.iris_3b.loader import save_model
        model,cfg,spec=fixture();restore_topology(model,spec)
        root=save_model(model,cfg,tmp_path/"residual.safetensors")
    monkeypatch.setattr(ReLoRATrainer,"_refuse_unsupported_relora",staticmethod(lambda _:None))
    args=dict(model_path=str(root),device="cpu",weight_dtype="fp32",training_dtype="fp32",
        mixed_precision=False,attention_backend="native",lora_rank=4,lora_alpha=6,
        relora_merge_every=2,restart_warmup_steps=2,
        optimizer_reset_strategy=strategy,optimizer_pruning_ratio=.5,
        train_config=dict(seed=17,gradient_checkpointing=True,use_ema=ema,ema_decay=.5,ema_device="cpu",
                          **checkpoint_options(offload)))
    train=dict(num_epochs=10,total_steps=8,batch_size=1,max_grad_norm=0,
        multi_noise_timesteps=1,optimizer_type="adamw" if optimizer=="adamw_groups" else optimizer,
        save_every_n_steps=2,sample_every_n_steps=0,max_step_saves_to_keep=20,
        max_optimizer_saves_to_keep=20,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
    def attach(owner):
        layers=list(owner.transformer.blocks)+list(owner.transformer.pixel_blocks)
        conductor=cpu_conductor(layers,2);conductor.register_hooks()
        owner.layer_offload_conductor=conductor
        owner.transformer._layer_offload_conductor=conductor
        owner.blocks_to_swap=conductor.blocks_to_swap
        owner.num_optimizer_groups=len(layers) if optimizer=="adamw_groups" else 0
        return conductor
    from core.training.ops import iris_3b_ops
    native_step=iris_3b_ops.train_step
    traces=[]
    def trace(owner,ctx):
        row=dict(weights=deepcopy(owner.transformer.state_dict()),rng=torch.get_rng_state().clone(),
                 rates=sorted({group["lr"] for opt in all_optimizers(owner) for group in opt.param_groups}))
        result=native_step(owner,ctx)
        row["loss"]=result[0].detach().clone()
        traces.append(row)
        return result
    monkeypatch.setattr(iris_3b_ops,"train_step",trace)
    reference=None
    reference_traces=None
    for streamed in (False,True):
        owner=ReLoRATrainer(**args,output_dir=str(tmp_path/("streamed" if streamed else "resident")/"run"))
        resumed=None
        try:
            conductor=attach(owner) if streamed else None
            traces.clear()
            owner.train([data],**train)
            actual=dict(weights=deepcopy(owner.transformer.state_dict()),moments=states(owner),
                        shadow=deepcopy(owner.ema_shadow),counter=owner._ema_step_counter,
                        rng=torch.get_rng_state().clone(),merges=owner.merge_count,
                        scheduler=owner.lr_scheduler.last_epoch)
            assert owner.merge_count==4
            assert owner._ema_step_counter==(8 if ema else 0)
            if not streamed:
                reference=actual
                reference_traces=deepcopy(traces)
                continue
            assert conductor.engine.stats().d2h_bytes>0
            assert owner.fused_optimizer_groups is not None if optimizer=="adamw_groups" else owner.use_fused_backward
            assert len(traces)==len(reference_traces)
            for index,(current,expected) in enumerate(zip(traces,reference_traces)):
                close(current,expected,f"forward{index}")
            close(actual,reference)
            checkpoint=owner.output_dir/"run_step_000006.safetensors"
            assert checkpoint.is_file()
            resumed=ReLoRATrainer(**args,output_dir=str(tmp_path/"resume"/"run"),resume_from_checkpoint=str(checkpoint))
            replay=attach(resumed)
            resumed.train([data],**train)
            close(dict(weights=deepcopy(resumed.transformer.state_dict()),moments=states(resumed),
                       shadow=deepcopy(resumed.ema_shadow),counter=resumed._ema_step_counter,
                       rng=torch.get_rng_state().clone(),merges=resumed.merge_count,
                       scheduler=resumed.lr_scheduler.last_epoch),reference)
            assert replay.engine.stats().d2h_bytes>0
        finally:
            for current in (resumed,owner):
                if current is not None:current.cleanup()
    assert not torch.cuda.is_initialized()


def test_dense_ema_reads_completed_mutable_master_transfers():
    from types import SimpleNamespace
    parameter=torch.nn.Parameter(torch.tensor([1.]))
    shadow=torch.tensor([2.])
    owner=SimpleNamespace(is_iris_3b=True,use_ema=True,_ema_step_counter=0,ema_update_every=1,
        ema_decay=.5,_ema_param_order=[('aux',parameter)],ema_shadow={'aux':shadow},
        _iris_relora_ema_targets={})
    def complete_transfer():
        with torch.no_grad():parameter.fill_(6.)
    owner._flush_layer_offload_conductors=complete_transfer
    ReLoRATrainer._update_ema(owner)
    torch.testing.assert_close(shadow,torch.tensor([4.]),rtol=0,atol=0)
    assert owner._ema_step_counter==1

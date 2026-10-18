"""Full/Qwen/EMA compiled updates and pending-gradient continuation on CPU AOT."""
from copy import deepcopy
import shutil
import pytest
import torch
from moss_image_compile_test import backend


@pytest.mark.parametrize('profile',['native','gated','hybrid_recompute'])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_actual_full_qwen_ema_pending_resume_and_generation(tmp_path,monkeypatch,profile,checkpointing):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_full_text_test import owner,dataset,train
    from core.models.moss_image.loader import load_components
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.model import MOSSImageScheduler
    graphs,calls=backend(monkeypatch);torch.manual_seed(19);source(tmp_path,profile)
    from core.training.ops import moss_image_ops
    noise_trace=[];original_noise=moss_image_ops.training_noise_like
    def noise(trainer,reference):
        value=original_noise(trainer,reference);noise_trace.append(value.clone());return value
    monkeypatch.setattr(moss_image_ops,'training_noise_like',noise)
    data=dataset(tmp_path)
    config=dict(joint=True,checkpointing=checkpointing,use_ema=True,ema_decay=.7,ema_update_every=2,
        torch_compile_dynamic=False,gradient_accumulation_steps=3,optimizer='adamw')
    def make(folder,mode,resume=None):return owner(tmp_path,folder,resume=resume,torch_compile=mode,**config)
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=2,
        text_encoding_mode='onthefly_gpu',sample_every_n_steps=2,sample_prompts=[dict(positive='a cat')],
        sample_steps=1,sample_width=32,sample_height=32,sample_seed=17,sample_guidance_scale=1.,sample_image_format='png')
    eager=make(tmp_path/'eager'/'run','off');train(eager,data,**options)
    eager_noise=noise_trace[:];noise_trace.clear()
    compiled=make(tmp_path/'compiled'/'run','default');keys=set(compiled.transformer.state_dict())
    train(compiled,data,**options)
    assert len(eager_noise)==len(noise_trace) and all(torch.equal(a,b) for a,b in zip(eager_noise,noise_trace))
    assert graphs and list(compiled.output_dir.glob('samples/*.png'))
    assert all(entry['status']=='executed' for entry in compiled.transformer._moss_compile_report['blocks'].values())
    for component in ('transformer','text_encoder'):
        for name,value in getattr(eager,component).state_dict().items():
            torch.testing.assert_close(value,getattr(compiled,component).state_dict()[name],atol=1e-5,rtol=2e-6,msg=lambda detail:name+" "+detail)
    assert keys==set(compiled.transformer.state_dict()) and not any('_orig_mod' in name for name in keys)
    state=torch.load(compiled.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)[RUNTIME_KEY]
    assert state['gradients'] and state['recipe']['block_compile']['mode']=='default'
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in compiled.output_dir.glob('run_step_000002*'):shutil.copy2(path,folder/path.name)
    resumed=make(folder,'default','latest');train(resumed,data,'latest',**options)
    for component in ('transformer','text_encoder'):
        for name,value in getattr(compiled,component).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,component).state_dict()[name],atol=1e-6,rtol=1e-6,msg=name)
    for name,value in compiled.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[name],atol=1e-6,rtol=1e-6)
    left=compiled.optimizer.state_dict()['state'];right=resumed.optimizer.state_dict()['state'];assert left.keys()==right.keys()
    for index,values in left.items():
        for name,value in values.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,right[index][name],atol=1e-6,rtol=1e-6)
            else:assert value==right[index][name]
    loaded=load_components(compiled.output_dir/'run_step_000006.safetensors',torch_dtype=torch.float32)
    for name in ('transformer','text_encoder'):
        getattr(compiled,name).eval();loaded[name].eval()
        for key,value in getattr(compiled,name).state_dict().items():torch.testing.assert_close(value,loaded[name].state_dict()[key],atol=0,rtol=0)
    def generate(model,encoder,tokenizer):
        text,mask=encode_prompts(encoder,tokenizer,['a cat'],device='cpu',max_sequence_length=32)
        with torch.no_grad():return sample_latents(model,MOSSImageScheduler(),text,mask,negative=None,negative_mask=None,
            height=32,width=32,steps=1,cfg=1.,generator=torch.Generator().manual_seed(17),uncond_skip_layers=[],
            slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.)
    torch.testing.assert_close(generate(compiled.transformer,compiled.text_encoder,compiled.tokenizer),
        generate(loaded['transformer'],loaded['text_encoder'],loaded['tokenizer']),atol=1e-6,rtol=1e-6)
    invalid=make(folder,'off','latest')
    with pytest.raises(ValueError,match='recipe|runtime|contract'):train(invalid,data,'latest',**options)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['default','reduce-overhead','max-autotune','max-autotune-no-cudagraphs'])
def test_public_compile_options_create_edit_and_yaml(tmp_path,monkeypatch,mode):
    from moss_image_loader_test import saved_components
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();saved_components(root)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',model_path_override=str(root/'base'),
        extra_training_options=dict(torch_compile=mode,torch_compile_dynamic=True))

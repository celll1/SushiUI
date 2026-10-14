"""BF16 reference Full training and complete-conditioner continuation on CPU."""
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from PIL import Image
from safetensors import safe_open

from iris_3b_full_trainer_test import cpu_threads
from iris_3b_full_vision_training_test import reference_package, train
from iris_3b_encoder_override_test import owner as generation_owner
from iris_3b_generation_test import request
from core.training.full_parameter_trainer import FullParameterTrainer
from core.models.iris_3b.loader import load_model, save_model, load_reference_components


def construct(base, output, denoiser, decoder, mixed, resume=None):
    return FullParameterTrainer(model_path=base, output_dir=str(output), device='cpu',
        weight_dtype='bf16', training_dtype='bf16', output_dtype='bf16', mixed_precision=mixed,
        attention_backend='native', train_unet=denoiser, train_text_encoder=decoder,
        learning_rate=.002, text_encoder_lr=.002, resume_from_checkpoint=resume,
        train_config=dict(seed=17, cfg_uncond_drop_rate=0., train_vision_encoder=True,
            use_reference_images=True, iris_reference_max_tokens=8, vision_encoder_lr=.003,
            gradient_checkpointing=True, use_ema=True, ema_decay=.7))


@pytest.mark.parametrize('mixed',[False,True])
@pytest.mark.parametrize('denoiser,decoder', [(False,False),(False,True),(True,True)])
def test_bf16_dense_reference_full_resume_and_generation(reference_package,tmp_path,denoiser,decoder,mixed):
    base,data=reference_package
    model,cfg=load_model(base,dtype=torch.float32)
    cfg.text_encoder=replace(cfg.text_encoder,dtype='bfloat16')
    save_model(model,cfg,base)
    expected=construct(base,tmp_path/'expected',denoiser,decoder,mixed)
    initial=resumed=None
    try:
        train(expected,data,4,2,2)
        rng=torch.get_rng_state().clone()
        initial=construct(base,tmp_path/'run',denoiser,decoder,mixed)
        before={key:deepcopy(module.state_dict()) for key,module in (
            ('vision',initial.iris_3b_vision),('decoder',initial.text_encoder),('dit',initial.transformer))}
        train(initial,data,2,2,2)
        for key,module,changed in (('vision',initial.iris_3b_vision,True),
            ('decoder',initial.text_encoder,decoder),('dit',initial.transformer,denoiser)):
            assert all(p.dtype==torch.bfloat16 and torch.isfinite(p).all() for p in module.parameters())
            assert any(not torch.equal(value,before[key][name]) for name,value in module.state_dict().items()) is changed
        resumed=construct(base,tmp_path/'run',denoiser,decoder,mixed,resume='latest')
        for previous,current in ((initial.iris_3b_vision,resumed.iris_3b_vision),
            (initial.text_encoder,resumed.text_encoder),(initial.transformer,resumed.transformer)):
            for name,value in previous.state_dict().items():
                torch.testing.assert_close(value,current.state_dict()[name],rtol=0,atol=0)
        train(resumed,data,4,2,2)
        assert torch.equal(rng,torch.get_rng_state())
        for previous,current in ((expected.iris_3b_vision,resumed.iris_3b_vision),
            (expected.text_encoder,resumed.text_encoder),(expected.transformer,resumed.transformer)):
            for name,value in previous.state_dict().items():
                torch.testing.assert_close(value,current.state_dict()[name],rtol=0,atol=0)
        for name,value in expected.ema_shadow.items():
            torch.testing.assert_close(value,resumed.ema_shadow[name],rtol=0,atol=0)
        left,right=expected.optimizer.state_dict()['state'],resumed.optimizer.state_dict()['state']
        assert left.keys()==right.keys()
        for index,values in left.items():
            assert values.keys()==right[index].keys()
            for name,value in values.items():
                if isinstance(value,torch.Tensor):
                    assert torch.isfinite(value).all()
                    torch.testing.assert_close(value,right[index][name],rtol=0,atol=0)
                else:assert value==right[index][name]
        assert {float(item['step']) for item in resumed.optimizer.state.values()}=={2.}
        assert list((tmp_path/'run').rglob('step_*_sample_*.webp'))
        checkpoint=tmp_path/'run'/'run_step_000004.safetensors'
        with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:
            dtypes={handle.get_slice(name).get_dtype() for name in handle.keys()}
            assert dtypes.intersection({'F16','F32','F64','BF16'})=={'BF16'}
            assert any(name.startswith('vision_encoder.') for name in handle.keys())
            assert any(name.startswith('text_encoder.') for name in handle.keys())
        components=load_reference_components(checkpoint,dtype=torch.bfloat16)
        for previous,current in ((resumed.iris_3b_vision,components['text_encoder'].vision),
            (resumed.text_encoder,components['text_encoder'].decoder),(resumed.transformer,components['transformer'])):
            for name,value in previous.state_dict().items():
                torch.testing.assert_close(value,current.state_dict()[name],rtol=0,atol=0)
        instance=generation_owner();instance.iris_3b_components=components
        calls=[]
        predictions=[]
        def inspect_prediction(module,args,result):
            assert torch.isfinite(result.x).all()
            predictions.append(True)
        prediction_hook=components['transformer'].register_forward_hook(inspect_prediction)
        hook=components['text_encoder'].vision.register_forward_hook(lambda *args:calls.append(True))
        try:
            with Image.open(data.items[0]['reference_images'][0]) as image:
                output=instance._generate_txt2img_iris_3b(request()|dict(width=32,height=32,steps=2,ref_images=[image]))
            assert output[0].size==(32,32) and calls and predictions
            output[0].close()
        finally:
            hook.remove()
            prediction_hook.remove()
    finally:
        for current in (resumed,initial,expected):
            if current is not None:current.cleanup()
    assert not torch.cuda.is_initialized()

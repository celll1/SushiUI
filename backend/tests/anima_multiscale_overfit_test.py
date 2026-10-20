"""Native-only capacity controls freeze all text weights and retain raw states."""
from types import SimpleNamespace

import pytest
import torch

from examples.anima_multiscale_overfit_support import (
    PROFILES,configure,freeze_conditioner,fine_groups,FineObservations,lr_multiplier,native_metadata)


def model():
    from core.models.anima.anima_models import Anima
    from core.models.anima.anima_attention import set_attention_backend
    from core.attention import AttentionMode
    torch.manual_seed(104)
    result=Anima(max_img_h=32,max_img_w=32,max_frames=1,in_channels=2,out_channels=2,
        model_channels=24,num_blocks=28,num_heads=2,mlp_ratio=1.,crossattn_emb_channels=12,
        use_adaln_lora=True,adaln_lora_dim=8,use_llm_adapter=False)
    for block in result.blocks:
        for name,p in block.named_parameters():
            if name.startswith('adaln_'):torch.nn.init.normal_(p,std=.1)
    set_attention_backend(result,'native',AttentionMode.TRAINING)
    return result


@pytest.mark.parametrize('profile',PROFILES)
def test_profiles_keep_native_weights_and_observe_real_grid(profile):
    net=model();before={n:p.clone() for n,p in net.named_parameters()}
    declared=configure(net,profile,8)
    assert all(torch.equal(value,dict(net.named_parameters())[name]) for name,value in before.items())
    shapes=[]
    hooks=[b.register_forward_pre_hook(lambda m,a:shapes.append(a[0].shape[2]*a[0].shape[3])) for b in net.blocks]
    x,text=torch.randn(1,2,1,8,8),torch.randn(1,3,12)
    try:
        out=net(x,torch.tensor([.4]),text,padding_mask=x.new_zeros(1,1,8,8))
        out.square().mean().backward()
    finally:
        for hook in hooks:hook.remove()
    assert shapes==[n//256 for n in declared['blocks_N']]
    assert len(declared['cnn_blocks'])==({'28f_cnn8':8,'6f16c6f_cnn16':16,'2f24c2f_cnn24':24}.get(profile,0))
    if '_cnn' in profile:
        stage=net.rewiring_multiscale.regions['middle']
        assert stage.steps[str(declared['cnn_blocks'][0])].conv2.weight.grad.abs().sum()>0


def test_conditioner_is_frozen_excluded_and_bit_identical_after_update():
    net=torch.nn.Module();net.image=torch.nn.Linear(4,4);net.llm_adapter=torch.nn.Linear(4,4)
    before=freeze_conditioner(net)
    groups=[dict(name='base',params=list(net.image.parameters()),lr=.01)]
    assert freeze_conditioner(net,groups)==before
    optimizer=torch.optim.AdamW(groups)
    net.image(net.llm_adapter(torch.ones(1,4))).square().mean().backward();optimizer.step()
    assert freeze_conditioner(net,groups)==before
    assert all(p.grad is None for p in net.llm_adapter.parameters())
    with pytest.raises(AssertionError):freeze_conditioner(net,[dict(name='base',params=list(net.parameters()))])


def test_fine_lr_groups_are_disjoint_and_fine_paths_grow():
    net=model();configure(net,'28f_cnn8',8)
    tracker=FineObservations(net)
    groups=fine_groups(net,[dict(name='base',params=list(net.parameters()),lr=.001)],3.)
    assert groups[1]['lr']==.003
    optimizer=torch.optim.AdamW(groups,weight_decay=0)
    x,text=torch.randn(1,2,1,8,8),torch.randn(1,3,12)
    for step in range(3):
        optimizer.zero_grad(set_to_none=True);tracker.enabled=True
        net(x,torch.tensor([.4]),text,padding_mask=x.new_zeros(1,1,8,8)).square().mean().backward()
        gradients=tracker.gradients()
        assert gradients['conv2']>0 and gradients['feedback']>0
        if step:assert gradients['conv1']>0 and gradients['condition']>0
        optimizer.step()
    delta=tracker.weights()
    assert delta['conv2']>0 and delta['feedback']>0
    assert tracker.activations
    tracker.close();assert not tracker.handles and not tracker.initial


def test_snapshot_carries_native_topology_for_regular_reload(tmp_path):
    from examples.anima_probe_control import save_snapshot
    from core.models.anima.anima_loader import load_anima_dit
    net=model();configure(net,'28f_cnn8',8)
    metadata=native_metadata(net,dict(model_profile='original_anima',source_sha256='a'*64,
        structure=dict(profile='28f_cnn8')))
    receipt=save_snapshot(tmp_path/'resume',net,torch.optim.AdamW(net.parameters()),
        update=2,source_sha256='a'*64,extra={},metadata=metadata)
    restored=load_anima_dit(receipt['weights'],dtype=torch.float32)
    assert restored._residual_unet_spec==net._residual_unet_spec
    assert all(torch.equal(value,restored.state_dict()[name]) for name,value in net.state_dict().items())


def test_short_warmup_and_cosine_tail_end_at_declared_lrs():
    assert lr_multiplier(1,1000,20,True)==0
    assert lr_multiplier(21,1000,20,True)>.99
    assert lr_multiplier(1000,1000,20,True)==pytest.approx(.1)
    assert lr_multiplier(1000,1000,20,False)==1


def test_private_matrix_renderer_reports_raw_update_with_synthetic_pixels(tmp_path):
    import json
    from PIL import Image,ImageDraw
    from examples.anima_multiscale_overfit_report import render
    image=Image.new('RGB',(1024,1024),'white')
    draw=ImageDraw.Draw(image);draw.rectangle((100,100,800,800),outline='navy',width=5)
    for name in ('teacher_pixels','vae_before'):image.save(tmp_path/(name+'.png'))
    report=dict(structure=dict(profile='28f',cnn_blocks=[],fine_width=0),block_N=[4096]*28,
        groups=[dict(lr=3e-5)],generation_seeds=[611809507,918273645],generations={})
    for update in (0,1):
        for seed,cfg in ((611809507,1),(918273645,1),(611809507,3.5)):
            stem=f'u{update:05d}_t2i_seed{seed}_cfg{cfg:g}'
            image.save(tmp_path/(stem+'.png'));report['generations'][stem]=dict(update=update)
    (tmp_path/'overfit.json').write_text(json.dumps(report),encoding='utf-8')
    result=render(tmp_path)
    assert result['update']==1 and len(result['metrics'])==3
    assert all((tmp_path/f'matrix_u00001_{kind}.png').is_file() for kind in ('full','face','clothing'))

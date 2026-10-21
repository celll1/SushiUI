"""Fresh capacity controls cannot silently reuse legacy IO or train conditioning."""
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from torch import nn
from examples.anima_fresh_swap_overfit_support import prepare


@pytest.mark.parametrize('policy',['target_native','preserve_nd'])
def test_fresh_preparation_pins_native_clean_contract_and_preserves_caption(policy):
    model=nn.Linear(2,2).bfloat16()
    components=dict(transformer=model,vae=nn.Linear(1,1),text_encoder=nn.Linear(1,1),
                    tokenizer=None,t5_tokenizer=None)
    observed={}
    def initialize(trainer,resolved,*,handler):
        observed.update(settings=trainer.config.copy(),trainer=trainer)
        trainer.transformer.in_channels=trainer.transformer.out_channels=64
        trainer.transformer.vae_latent_bridge=SimpleNamespace(ready=True,
            declaration=dict(channel_io='target_channels_v1'))
    def calibrate(trainer,datasets):observed['caption']=datasets[0].items[0]['raw_caption']
    with patch('core.models.anima.vae_alignment.initialize_swap',side_effect=initialize), \
         patch('core.models.anima.vae_alignment.calibrate',side_effect=calibrate), \
         patch('core.models.common.vae_source.resolve_vae_source',return_value=SimpleNamespace(latent_channels=64,scale_factor=16)), \
         patch('core.models.components.target_channel_io.predicts_clean',return_value=True), \
         patch('core.models.components.spatial_swap.artifact_metadata',return_value={}), \
         patch('torch.cuda.empty_cache'):
        result=prepare(components,dict(vae_swap_channel_policy='legacy',train_llm_adapter=True),
                       dict(path='private.png',caption='two characters, details'),policy)
    assert observed['settings']['vae_swap_channel_policy']=='target'
    assert observed['settings']['vae_swap_token_policy']==policy
    assert observed['settings']['train_llm_adapter'] is False
    assert observed['caption']=='two characters, details'
    assert result['output_R'] is False and result['output_prediction']=='sample_v1'
    assert all(p.dtype==torch.float32 and not p.requires_grad for p in model.parameters())


@pytest.mark.parametrize('profile',['6f16c6f','6f16c6f_cnn16'])
def test_fresh_parent_structure_keeps_current_io_and_native_parameters(profile):
    from anima_multiscale_overfit_test import model
    from core.models.components.parent_grid import ParentGrid
    from core.models.anima.residual_unet import restore_topology,native_config
    from core.rewiring.spec import build_spec
    from examples.anima_fresh_swap_overfit_support import configure_structure
    net=model()
    source=build_spec('anima',[dict(name='main',block_count=28)],[],native_config(net),
        parent_grid=ParentGrid(16,32).declaration())
    restore_topology(net,source)
    net.vae_latent_bridge=SimpleNamespace(ready=True,declaration=dict(output_prediction='sample_v1'))
    before={name:p.detach().clone() for name,p in net.named_parameters()}
    declaration=configure_structure(net,profile,8)
    assert declaration['blocks_N']==[4096]*6+[1024]*16+[4096]*6
    assert all(torch.equal(value,dict(net.named_parameters())[name]) for name,value in before.items())
    assert net._residual_unet_spec['parent_grid']==source['parent_grid']
    assert hasattr(net,'rewiring_multiscale')==('_cnn' in profile)


def test_fresh_matrix_renderer_accepts_initial_stage_before_shape_receipt(tmp_path):
    from PIL import Image
    from examples.anima_fresh_swap_overfit_support import render
    image=Image.new('RGB',(1024,1024),'navy')
    for stem in ('teacher_pixels','vae_before',*(f'u00000_t2i_seed{s}_cfg{c:g}'
        for s,c in ((611809507,1),(918273645,1),(611809507,3.5)))):
        image.save(tmp_path/(stem+'.png'))
    receipt=render(tmp_path,dict(N=4096,generation_seeds=[611809507,918273645]),0)
    assert receipt['numeric_pass']
    assert all((tmp_path/f'matrix_{name}_u00000.png').is_file() for name in ('full','face','clothing'))


def test_continuation_snapshot_keeps_cumulative_count_and_calibration_provenance(tmp_path):
    from anima_multiscale_overfit_test import model
    from examples.anima_fresh_swap_overfit_support import export_metadata
    from examples.anima_probe_control import save_snapshot
    from safetensors import safe_open
    net=model()
    metadata=export_metadata(net,dict(source_sha256='a'*64,initial_overlay_sha256='b'*64,
        initial_overlay_metadata=dict(supervised_readout='{"ridge":0.001,"states":16}')))
    receipt=save_snapshot(tmp_path/'resume',net,torch.optim.AdamW(net.parameters()),
        update=1300,source_sha256='a'*64,extra={},metadata=metadata)
    with safe_open(receipt['weights'],framework='pt',device='cpu') as f:
        saved=f.metadata()
    assert saved['updates']=='1300' and receipt['update']==1300
    assert saved['source_sha256']=='a'*64 and saved['source_overlay_sha256']=='b'*64
    assert saved['offline_supervised_readout']=='{"ridge":0.001,"states":16}'

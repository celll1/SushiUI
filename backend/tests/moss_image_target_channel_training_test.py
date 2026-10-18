"""Target-width MOSS optimizer and trained source-summary continuation."""
import pytest
import torch


def test_actual_full_codec_learning_rates_survive_scheduler_and_resume(tmp_path,monkeypatch):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from api.param_defaults import TRAINING_DEFAULTS as D
    from moss_image_vae_swap_test import test_full_swap_train_save_restore_and_resume
    constructor=FullParameterTrainer.__init__;setup=FullParameterTrainer.setup_trainable_parameters
    snapshots=[];owners=[]
    def create(self,**kwargs):
        kwargs['train_config']=dict(kwargs['train_config'],vae_swap_io_lr_factor=7.,vae_swap_bridge_lr_factor=3.)
        constructor(self,**kwargs);owners.append(self)
    def parameters(self):
        groups=setup(self);snapshots.append([(g['name'],g['lr']) for g in groups])
        by_name=dict(snapshots[-1]);base=float(self.unet_lr)
        assert by_name['moss_codec_io']==base*7 and by_name['moss_codec_bridge']==base*3
        return groups
    monkeypatch.setattr(FullParameterTrainer,'__init__',create)
    monkeypatch.setattr(FullParameterTrainer,'setup_trainable_parameters',parameters)
    test_full_swap_train_save_restore_and_resume(tmp_path,16,3,True)
    assert len(snapshots)==2
    for owner in owners:
        values=dict(zip(owner._configured_group_names,owner._configured_group_lrs))
        assert values['moss_codec_io']==float(owner.unet_lr)*7
        assert values['moss_codec_bridge']==float(owner.unet_lr)*3


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_existing_summary_is_folded_then_trained_resumed_and_replayed(tmp_path,monkeypatch,method):
    import moss_image_codec_partition_test as helpers
    source=helpers.aligned_source
    def aligned(*args,**kwargs):
        kwargs['native_summary']=True
        path=source(*args,**kwargs)
        from core.models.moss_image.loader import load_components
        model=load_components(path,torch_dtype=torch.float32)['transformer']
        assert model.vae_latent_bridge.declaration['channel_io']=='target_channels_v1'
        assert model.moss_partition_global_adapter.channel_io=='target_channels_v1'
        return path
    monkeypatch.setattr(helpers,'aligned_source',aligned)
    helpers.test_actual_codec_summary_continuation_and_generation(tmp_path,method,True,False)
    assert not torch.cuda.is_initialized()



def test_actual_calibration_initializes_ema_from_fitted_native_and_global_coefficients(tmp_path,monkeypatch):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image import vae_alignment
    from moss_image_codec_partition_test import aligned_source
    train=FullParameterTrainer.train;calibrate=vae_alignment.calibrate;checked=[]
    def run(self,*args,**kwargs):
        self.config['use_ema']=True
        return train(self,*args,**kwargs)
    def observe(owner,datasets):
        pending=hasattr(owner,'_moss_vae_calibration_source')
        before={name:value.clone() for name,value in owner.ema_shadow.items()} if pending else {}
        calibrate(owner,datasets)
        if not pending:return
        modules=[owner.transformer.vae_latent_bridge,owner.transformer.video_embedder,
            owner.transformer.final_linear_video,owner.transformer.moss_partition_global_adapter]
        selected={id(p) for module in modules for p in module.parameters()}
        changed=[]
        for name,p in owner._ema_param_order:
            if id(p) in selected:
                torch.testing.assert_close(owner.ema_shadow[name],p.detach().to(owner.ema_shadow[name]),rtol=0,atol=0)
                changed.append(not torch.equal(before[name],owner.ema_shadow[name]))
            else:torch.testing.assert_close(owner.ema_shadow[name],before[name],rtol=0,atol=0)
        assert any(changed) and owner._ema_step_counter==0
        checked.append(True)
    monkeypatch.setattr(FullParameterTrainer,'train',run)
    monkeypatch.setattr(vae_alignment,'calibrate',observe)
    aligned_source(tmp_path,existing=True,native_summary=True)
    assert checked==[True]


def test_fresh_codec_calibration_refuses_started_ema_before_mutation(monkeypatch):
    from types import SimpleNamespace
    from core.models.moss_image.vae_alignment import calibrate
    from core.models.components import spatial_swap
    def forbidden(*args,**kwargs):raise AssertionError('Started EMA reached calibration')
    monkeypatch.setattr(spatial_swap,'calibrate_images',forbidden)
    owner=SimpleNamespace(_moss_vae_calibration_source=object(),use_ema=True,_ema_step_counter=1)
    with pytest.raises(ValueError,match='unstarted EMA'):calibrate(owner,[])

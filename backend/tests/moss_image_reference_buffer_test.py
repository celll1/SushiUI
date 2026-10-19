"""Native reference swap and CPU lookahead preserve input ownership and loss."""
from copy import deepcopy
import threading
import pytest
import torch
from PIL import Image
import moss_image_reference_training_test as live
from core.models.moss_image import reference_training as refs,reference_buffer as buffer


def fixture(root,dtype='fp32'):
    live.equipped(root);data=live.dataset(root)
    trainer=live.owner(root,root/'run',dtype=dtype,text_encoding_mode='cpu_prefetch')
    refs.configure(trainer,[data],True)
    return trainer,data


@pytest.mark.parametrize('dtype',['fp32','bf16'])
def test_worker_native_rows_order_snapshot_and_join(tmp_path,dtype):
    trainer,data=fixture(tmp_path,dtype)
    expected=[refs.encode_item(trainer,item,data.unique_id,item['caption'],requires_grad=False) for item in data.items]
    original=[deepcopy(item) for item in data.items]
    worker=buffer.ReferencePrefetch(trainer,[[(item,data)] for item in data.items],1)
    data.items[0]['caption']='modified after snapshot'
    worker.start()
    try:
        for index,truth in enumerate(expected):
            position,payload=worker.next(timeout=10)
            assert position==index
            embeds,mask,caption=payload[buffer.text_buffer_key(original[index])]
            assert caption=='a cat' and not embeds.requires_grad and embeds.device.type=='cpu'
            torch.testing.assert_close(embeds,truth[0],atol=0,rtol=0);assert torch.equal(mask,truth[1])
    finally:worker.stop()
    assert worker.done.is_set() and not worker.thread.is_alive() and worker.queue.empty()
    assert worker.stats.batches_encoded==2 and worker.stats.samples_encoded==2 and worker.stats.total_pulls==2
    assert 'batches encoded' in worker.format_stats()
    assert trainer._moss_reference_prefetcher is None
    assert not any(module._forward_pre_hooks for module in trainer.text_encoder.modules())


def test_full_queue_stop_releases_worker_and_hooks(tmp_path,monkeypatch):
    trainer,data=fixture(tmp_path);encoded=threading.Event();calls=[];original=buffer.encode
    def observe(*args,**kwargs):
        result=original(*args,**kwargs);calls.append(1)
        if len(calls)==2:encoded.set()
        return result
    monkeypatch.setattr(buffer,'encode',observe)
    worker=buffer.ReferencePrefetch(trainer,[[(data.items[index%2],data)] for index in range(8)],1);worker.start()
    try:
        assert encoded.wait(10)
        assert worker.queue.qsize()==1
    finally:worker.stop()
    assert not worker.thread.is_alive() and worker.queue.empty()
    assert len(calls)==2 and not any(module._forward_pre_hooks for module in trainer.text_encoder.modules())


@pytest.mark.parametrize('damage',['trainable','dtype','rgb'])
def test_worker_errors_propagate_and_leave_no_hooks(tmp_path,damage):
    trainer,data=fixture(tmp_path);worker=buffer.ReferencePrefetch(trainer,[[(data.items[0],data)]],1)
    if damage=='trainable':next(trainer.text_encoder.parameters()).requires_grad_(True)
    elif damage=='dtype':trainer.text_encoder.to(torch.bfloat16)
    else:Image.new('RGB',(48,32),'purple').save(data.items[0]['reference_images'][0])
    worker.start()
    try:
        with pytest.raises(RuntimeError,match='prefetch failed') as error:worker.next(timeout=10)
        assert error.value.__cause__ is worker.error
    finally:worker.stop()
    assert worker.done.is_set() and not worker.thread.is_alive()
    assert not any(module._forward_pre_hooks for module in trainer.text_encoder.modules())


def test_preview_and_worker_qwen_sessions_are_serialized(tmp_path,monkeypatch):
    trainer,data=fixture(tmp_path);entered=threading.Event();release=threading.Event();preview_done=threading.Event()
    original=buffer.encode
    def slow(*args,**kwargs):
        entered.set();assert release.wait(10)
        return original(*args,**kwargs)
    monkeypatch.setattr(buffer,'encode',slow)
    worker=buffer.ReferencePrefetch(trainer,[[(data.items[0],data)]],1);worker.start()
    assert entered.wait(10)
    errors=[]
    def preview():
        try:
            trainer.generate_sample(prompt='a cat',width=32,height=32,num_inference_steps=1,guidance_scale=1.,seed=17,
                reference_image_path=data.items[0]['reference_images'][0])
        except BaseException as error:errors.append(error)
        finally:preview_done.set()
    thread=threading.Thread(target=preview);thread.start()
    try:
        assert not preview_done.wait(.05)
        trainer.move_text_encoder_to_gpu()
        assert next(trainer.text_encoder.parameters()).device.type=='cpu'
        release.set();worker.next(timeout=10);thread.join(10)
        assert preview_done.is_set() and not errors
    finally:release.set();worker.stop();thread.join(10)
    assert not worker.thread.is_alive() and not thread.is_alive()


def test_buffer_consumer_rechecks_sources_and_processor(tmp_path):
    trainer,data=fixture(tmp_path);item=data.items[0]
    buffer.encode(trainer,item,data.unique_id,'a cat');buffer.validate_item(trainer,item,data.unique_id)
    Image.new('RGB',(48,32),'blue').save(item['reference_images'][0])
    with pytest.raises(ValueError,match='content'):buffer.validate_item(trainer,item,data.unique_id)


@pytest.mark.parametrize('mode',['swap_onthefly','cpu_prefetch'])
@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_buffer_training_pending_resume_and_ema(tmp_path,monkeypatch,mode,method):
    original_owner=live.owner
    def owner(*args,**kwargs):
        kwargs.update(text_encoding_mode=mode,text_encoding_swap_interval=1,text_encoding_prefetch_depth=1)
        return original_owner(*args,**kwargs)
    def run(trainer,data,resume=None,**options):
        live.train(trainer,data,resume,text_encoding_mode=mode,text_encoding_swap_interval=1,text_encoding_prefetch_depth=1,
            use_reference_images=True,**options)
    monkeypatch.setattr(live,'owner',owner);monkeypatch.setattr(live,'run',run)
    live.test_native_reference_updates_and_exact_continuation(tmp_path,monkeypatch,method,False,ema=True)


@pytest.mark.parametrize('mode',['swap_onthefly','cpu_prefetch'])
@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_buffer_loss_matches_live_with_real_prefetch_threads(tmp_path,mode,method):
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    options=dict(total_steps=4,multi_noise_timesteps=2,gradient_accumulation_steps=2,use_reference_images=True)
    baseline=live.owner(tmp_path,tmp_path/'live',method)
    live.train(baseline,data,text_encoding_mode='onthefly_gpu',**options)
    streamed=live.owner(tmp_path,tmp_path/'streamed',method,text_encoding_mode=mode)
    live.train(streamed,data,text_encoding_mode=mode,text_encoding_swap_interval=1,text_encoding_prefetch_depth=1,**options)
    for target in ('transformer','text_encoder')+(('controlnet',) if method=='controlnet' else ()):
        for key,value in getattr(baseline,target).state_dict().items():
            torch.testing.assert_close(value,getattr(streamed,target).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    worker=getattr(streamed,'_moss_reference_prefetcher',None)
    assert worker is None


@pytest.mark.parametrize('mode',['swap_onthefly','cpu_prefetch'])
@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_buffer_public_create_edit_yaml(tmp_path,monkeypatch,mode,method):
    live.equipped(tmp_path)
    import moss_image_training_public_test as public
    monkeypatch.setattr(public,'saved_components',lambda root:None)
    _,config=public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        extra_training_options=dict(use_reference_images=True,text_encoding_mode=mode),return_config=True)
    assert config['text_encoding_mode']==mode and config['use_reference_images']


@pytest.mark.parametrize('mode',['swap_onthefly','cpu_prefetch'])
@pytest.mark.parametrize('dtype',['fp32','bf16'])
@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_packed_qwen_buffers_with_native_unet(tmp_path,monkeypatch,mode,dtype,method):
    original_owner=live.owner
    def owner(*args,**kwargs):
        kwargs.update(text_encoding_mode=mode,text=False)
        return original_owner(*args,**kwargs)
    def run(trainer,data,resume=None,**options):
        live.train(trainer,data,resume,text_encoding_mode=mode,text_encoding_swap_interval=1,text_encoding_prefetch_depth=1,
            use_reference_images=True,**options)
    monkeypatch.setattr(live,'owner',owner);monkeypatch.setattr(live,'run',run)
    live.test_packed_qwen_reference_training_with_native_unet(tmp_path,monkeypatch,method,dtype)


def test_stop_during_encoder_session_removes_guards(tmp_path,monkeypatch):
    trainer,data=fixture(tmp_path);entered=threading.Event();release=threading.Event();original=buffer.encode
    def slow(*args,**kwargs):
        entered.set();assert release.wait(10)
        return original(*args,**kwargs)
    monkeypatch.setattr(buffer,'encode',slow)
    worker=buffer.ReferencePrefetch(trainer,[[(data.items[0],data)]],1);worker.start();assert entered.wait(10)
    stopper=threading.Thread(target=worker.stop);stopper.start()
    try:
        assert worker.stop_event.wait(10) and stopper.is_alive()
        release.set();stopper.join(10)
        assert not stopper.is_alive() and not worker.thread.is_alive()
    finally:release.set();worker.stop();stopper.join(10)
    assert worker.done.is_set() and worker.error is None
    assert not any(module._forward_pre_hooks for module in trainer.text_encoder.modules())


def test_main_stop_flag_interrupts_prefetch_wait(tmp_path):
    trainer,data=fixture(tmp_path);worker=buffer.ReferencePrefetch(trainer,[[(data.items[0],data)]],1);worker.start()
    (trainer.output_dir/'.stop_training').touch()
    try:
        with pytest.raises(KeyboardInterrupt):worker.next(timeout=10)
    finally:worker.stop()
    assert not worker.thread.is_alive() and not (trainer.output_dir/'.stop_training').exists()


def test_failed_training_prefetch_does_not_fall_back_to_plain_caption(tmp_path,monkeypatch):
    trainer,data=fixture(tmp_path)
    def fail(*args,**kwargs):raise ValueError('broken reference producer')
    monkeypatch.setattr(buffer,'encode',fail)
    with pytest.raises(RuntimeError,match='prefetch failed') as error:
        live.train(trainer,data,text_encoding_mode='cpu_prefetch',text_encoding_prefetch_depth=1,use_reference_images=True,total_steps=1)
    assert 'broken reference producer' in str(error.value.__cause__)
    assert trainer._moss_reference_prefetcher is None
    assert not any(module._forward_pre_hooks for module in trainer.text_encoder.modules())


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_plain_cpu_prefetch_uses_same_frozen_owner_and_matches_live(tmp_path,method):
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    options=dict(total_steps=4,multi_noise_timesteps=2,gradient_accumulation_steps=2,use_reference_images=False)
    baseline=live.owner(tmp_path,tmp_path/'live',method,use_reference_images=False)
    live.train(baseline,data,text_encoding_mode='onthefly_gpu',**options)
    streamed=live.owner(tmp_path,tmp_path/'streamed',method,use_reference_images=False,text_encoding_mode='cpu_prefetch')
    live.train(streamed,data,text_encoding_mode='cpu_prefetch',text_encoding_prefetch_depth=1,**options)
    for target in ('transformer','text_encoder')+(('controlnet',) if method=='controlnet' else ()):
        for key,value in getattr(baseline,target).state_dict().items():
            torch.testing.assert_close(value,getattr(streamed,target).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    assert streamed._moss_reference_prefetcher is None


def test_thread_launch_failure_releases_trainer_owner(tmp_path,monkeypatch):
    trainer,data=fixture(tmp_path);worker=buffer.ReferencePrefetch(trainer,[[(data.items[0],data)]],1)
    def fail(*args,**kwargs):raise RuntimeError('thread launch failed')
    monkeypatch.setattr(threading.Thread,'start',fail)
    with pytest.raises(RuntimeError,match='thread launch failed'):worker.start()
    assert trainer._moss_reference_prefetcher is None and worker.thread is None
    worker.stop()
    assert not any(module._forward_pre_hooks for module in trainer.text_encoder.modules())

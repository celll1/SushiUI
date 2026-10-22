"""Frozen reference rows with bounded CPU lookahead and exclusive Qwen sessions."""
from contextlib import nullcontext
from copy import deepcopy
from functools import wraps
import queue
import threading
import time
import torch
from core.training.sample_occurrence import text_buffer_key
from core.training.cpu_te_prefetch import CpuPrefetchStats


def serialized(function):
    @wraps(function)
    def call(trainer,*args,**kwargs):
        with getattr(trainer,'_moss_reference_encoder_lock',nullcontext()):
            return function(trainer,*args,**kwargs)
    return call


def initialize(trainer):
    if not hasattr(trainer,'_moss_reference_encoder_lock'):
        trainer._moss_reference_encoder_lock=threading.RLock()


def validate_item(trainer,item,dataset_id):
    from . import reference_training as refs
    refs.checked_images(trainer,item,dataset_id)
    refs.stable_recipe(trainer)


def encode(trainer,item,dataset_id,caption):
    from . import reference_training as refs
    if refs.active(trainer):
        embeds,mask=refs.encode_item(trainer,item,dataset_id,caption,requires_grad=False)
    else:
        from core.training.ops.moss_image_ops import encode_prompt
        embeds,mask=encode_prompt(trainer,caption,requires_grad=False)
    return embeds.detach().cpu(),mask.detach().cpu()


def worker_active(trainer):
    worker=getattr(trainer,'_moss_reference_prefetcher',None)
    return worker is not None and worker.thread is not None and worker.thread.is_alive()


class _Stopped(Exception):pass


class ReferencePrefetch:
    def __init__(self,trainer,batches,depth):
        if type(depth) is not int or depth<1:raise ValueError('MOSS reference prefetch depth must be positive')
        if trainer.train_text_encoder:raise ValueError('MOSS reference prefetch requires frozen Qwen')
        if worker_active(trainer):raise RuntimeError('MOSS reference prefetch already owns Qwen')
        initialize(trainer)
        self.trainer=trainer
        self.batches=[[(deepcopy(item),str(dataset.unique_id)) for item,dataset in batch] for batch in batches]
        self.queue=queue.Queue(maxsize=depth)
        self.stop_event=threading.Event();self.done=threading.Event()
        self.thread=None;self.error=None;self.cursor=0
        self.stats=CpuPrefetchStats();self._stats_reported=False
        self.encoder=trainer.text_encoder
        self.encoder.to('cpu').eval().requires_grad_(False)
        self.precision=tuple(value.dtype for value in self.encoder.parameters())
        self.versions=tuple((name,id(value),value._version) for name,value in self.encoder.named_parameters())

    def _check(self):
        if self.stop_event.is_set():raise _Stopped()
        if (self.trainer.text_encoder is not self.encoder
                or any(module.training for module in self.encoder.modules())
                or any(value.requires_grad or value.device.type!='cpu' for value in self.encoder.parameters())
                or any(value.device.type!='cpu' for value in self.encoder.buffers())
                or self.precision!=tuple(value.dtype for value in self.encoder.parameters())
                or self.versions!=tuple((name,id(value),value._version) for name,value in self.encoder.named_parameters())):
            raise RuntimeError('MOSS reference prefetch frozen Qwen ownership changed')

    def _run(self):
        try:
            for index,batch in enumerate(self.batches):
                started=time.monotonic();payload={}
                for item,dataset_id in batch:
                    with self.trainer._moss_reference_encoder_lock:
                        self._check();handles=[]
                        def guard(*args):
                            if self.stop_event.is_set():raise _Stopped()
                        try:
                            modules=[self.encoder,*self.encoder.language_model.layers,*self.encoder.visual.blocks]
                            handles=[module.register_forward_pre_hook(guard) for module in modules]
                            caption=item.get('caption','')
                            embeds,mask=encode(self.trainer,item,dataset_id,caption)
                            self._check()
                            key=text_buffer_key(item)
                            if key in payload and payload[key][2]!=caption:
                                raise ValueError('MOSS reference prefetch has conflicting occurrence captions')
                            payload[key]=(embeds,mask,caption)
                        finally:
                            for handle in handles:handle.remove()
                self.stats.record_encode(time.monotonic()-started,len(batch))
                while not self.stop_event.is_set():
                    try:self.queue.put((index,payload),timeout=.05);break
                    except queue.Full:continue
                if self.stop_event.is_set():break
        except _Stopped:pass
        except BaseException as error:
            self.error=error;self.stats.worker_errors.append(str(error))
        finally:self.done.set()

    def start(self):
        if self.thread is not None:return
        self.trainer._moss_reference_prefetcher=self
        self.thread=threading.Thread(target=self._run,name='moss-reference-prefetch',daemon=True)
        try:self.thread.start()
        except BaseException:
            self.thread=None;self.trainer._moss_reference_prefetcher=None
            raise

    def next(self,timeout=None):
        started=time.monotonic();empty=self.queue.empty()
        deadline=None if timeout is None else started+timeout
        while True:
            self.trainer._check_stop_requested()
            if self.error is not None:raise RuntimeError('MOSS reference prefetch failed') from self.error
            try:
                index,payload=self.queue.get(timeout=.05)
                if index!=self.cursor:raise RuntimeError('MOSS reference prefetch cursor mismatch')
                self.cursor+=1
                self.stats.record_pull(time.monotonic()-started if empty else 0.)
                return index,payload
            except queue.Empty:
                if self.done.is_set():
                    if self.error is not None:raise RuntimeError('MOSS reference prefetch failed') from self.error
                    raise RuntimeError('MOSS reference prefetch ended before requested batch')
                if deadline is not None and time.monotonic()>=deadline:raise TimeoutError('MOSS reference prefetch timed out')

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:self.thread.join()
        while True:
            try:self.queue.get_nowait()
            except queue.Empty:break
        if getattr(self.trainer,'_moss_reference_prefetcher',None) is self:
            self.trainer._moss_reference_prefetcher=None
        self.batches=[]
        if not self._stats_reported:
            print(self.format_stats());self._stats_reported=True

    def format_stats(self):return self.stats.format()


def close(trainer):
    worker=getattr(trainer,'_moss_reference_prefetcher',None)
    if worker is not None:worker.stop()

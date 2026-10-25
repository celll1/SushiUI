"""Synthetic files only: ordered, bounded decode and deterministic consumer ownership."""
from pathlib import Path
import random
import threading
from types import SimpleNamespace

from PIL import Image, PngImagePlugin
import pytest

from core.training.prefill_images import decoded_prefill_images, file_prefill_eligible


def fixture_items(tmp_path, mode='RGB', suffix='.png'):
    items=[]
    for index in range(3):
        image=Image.new(mode,(37+index,29),index)
        info=PngImagePlugin.PngInfo();info.add_text('fixture','synthetic')
        kwargs={'pnginfo':info} if suffix=='.png' else {'exif':Image.Exif()}
        if suffix=='.jpg':kwargs['exif'][274]=6
        path=tmp_path/f'{index}{suffix}';image.save(path,**kwargs)
        items.append(({'image_path':str(path)},None))
    return items


@pytest.mark.parametrize('mode,suffix',[('RGB','.jpg'),('RGB','.png'),('RGBA','.png'),('P','.png'),('RGBA','.webp')])
def test_pixels_modes_metadata_order_and_rng(tmp_path,mode,suffix):
    items=fixture_items(tmp_path,mode,suffix)
    expected=[]
    for item,_ in items:
        with Image.open(item['image_path']) as image:
            image.load();expected.append((image.mode,image.size,image.tobytes(),image.info,image.getexif()))
    initial=random.getstate();threads=[];references=[]
    def load(path):threads.append(threading.get_ident());return Image.open(path)
    with decoded_prefill_images(items,enabled=True,loader=load) as stream:
        for index,(pair,image) in enumerate(stream):
            assert pair==items[index]
            assert (image.mode,image.size,image.tobytes(),image.info,image.getexif())==expected[index]
            references.append(image)
    assert random.getstate()==initial
    assert set(threads)!={threading.get_ident()}
    for image in references:
        with pytest.raises(ValueError):image.getbbox()
    assert not any(thread.name.startswith('prefill-image') for thread in threading.enumerate())


@pytest.mark.parametrize('failure',[RuntimeError,KeyboardInterrupt])
def test_consumer_failure_closes_active_and_lookahead(tmp_path,failure):
    items=fixture_items(tmp_path);live=set();peak=0;lock=threading.Lock()
    def load(path):
        nonlocal peak
        image=Image.open(path);close=image.close
        with lock:live.add(id(image));peak=max(peak,len(live))
        def release():
            with lock:live.discard(id(image))
            close()
        image.close=release
        return image
    with pytest.raises(failure):
        with decoded_prefill_images(items,enabled=True,loader=load) as stream:
            next(stream);raise failure('consumer')
    assert not live and peak<=2
    assert not any(thread.name.startswith('prefill-image') for thread in threading.enumerate())


def test_future_failure_surfaces_in_order_and_disabled_mode_reads_nothing(tmp_path):
    items=fixture_items(tmp_path)
    def load(path):
        if Path(path).stem=='1':raise OSError('second source')
        return Image.open(path)
    with decoded_prefill_images(items,enabled=True,loader=load) as stream:
        assert next(stream)[0]==items[0]
        with pytest.raises(OSError,match='second source'):next(stream)
    with decoded_prefill_images(items,enabled=False,loader=lambda path:pytest.fail('must not read')) as stream:
        assert list(stream)==[(pair,None) for pair in items]


def test_native_online_video_and_reference_owners_fall_back(tmp_path):
    items=fixture_items(tmp_path)
    assert file_prefill_eligible(SimpleNamespace(),items)
    for attribute in ('is_moss_image','use_reference_images','use_condition_images'):
        assert not file_prefill_eligible(SimpleNamespace(**{attribute:True}),items)
    for extra in ({'item_type':'video'},{'_danbooru_image_bytes':b'synthetic'}):
        assert not file_prefill_eligible(SimpleNamespace(),[({**items[0][0],**extra},None)])


@pytest.mark.parametrize('enabled',[False,True])
def test_stop_before_first_decode_never_opens_a_file(tmp_path,enabled):
    items=fixture_items(tmp_path)
    def stop():raise KeyboardInterrupt('stop before I/O')
    with pytest.raises(KeyboardInterrupt):
        with decoded_prefill_images(items,enabled=enabled,loader=lambda path:pytest.fail('opened after stop'),check_stop=stop) as stream:
            next(stream)

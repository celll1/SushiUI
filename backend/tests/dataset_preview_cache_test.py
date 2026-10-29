import os

from PIL import Image

from core.datasets.previews import get_or_create_preview, prune_preview_cache
from database.models import DatasetItem


def _item(path, *, item_id=1, item_type="single"):
    return DatasetItem(
        id=item_id,
        dataset_id=7,
        item_type=item_type,
        base_name=path.stem,
        image_path=str(path),
    )


def test_preview_is_bounded_and_reused_until_the_source_changes(tmp_path):
    source = tmp_path / "image.png"
    Image.new("RGB", (800, 400), "red").save(source)
    cache = tmp_path / "cache"

    first, first_etag = get_or_create_preview(
        _item(source), 256, thumbnails_dir=str(tmp_path), cache_root=str(cache)
    )
    second, second_etag = get_or_create_preview(
        _item(source), 256, thumbnails_dir=str(tmp_path), cache_root=str(cache)
    )

    assert first == second
    assert first_etag == second_etag
    with Image.open(first) as image:
        assert image.size == (256, 128)

    Image.new("RGB", (400, 800), "blue").save(source)
    os.utime(source, None)
    changed, changed_etag = get_or_create_preview(
        _item(source), 256, thumbnails_dir=str(tmp_path), cache_root=str(cache)
    )
    assert changed != first
    assert changed_etag != first_etag


def test_video_preview_prefers_path_key_and_supports_legacy_cache(tmp_path):
    media = tmp_path / "nested" / "clip.mp4"
    media.parent.mkdir()
    media.write_bytes(b"video")
    thumbnails = tmp_path / "thumbnails"
    thumbnails.mkdir()
    Image.new("RGB", (320, 180), "green").save(thumbnails / "clip.png")

    preview, _ = get_or_create_preview(
        _item(media, item_type="video"),
        128,
        thumbnails_dir=str(thumbnails),
        cache_root=str(tmp_path / "cache"),
    )
    with Image.open(preview) as image:
        assert image.size == (128, 72)


def test_cache_pruning_removes_oldest_entries(tmp_path):
    cache = tmp_path / "previews"
    cache.mkdir()
    paths = []
    for index in range(3):
        path = cache / f"{index}.webp"
        path.write_bytes(bytes(index + 1))
        os.utime(path, ns=(index + 1, index + 1))
        paths.append(path)

    prune_preview_cache(cache, max_files=2, max_bytes=100)

    assert not paths[0].exists()
    assert paths[1].exists()
    assert paths[2].exists()


def test_cache_pruning_never_evicts_the_file_being_returned(tmp_path):
    cache = tmp_path / "previews"
    cache.mkdir()
    keep = cache / "keep.webp"
    newer = cache / "newer.webp"
    keep.write_bytes(b"keep")
    newer.write_bytes(b"newer")
    os.utime(keep, ns=(1, 1))
    os.utime(newer, ns=(2, 2))

    prune_preview_cache(cache, max_files=1, max_bytes=100, keep=keep)

    assert keep.exists()
    assert not newer.exists()


def test_same_preview_is_single_flight_and_releases_key_entries(tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    import core.datasets.previews as module
    source=tmp_path/"source.png";Image.new("RGB",(64,64),"blue").save(source)
    render=module._render_preview;calls=[];lock=threading.Lock()
    def counted(*args):
        with lock:calls.append(args)
        time.sleep(.03)
        render(*args)
    monkeypatch.setattr(module,"_render_preview",counted)
    for round_index in range(5):
        calls.clear()
        def get():return get_or_create_preview(_item(source),128,thumbnails_dir=str(tmp_path),cache_root=str(tmp_path/str(round_index)))
        with ThreadPoolExecutor(max_workers=8) as pool:
            results=list(pool.map(lambda _:get(),range(8)))
        assert len(calls)==1 and len(set(results))==1, [args[1].name for args in calls]
        assert not module._key_locks


def test_distinct_previews_render_in_bounded_parallel_slots(tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import core.datasets.previews as module
    render=module._render_preview;lock=threading.Lock();barrier=threading.Barrier(2)
    active=0;peak=0
    def paired(*args):
        nonlocal active,peak
        with lock:active+=1;peak=max(peak,active)
        try:barrier.wait(timeout=5);render(*args)
        finally:
            with lock:active-=1
    monkeypatch.setattr(module,"_render_preview",paired)
    sources=[]
    for i in range(4):
        source=tmp_path/f"source{i}.png";Image.new("RGB",(64,64),(i*40,0,0)).save(source);sources.append(source)
    def get(pair):
        i,source=pair
        return get_or_create_preview(_item(source,item_id=i+1),128,
            thumbnails_dir=str(tmp_path),cache_root=str(tmp_path/"cache"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(get,enumerate(sources)))
    assert peak==2 and all(path.is_file() for path,_ in results)
    assert not module._key_locks


def test_preview_index_amortizes_scan_and_tracks_owned_limits(tmp_path,monkeypatch):
    from collections import OrderedDict
    import core.datasets.previews as module
    monkeypatch.setattr(module,"_cache_indices",OrderedDict())
    monkeypatch.setattr(module,"MAX_CACHE_FILES",3)
    monkeypatch.setattr(module,"MAX_CACHE_BYTES",1024)
    scan=module._scan_cache;scans=[]
    def counted(root):scans.append(root);return scan(root)
    monkeypatch.setattr(module,"_scan_cache",counted)
    source=tmp_path/"source.png";Image.new("RGB",(64,64),"green").save(source)
    cache=tmp_path/"cache"
    for i in range(10):
        path,_=get_or_create_preview(_item(source,item_id=i+1),128,thumbnails_dir=str(tmp_path),cache_root=str(cache))
        assert path.exists()
    assert len(scans)==1
    assert len(list(path.parent.glob("*.webp")))==3
    assert sum(p.stat().st_size for p in path.parent.glob("*.webp"))<=1024
    index=next(iter(module._cache_indices.values()));index.scanned_at-=module.INDEX_SCAN_SECONDS+1
    get_or_create_preview(_item(source,item_id=20),128,thumbnails_dir=str(tmp_path),cache_root=str(cache))
    assert len(scans)==2


def test_preview_exception_cleans_temporary_and_allows_retry(tmp_path,monkeypatch):
    import pytest
    import core.datasets.previews as module
    source=tmp_path/"source.png";Image.new("RGB",(64,64),"green").save(source)
    render=module._render_preview
    def fail(source,temporary,size):temporary.write_bytes(b"partial");raise OSError("synthetic failure")
    monkeypatch.setattr(module,"_render_preview",fail)
    def get():return get_or_create_preview(_item(source),128,thumbnails_dir=str(tmp_path),cache_root=str(tmp_path/"cache"))
    with pytest.raises(OSError,match="synthetic failure"):get()
    assert not list((tmp_path/"cache").rglob("*.tmp"))
    assert not module._key_locks
    monkeypatch.setattr(module,"_render_preview",render)
    assert get()[0].is_file()


def test_preview_metadata_roots_remain_bounded(tmp_path,monkeypatch):
    from collections import OrderedDict
    import core.datasets.previews as module
    monkeypatch.setattr(module,"_cache_indices",OrderedDict())
    source=tmp_path/"source.png";Image.new("RGB",(16,16),"white").save(source)
    for i in range(module.MAX_INDEX_ROOTS+3):
        get_or_create_preview(_item(source),128,thumbnails_dir=str(tmp_path),cache_root=str(tmp_path/str(i)))
    assert len(module._cache_indices)==module.MAX_INDEX_ROOTS


def test_preview_identity_uses_parent_and_leaf_name_before_and_after_publish(tmp_path,monkeypatch):
    from pathlib import Path
    original=Path.resolve
    def resolve(path,*args,**kwargs):
        assert path.suffix!=".webp", "Leaf existence must not change lock/index identity"
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,"resolve",resolve)
    source=tmp_path/"source.png";Image.new("RGB",(16,16),"white").save(source)
    def get():return get_or_create_preview(_item(source),128,thumbnails_dir=str(tmp_path),cache_root=str(tmp_path/"cache"))
    assert get()==get()


def test_cache_hit_updates_eviction_order(tmp_path,monkeypatch):
    from collections import OrderedDict
    import core.datasets.previews as module
    monkeypatch.setattr(module,"_cache_indices",OrderedDict())
    monkeypatch.setattr(module,"MAX_CACHE_FILES",2)
    source=tmp_path/"source.png";Image.new("RGB",(16,16),"white").save(source)
    def get(i):return get_or_create_preview(_item(source,item_id=i),128,thumbnails_dir=str(tmp_path),cache_root=str(tmp_path/"cache"))[0]
    first,second=get(1),get(2);assert get(1)==first
    third=get(3)
    assert first.exists() and third.exists() and not second.exists()


def test_due_miss_reconciles_external_files_and_preserves_non_cache_artifacts(tmp_path,monkeypatch):
    from collections import OrderedDict
    import core.datasets.previews as module
    monkeypatch.setattr(module,"_cache_indices",OrderedDict())
    monkeypatch.setattr(module,"MAX_CACHE_FILES",2)
    source=tmp_path/"source.png";Image.new("RGB",(16,16),"white").save(source)
    def get(i):return get_or_create_preview(_item(source,item_id=i),128,thumbnails_dir=str(tmp_path),cache_root=str(tmp_path/"cache"))[0]
    first=get(1);root=first.parent
    (root/"external1.webp").write_bytes(b"external")
    (root/"external2.webp").write_bytes(b"external")
    config=root/"config.json";config.write_bytes(b"keep")
    next(iter(module._cache_indices.values())).scanned_at-=module.INDEX_SCAN_SECONDS+1
    current=get(2)
    assert current.exists() and len(list(root.glob("*.webp")))==2
    assert config.read_bytes()==b"keep"


def test_failed_atomic_publish_leaves_no_partial_or_poisoned_key(tmp_path,monkeypatch):
    import pytest
    import core.datasets.previews as module
    source=tmp_path/"source.png";Image.new("RGB",(16,16),"white").save(source)
    original=module.os.replace
    def fail(*args):raise OSError("publish failed")
    monkeypatch.setattr(module.os,"replace",fail)
    def get():return get_or_create_preview(_item(source),128,thumbnails_dir=str(tmp_path),cache_root=str(tmp_path/"cache"))
    with pytest.raises(OSError,match="publish failed"):get()
    assert not list((tmp_path/"cache").rglob("*.tmp"))
    assert not list((tmp_path/"cache").rglob("*.webp"))
    assert not module._key_locks
    monkeypatch.setattr(module.os,"replace",original)
    assert get()[0].is_file()

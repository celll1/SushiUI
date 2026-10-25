"""One decoded image ahead; preprocessing and random draws stay on the consumer."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import time

from .prefill_metrics import prefill_count, prefill_duration, prefill_work


def file_prefill_eligible(owner, items):
    if (getattr(owner, 'is_moss_image', False) or getattr(owner, 'use_reference_images', False)
            or getattr(owner, 'use_condition_images', False)):
        return False
    return bool(items) and all(item.get('item_type') != 'video'
        and item.get('_danbooru_image_bytes') is None
        and isinstance(item.get('image_path'), str) for item, _ in items)


@contextmanager
def decoded_prefill_images(items, *, enabled, loader, check_stop=None):
    if not enabled:
        def synchronous():
            for pair in items:
                if check_stop is not None:
                    check_stop()
                yield pair, None
        yield synchronous()
        return

    def decode(pair):
        started = time.perf_counter()
        image = loader(pair[0]['image_path'])
        try:
            image.load()
            return image, time.perf_counter() - started
        except BaseException:
            image.close()
            raise

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='prefill-image')
    pending = None
    active_image = None
    def consume():
        nonlocal pending, active_image
        iterator = iter(items)
        pair = next(iterator, None)
        if pair is None:
            return
        while pair is not None:
            if check_stop is not None:
                check_stop()
            if pending is None:
                pending = executor.submit(decode, pair)
                prefill_count('decode_submitted')
            with prefill_work('decode_wait'):
                active_image, seconds = pending.result()
            pending = None
            prefill_duration('decode_worker', seconds)
            following = next(iterator, None)
            if following is not None:
                pending = executor.submit(decode, following)
                prefill_count('decode_submitted')
            try:
                yield pair, active_image
            finally:
                active_image.close()
                active_image = None
            pair = following
    stream = consume()
    try:
        yield stream
    finally:
        stream.close()
        if active_image is not None:
            active_image.close()
        if pending is not None:
            if not pending.cancel():
                try:
                    image, _ = pending.result()
                except BaseException:
                    pass
                else:
                    image.close()
            prefill_count('decode_discarded')
        executor.shutdown(wait=True, cancel_futures=True)

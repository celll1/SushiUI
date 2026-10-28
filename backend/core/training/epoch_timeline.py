"""Read-only display epochs; never alter the trainer's local epoch budget."""
from functools import lru_cache
from pathlib import Path
import re

PREFIX_BYTES = 1024 * 1024


@lru_cache(maxsize=256)
def _reset_prefix(path, size, modified):
    # Initialization precedes per-step progress; cap legacy reads and cache by stat.
    with open(path, 'rb') as stream:
        text = stream.read(PREFIX_BYTES).decode('utf-8', errors='replace')
    seq = re.search(r'Metrics resume_seq = (\d+)', text)
    if seq is None:
        return None
    head = text[:seq.start()]
    reset = re.search(
        r'Dataset changed with concept settings at a clean update seam;[^\r\n]*'
        r'[\s\S]*?starting epoch (\d+) with the new plan, keeping step (\d+) and optimizer', head)
    if reset:
        return (int(seq[1]), int(reset[2]), int(reset[1]))
    reset = re.search(r'global_step=(\d+) and optimizer state, restarting epoch bookkeeping from a fresh boundary', head)
    return (int(seq[1]), int(reset[1]), 1) if reset else None


def read_dataset_resets(output_dir):
    resets = []
    try:
        paths = sorted((Path(output_dir) / 'logs').glob('training_*.log'))
    except OSError:
        return resets
    for path in paths:
        try:
            stat = path.stat()
            found = _reset_prefix(str(path), stat.st_size, stat.st_mtime_ns)
        except OSError:
            continue
        if found:
            seq, step, epoch = found
            resets.append(dict(resume_seq=seq, step=step, local_epoch=epoch))
    return resets


def epoch_timeline(rows, resets=(), current_step=None):
    """Rows are (resume_seq, zero-based epoch, first step, last step)."""
    rows = [(int(s or 0), int(e), int(a), int(b)) for s, e, a, b in rows
            if e is not None and a is not None and b is not None]
    if current_step is not None:
        rows = [(s, e, a, min(b, current_step)) for s, e, a, b in rows if a <= current_step]
    rows.sort()
    # A reset is admitted only when retained metrics corroborate its session/seam.
    valid = {r['resume_seq']: r for r in resets if any(
        s == r['resume_seq'] and a > r['step'] and e + 1 == r['local_epoch']
        for s, e, a, _ in rows)}
    boundaries = []
    offset, segment, highest, previous_epoch, previous_last = 0, 1, 0, None, None
    current = None
    seen_resets, seen_epochs = set(), set()
    for seq, epoch, first, last in rows:
        if seq in valid and seq not in seen_resets:
            reset = valid[seq]
            seen_resets.add(seq)
            segment += 1
            offset = max(highest, 1) + 1 - reset['local_epoch']
            display = epoch + 1 + offset
            boundaries.append(dict(epoch=max(0, highest - 1), step=reset['step'],
                                   display_epoch=max(highest, 1), next_epoch=display,
                                   kind='dataset_reset', segment=segment))
            previous_epoch = None
        display = epoch + 1 + offset
        if previous_epoch is not None and epoch > previous_epoch:
            key = (segment, epoch)
            if key not in seen_epochs:
                seen_epochs.add(key)
                ended = previous_epoch + 1 + offset
                boundaries.append(dict(epoch=ended - 1, step=previous_last,
                                       display_epoch=ended, next_epoch=display,
                                       kind='epoch', segment=segment))
        highest = max(highest, display)
        previous_epoch, previous_last = epoch, last
        current = dict(display_epoch=display, dataset_epoch=epoch + 1,
                       dataset_segment=segment, step=last)
    return dict(epoch_boundaries=sorted(boundaries, key=lambda b: (b['step'], b['segment'])),
                epoch_context=current)

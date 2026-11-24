"""Thin saved debug-latent step folders so training progress stays visible at bounded disk use."""
import re
import shutil
from pathlib import Path

_STEP = re.compile(r"step_(\d+)$")


def keep_step(step, latest, recent):
    """All within `recent` steps, every recent/5 back to 10x recent, every 2x recent beyond."""
    age = latest - step
    if age <= recent:
        return True
    if age <= 10 * recent:
        return step % max(1, recent // 5) == 0
    return step % (2 * recent) == 0


def thin(debug_dir, latest, recent):
    if recent <= 0 or debug_dir is None or not Path(debug_dir).is_dir():
        return 0
    removed = 0
    for folder in Path(debug_dir).iterdir():
        match = _STEP.match(folder.name)
        if folder.is_dir() and match and not keep_step(int(match.group(1)), latest, recent):
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
    return removed

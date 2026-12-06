"""Live weights kept aside for failure-safe EMA checkpoint export.

Held in host RAM when it fits with headroom; otherwise written to the system temporary
directory. Each EMA save copies every trainable parameter, so the disk path costs the
system drive a full parameter copy per save.
"""

from pathlib import Path
import shutil
import tempfile

import torch

# Host RAM left free after a RAM stash: at least this many bytes, or this share of physical RAM.
_RAM_HEADROOM_BYTES = 8 * 1024**3
_RAM_HEADROOM_SHARE = 0.15


def _fits_in_ram(total: int) -> bool:
    try:
        import psutil
        memory = psutil.virtual_memory()
    except Exception:  # noqa: BLE001 - without a reading, use the disk
        return False
    return memory.available - total >= max(_RAM_HEADROOM_BYTES, _RAM_HEADROOM_SHARE * memory.total)


class EmaParameterStash:
    def __init__(self, parameters):
        self.parameters = tuple(parameters)
        self.root = None
        self.values = None
        self.ready = False
        self.mutating = False

    def capture(self):
        total = sum(parameter.numel()*parameter.element_size() for _, parameter in self.parameters)
        if _fits_in_ram(total):
            self.values = [parameter.detach().to(device="cpu", copy=True) for _, parameter in self.parameters]
            self.ready = True
            return
        directory = Path(tempfile.gettempdir())
        if shutil.disk_usage(directory).free < total + 1024**3:
            raise OSError("Insufficient temporary disk space for EMA live-weight rollback")
        self.root = Path(tempfile.mkdtemp(prefix="sushi-ema-stash-", dir=directory))
        try:
            for index, (_, parameter) in enumerate(self.parameters):
                value = parameter.detach().to(device="cpu", copy=True)
                torch.save(value, self.root / f"{index}.pt")
                del value
            self.ready = True
        except BaseException:
            self.close()
            raise

    def _stored(self, index):
        if self.values is not None:
            return self.values[index]
        return torch.load(self.root / f"{index}.pt", map_location="cpu", weights_only=True)

    @torch.no_grad()
    def restore(self):
        errors = []
        for index, (name, parameter) in enumerate(self.parameters):
            try:
                value = self._stored(index)
                parameter.copy_(value)
                del value
            except BaseException as exc:
                errors.append((name, exc))
        if errors:
            kept = ("rollback copies retained in host memory" if self.values is not None
                    else f"rollback files retained at {self.root}")
            raise RuntimeError(f"EMA live-weight restoration failed; {kept}: "
                               f"{errors[0][0]}: {errors[0][1]}") from errors[0][1]
        self.mutating = False

    def close(self):
        if self.mutating:
            return
        self.values = None
        if self.root is not None:
            root = self.root.resolve()
            parent = Path(tempfile.gettempdir()).resolve()
            if root.parent != parent or not root.name.startswith("sushi-ema-stash-"):
                raise RuntimeError("Invalid EMA temporary stash ownership")
            shutil.rmtree(root)
            self.root = None

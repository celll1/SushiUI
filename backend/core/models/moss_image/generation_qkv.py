"""MOSS owns projection sites and lifetime; shared code owns concatenation."""
import torch
from .performance import phase
from core.models.common.qkv_fusion import FusedConvRotQKV, validate_qkv, qkv_scope

ATTRIBUTE = '_generation_fused_qkv'


def describe(requested):
    return dict(requested=requested, installed_blocks=0, applied=False, calls=0,
        extra_bytes=0, reason='not_entered', skipped={}, closed=True)


class GenerationQKV:
    def __init__(self, model, record, *, device, blocked=None):
        self.record = record
        self.instances = []
        self.scope = qkv_scope(record['requested'])
        self.owner_token = self.scope.__enter__()
        try:
            self._install(model, record, device=device, blocked=blocked)
        except BaseException:
            self.close()
            raise

    def _install(self, model, record, *, device, blocked):
        if not record['requested']:
            record['reason'] = 'disabled'
            return
        if blocked or torch.device(device).type != 'cuda':
            record['reason'] = blocked or 'cpu'
            return
        from .vendor.pipeline_moss_image import _Block
        candidates = []
        for path, block in model.named_modules():
            if type(block) is not _Block:
                continue
            try:
                if hasattr(block, ATTRIBUTE):
                    raise ValueError('already installed')
                projections = tuple(block.proj[key] for key in ('q', 'k', 'v'))
                size = validate_qkv(projections)
                if any(module.weight.device.type != 'cuda' for module in projections):
                    raise ValueError('projections are not resident on CUDA')
            except ValueError as error:
                record['skipped'][path] = str(error)
                continue
            candidates.append((block, projections, size))
        total = sum(size for _, _, size in candidates)
        if not candidates:
            record['reason'] = 'no_eligible_blocks'
            return
        free, _ = torch.cuda.mem_get_info(torch.device(device))
        if free < total + 2 * 1024**3:
            record['reason'] = 'vram_headroom'
            return
        try:
            with phase('qkv_fusion.prepare'):
                for block, projections, size in candidates:
                    fused = FusedConvRotQKV(projections, owner_token=self.owner_token)
                    # Request buffers stay outside checkpoint and module traversal.
                    object.__setattr__(block, ATTRIBUTE, fused)
                    self.instances.append((block, fused))
            record.update(installed_blocks=len(self.instances),extra_bytes=total,reason='eligible',closed=False)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.instances:
            self.record['calls'] = sum(module.calls for _, module in self.instances)
            self.record['applied'] = bool(self.record['calls'])
        for block, fused in reversed(self.instances):
            if getattr(block, ATTRIBUTE, None) is fused:
                object.__delattr__(block, ATTRIBUTE)
        self.instances.clear()
        self.record['closed'] = True
        if self.scope is not None:
            self.scope.__exit__(None, None, None)
            self.scope = None

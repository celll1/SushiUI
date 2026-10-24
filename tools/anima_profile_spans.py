"""Scoped diagnostic spans; never installed by production generation."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from functools import wraps
import time


def geometry(args):
    for value in args:
        if hasattr(value, 'shape') and hasattr(value, 'stride'):
            return {'shape': list(value.shape), 'stride': list(value.stride()),
                    'dtype': str(value.dtype), 'device': str(value.device)}
    return {}


class Spans:
    def __init__(self, torch, *, cuda=False, annotations=False):
        self.torch, self.cuda, self.annotations = torch, cuda, annotations
        self.nodes, self.stack = [], []

    @contextmanager
    def span(self, category, metadata=None):
        node = dict(category=category, metadata=metadata or {}, children=[])
        if self.cuda:
            node['start'] = self.torch.cuda.Event(enable_timing=True)
            node['end'] = self.torch.cuda.Event(enable_timing=True)
        if self.stack:
            self.stack[-1]['children'].append(node)
        self.nodes.append(node)
        self.stack.append(node)
        annotation = self.torch.profiler.record_function('anima_profile::' + category) if self.annotations else nullcontext()
        with annotation:
            started = time.perf_counter()
            if self.cuda:
                node['start'].record()
            try:
                yield
            finally:
                if self.cuda:
                    node['end'].record()
                node['cpu_ms'] = (time.perf_counter() - started) * 1000
                assert self.stack.pop() is node

    def summary(self):
        assert not self.stack, 'Incomplete profiling scope'
        if self.cuda:
            self.torch.cuda.synchronize()
        for node in self.nodes:
            node['cuda_ms'] = node['start'].elapsed_time(node['end']) if self.cuda else 0
        rows = defaultdict(lambda: dict(calls=0, cpu_inclusive_ms=0., cpu_exclusive_ms=0.,
                                       cuda_inclusive_ms=0., cuda_exclusive_ms=0., geometries=[]))
        for node in self.nodes:
            row = rows[node['category']]
            row['calls'] += 1
            for clock in ('cpu', 'cuda'):
                elapsed = node[clock + '_ms']
                children = sum(child[clock + '_ms'] for child in node['children'])
                row[clock + '_inclusive_ms'] += elapsed
                row[clock + '_exclusive_ms'] += max(0., elapsed - children)
            if node['metadata'] and node['metadata'] not in row['geometries']:
                row['geometries'].append(node['metadata'])
        return dict(rows)


class Patches:
    def __init__(self, spans):
        self.spans, self.restore = spans, []

    def wrap(self, owner, name, category, *, root=False):
        original = getattr(owner, name)
        owned = name in vars(owner)
        saved = vars(owner).get(name)

        @wraps(original)
        def timed(*args, **kwargs):
            if not root and not self.spans.stack:
                return original(*args, **kwargs)
            with self.spans.span(category, geometry(args)):
                return original(*args, **kwargs)

        setattr(owner, name, timed)
        self.restore.append((owner, name, owned, saved))

    def close(self):
        for owner, name, owned, saved in reversed(self.restore):
            if owned:
                setattr(owner, name, saved)
            else:
                delattr(owner, name)
        self.restore.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()


def instrument_anima(model, spans):
    from core.inference import fixed_kv_cache
    patches = Patches(spans)
    try:
        patches.wrap(model, 'forward', 'denoiser', root=True)
        patches.wrap(model, '_preprocess_text_embeds', 'conditioning.preprocess')
        patches.wrap(model.llm_adapter, 'forward', 'conditioning.adapter')
        patches.wrap(model.pos_embedder, 'forward', 'position_embeddings')
        patches.wrap(model.final_layer, 'forward', 'output_head')
        regions = (getattr(model, '_residual_unet_spec', None) or {}).get('regions', [])
        coarse = {index for region in regions for index in range(region['start_block'], region['end_block'])}
        for index, block in enumerate(model.blocks):
            level = 'coarse' if index in coarse else 'fine'
            patches.wrap(block, 'forward', level + '.block')
            for part, label in (('self_attn', 'self_attention'), ('cross_attn', 'cross_attention'), ('mlp', 'mlp')):
                patches.wrap(getattr(block, part), 'forward', level + '.' + label)
        hybrid = getattr(model, 'rewiring_modules', None)
        if hybrid is not None:
            for group in ('down', 'up', 'local', 'features'):
                for module in getattr(hybrid, group).values():
                    patches.wrap(module, 'forward', 'hybrid.' + group)
            for module in hybrid.skips.values():
                patches.wrap(module, 'capture_grid', 'hybrid.skip_capture')
                patches.wrap(module, 'restore_grid', 'hybrid.skip_restore')
        cnn = getattr(model, 'rewiring_multiscale', None)
        if cnn is not None:
            for module in cnn.regions.values():
                for part in ('encode', 'down', 'step', 'decode'):
                    patches.wrap(module, part, 'cnn.' + part)
        gates = getattr(model, 'rewiring_detail_gates', None)
        if gates is not None:
            for module in gates.regions.values():
                patches.wrap(module, 'forward', 'hybrid.detail_gate')
        for name in ('interpolate', 'avg_pool2d'):
            patches.wrap(spans.torch.nn.functional, name, 'ops.' + name)
        patches.wrap(spans.torch, 'cat', 'ops.cat')
        patches.wrap(fixed_kv_cache, 'module_identity', 'cache.identity')
        return patches
    except BaseException:
        patches.close()
        raise

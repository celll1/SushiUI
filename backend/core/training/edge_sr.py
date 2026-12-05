"""Fit either Edge SR model family on registered original RGB images."""
from contextlib import closing, nullcontext
import json
import math
from pathlib import Path
import sqlite3
import threading

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from core.edge_sr import EdgeSR, load_model, save_model


class ImagePatches:
    def __init__(self, db, dataset_ids, rng):
        self.db, self.rng = db, rng
        self.ids, self.positions = [], []
        self.pool = []
        self.pool_items = {}
        self.decoded = {k: set() for k in dataset_ids}
        self.sampled = {k: set() for k in dataset_ids}
        self.reads = dict.fromkeys(dataset_ids, 0)
        self.patch_draws = dict.fromkeys(dataset_ids, 0)
        self.dataset_ids = tuple(dataset_ids)
        self.images = self.unreadable = self.cursor = 0
        for dataset_id in dataset_ids:
            rows = db.execute("SELECT id FROM dataset_items WHERE dataset_id=?", (dataset_id,))
            ids = np.fromiter((row[0] for row in rows), dtype=np.int64)
            if not len(ids):
                raise ValueError(f"Dataset {dataset_id} has no indexed items")
            self.ids.append(ids)
            self.positions.append(0)

    def make_group(self, rgb, corpus):
        w, h = rgb.size
        patches = []
        for _ in range(8):
            x = int(self.rng.integers(max(1, w - 128 + 1)))
            y = int(self.rng.integers(max(1, h - 128 + 1)))
            patch = np.asarray(rgb.crop((x, y, min(x+128, w), min(y+128, h))))
            if min(patch.shape[:2]) < 128:
                patch = np.pad(patch, ((0, 128-patch.shape[0]), (0, 128-patch.shape[1]), (0, 0)), mode="edge")
            patches.append(patch)
        return patches

    def refill(self, audit, stop):
        # Rotate datasets equally and sample without replacement inside each dataset.
        corpus = self.cursor % len(self.ids)
        ids = self.ids[corpus]
        self.cursor += 1
        for _ in range(len(ids)):
            if stop.is_set():
                return
            pos = self.positions[corpus]
            if pos == 0:
                self.rng.shuffle(ids)
            item_id = int(ids[pos])
            self.positions[corpus] = (pos + 1) % len(ids)
            row = self.db.execute(
                "SELECT i.item_type,i.image_path,d.path FROM dataset_items i JOIN datasets d "
                "ON d.id=i.dataset_id WHERE i.id=?", (item_id,)).fetchone()
            if not row or row[0] in ("audio", "video"):
                continue
            path = Path(row[2]) / row[1]
            try:
                with Image.open(path) as source:
                    rgb = ImageOps.exif_transpose(source).convert("RGB")
                    patches = self.make_group(rgb, corpus)
            except (OSError, ValueError, Image.DecompressionBombError):
                self.unreadable += 1
                continue
            slot = self.images % 64
            if slot == len(self.pool):
                self.pool.append(patches)
            else:
                self.pool[slot] = patches
            self.images += 1
            ds = self.dataset_ids[corpus]
            self.pool_items[slot] = (ds, item_id)
            self.decoded[ds].add(item_id)
            self.reads[ds] += 1
            if audit:
                audit.write(json.dumps([item_id, str(path)]) + "\n")
            return
        raise ValueError("A selected dataset has no readable still images")

    def draw_group(self):
        slot = int(self.rng.integers(len(self.pool)))
        ds, item_id = self.pool_items[slot]
        self.sampled[ds].add(item_id)
        self.patch_draws[ds] += 1
        return self.pool[slot]

    def exposure(self):
        counts = {}
        for ds in self.dataset_ids:
            eligible = self.db.execute("SELECT COUNT(*) FROM dataset_items WHERE dataset_id=? "
                                       "AND COALESCE(item_type,'') NOT IN ('audio','video')", (ds,)).fetchone()[0]
            counts[ds] = dict(indexed_stills=eligible, image_reads=self.reads[ds],
                              unique_read_items=len(self.decoded[ds]), unique_sampled_items=len(self.sampled[ds]),
                              patch_seen=self.patch_draws[ds], read_pass_equivalent=self.reads[ds]/max(1,eligible))
        return dict(per_dataset=counts, image_reads=self.images, patch_seen=sum(self.patch_draws.values()),
                    unique_sampled_items=sum(map(len,self.sampled.values())), unreadable=self.unreadable)

    def batch(self):
        patches = []
        for _ in range(12):
            group = self.draw_group()
            patch = group[int(self.rng.integers(len(group)))]
            x, y = self.rng.integers(0, 33, size=2)
            patch = patch[y:y+96, x:x+96]
            if self.rng.integers(2):
                patch = patch[:, ::-1]
            patches.append(np.rot90(patch, int(self.rng.integers(4))))
        return np.stack(patches)


def image_tensor(batch, device):
    return torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float() / 255


def reconstruction_loss(pred, target):
    diff = pred - target
    grad_x = diff[..., 1:] - diff[..., :-1]
    grad_y = diff[..., 1:, :] - diff[..., :-1, :]
    return diff.abs().mean() + 0.18 * (grad_x.abs().mean() + grad_y.abs().mean())


def train(db_path, dataset_ids, steps, learning_rate, seed, initial, output, stop, progress,
          audit_path=None, style_labels=None):
    from core.gpu_coordinator import gpu_coordinator
    from core.tagger.tagger_offload import TaggerTrainerHandle

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = load_model(initial) if initial else EdgeSR()
    model.train()
    from core.edge_sr_context import ContextSR
    from core.training.edge_sr_perceptual import ContextPatches, PerceptualObjective, TextureObjective
    contextual = isinstance(model, ContextSR)
    objective = None
    if contextual:
        objective = TextureObjective() if hasattr(model, "texture") else PerceptualObjective()
    if isinstance(objective, TextureObjective):
        from core.edge_sr_texture import verified_base
        verified_base(Path(output).parent)
    handle = None
    step = 0
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as db, (
        open(audit_path, "w", encoding="utf-8") if audit_path else nullcontext()) as audit:
        data = ContextPatches(db, dataset_ids, rng, style_labels) if contextual else ImagePatches(db, dataset_ids, rng)
        for _ in range(max(12, len(dataset_ids))):
            data.refill(audit, stop)
            if stop.is_set():
                return 0
        try:
            with gpu_coordinator.trainer_allocation() if device.type == "cuda" else nullcontext():
                model.to(device, memory_format=torch.channels_last)
                if objective is not None:
                    objective.to(device)
                optim = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
                if device.type == "cuda":
                    handle = TaggerTrainerHandle(Path(output).stem, str(Path(output).parent),
                                                 threading.Event(), threading.Event(), threading.Event(), device_index=0)
                    handle.attach(model, optim, objective)
                    gpu_coordinator.register_trainer(handle)
            for index in range(steps):
                if handle:
                    handle.service_pause(stop, stop.is_set)
                if stop.is_set():
                    break
                if index % 3 == 0:
                    data.refill(audit, stop)
                    if stop.is_set():
                        break
                if contextual:
                    loss = objective.batch_loss(model, data, index, device)
                else:
                    loss = _reconstruction_batch(model, data, rng, index, device)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optim.param_groups[0]["lr"] = learning_rate * (0.15 + 0.85 * (1 + math.cos(math.pi*index/steps))/2)
                optim.step()
                step = index + 1
                if step == 1 or step % 10 == 0 or step == steps:
                    progress(dict(step=step, loss=float(loss.detach()), images=data.images, unreadable=data.unreadable))
        finally:
            if handle:
                gpu_coordinator.unregister_trainer(handle)
                handle.detach()
        if step:
            record = dict(**data.exposure(), steps=step, seed=seed, starting_lr=learning_rate,
                          parent=Path(initial).name if initial else None, sampling="rotating patch pool")
            save_model(model, output, training_record=record)
    return step


def _reconstruction_batch(model, data, rng, index, device):
    pixels = data.batch()
    hr = image_tensor(pixels, device)
    stages = 3 if index % 23 == 22 else 2 if index % 5 == 4 else 1
    scale = 2 ** stages
    kernel = rng.choice(["bicubic", "lanczos", "area", "bilinear", "lanczos"])
    if kernel == "lanczos":
        size = (pixels.shape[2] // scale, pixels.shape[1] // scale)
        small = [np.asarray(Image.fromarray(p).resize(size, Image.Resampling.LANCZOS)) for p in pixels]
        lr = image_tensor(np.stack(small), device)
    else:
        options = {} if kernel == "area" else {"align_corners": False, "antialias": True}
        lr = F.interpolate(hr, scale_factor=1/scale, mode=kernel, **options)
    pred = (lr.clamp(0, 1) * 255).round() / 255
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
        for _ in range(stages):
            pred = model(pred)
        return reconstruction_loss(pred.float(), hr)

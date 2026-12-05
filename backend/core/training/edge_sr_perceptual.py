"""Learn global appearance and local high-frequency synthesis from matched LR views."""
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from core.edge_sr_context import overview
from core.training.edge_sr import ImagePatches, image_tensor


class ContextPatches(ImagePatches):
    side = 160

    def __init__(self, db, dataset_ids, rng, style_labels=None):
        super().__init__(db, dataset_ids, rng)
        self.labels = [(style_labels or {}).get(k, -1) for k in dataset_ids]

    def make_group(self, rgb, corpus):
        side = self.side
        w, h = rgb.size
        if min(w, h) < side:
            rgb = Image.fromarray(np.pad(np.asarray(rgb), ((0,max(0,side-h)), (0,max(0,side-w)), (0,0)), mode="edge"))
        w, h = rgb.size
        w, h = w//8*8, h//8*8
        rgb = rgb.crop((0, 0, w, h))
        xy = [(int(self.rng.integers((w-side)//8+1))*8, int(self.rng.integers((h-side)//8+1))*8) for _ in range(6)]
        def patches(image, s):
            return [np.asarray(image.crop((x//s,y//s,(x+side)//s,(y+side)//s))) for x,y in xy]
        group = {"hr": patches(rgb, 1), "label": self.labels[corpus]}
        kernel = [Image.Resampling.LANCZOS, Image.Resampling.LANCZOS, Image.Resampling.BICUBIC, Image.Resampling.BOX][int(self.rng.integers(4))]
        for s in (2,4,8):
            low = rgb.resize((w//s,h//s), kernel)
            group[s] = (overview(low), patches(low, s))
        return group

    def paired_batch(self, scale, device):
        hr, lr, scenes, labels = [], [], [], []
        for _ in range(6):
            group = self.draw_group()
            i = int(self.rng.integers(len(group["hr"])))
            overview_rgb, small = group[scale]
            turns = int(self.rng.integers(4))
            flip = bool(self.rng.integers(2))
            for dest, img in ((hr, group["hr"][i]), (lr, small[i]), (scenes, overview_rgb)):
                dest.append(np.rot90(img[:, ::-1] if flip else img, turns))
            labels.append(group["label"])
        return (image_tensor(np.stack(hr),device), image_tensor(np.stack(lr),device),
                image_tensor(np.stack(scenes),device), torch.tensor(labels, device=device))


class TextureObjective(nn.Module):
    def loss_for(self, model, hr, low, scenes, labels, scale, origin=(0, 0)):
        device = low.device
        observation = low
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16,
                enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
            ctx = model.scene(scenes-0.5)
            if scale == 8:
                low = (model(low, ctx, 4).float()*255).round()/255
            factor = 2 if scale == 8 else scale
            base = model(low, ctx, factor).float()
        base = (base*255).round()/255
        pred = model.texture(base, observation, ctx, scale, origin)
        # Line-art examples teach the head to retain the frozen reconstruction.
        target = torch.where((labels == 1)[:, None, None, None], base, hr)
        def bands(image):
            z = (0.299*image[:, :1]+0.587*image[:, 1:2]+0.114*image[:, 2:])[..., 10:-10, 10:-10]
            a = z[..., 2:, 2:]
            signals = torch.cat((a-z[..., 2:, 1:-1], a-z[..., 1:-1, 2:],
                                 a-z[..., 1:-1, 1:-1], z[..., 2:, 1:-1]-z[..., 1:-1, 2:],
                                 a-F.avg_pool2d(z, 3, 1)), 1)
            return torch.log1p(128*F.avg_pool2d(signals.abs(), 12, 6))
        estimated, reference = bands(pred), bands(target)
        distance = F.smooth_l1_loss(estimated, reference, beta=0.10, reduction="none")
        stats = (distance * (1 + 0.7*(reference > estimated))).mean()
        return stats + 0.4*F.l1_loss(pred, target) + F.l1_loss(
            F.avg_pool2d(pred-base, scale), torch.zeros_like(F.avg_pool2d(base, scale)))

    def batch_loss(self, model, data, index, device):
        scale = 8
        hr, low, scenes, labels = data.paired_batch(scale, device)
        return self.loss_for(model, hr, low, scenes, labels, scale, (13*index, 29*index))


class PerceptualObjective(nn.Module):
    def __init__(self):
        super().__init__()
        import lpips
        self.distance = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False)

    def appearance(self, pred, target, low, factor):
        pred, target = pred.float(), target.float()
        # The crop boundary has incomplete same-image context in training.
        interior = (..., slice(12,-12), slice(12,-12))
        p, t = pred[interior], target[interior]
        percept = self.distance(p.contiguous()*2-1, t.contiguous()*2-1).mean()
        fidelity = F.l1_loss(F.avg_pool2d(pred,factor)[...,2:-2,2:-2], low[...,2:-2,2:-2])
        def energy(im):
            band = im - F.avg_pool2d(F.pad(im,(1,1,1,1),mode="replicate"),3,1)
            return F.avg_pool2d(band.abs(), 8)
        pe, te = energy(p), energy(t)
        texture = F.l1_loss(torch.log1p(64*pe), torch.log1p(64*te))
        return 0.70*percept + 0.10*texture + 0.80*fidelity + 0.20*F.l1_loss(p,t)

    def batch_loss(self, model, data, index, device):
        scale = (4,8,4,2,8)[index % 5]
        hr, low, scenes, labels = data.paired_batch(scale, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=="cuda" and torch.cuda.is_bf16_supported()):
            ctx = model.scene(scenes-0.5)
            first = min(4, scale)
            mid = model(low,ctx,first)
            if scale == 8:
                # Match the quantized interstage canvas; supervise the first stage directly.
                mid_lr = mid.detach().float().mul(255).round()/255
                pred = model(mid_lr,ctx,2)
            else:
                pred = mid
        loss = self.appearance(pred,hr,low,scale)
        if scale == 8:
            loss = loss + 0.25*self.appearance(mid,F.avg_pool2d(hr,2),low,4)
        known = labels >= 0
        if known.any():
            target = 0.05 + 0.90*labels[known].float()
            loss = loss + 0.13*F.binary_cross_entropy_with_logits(ctx[known,0].float(),target)
        return loss

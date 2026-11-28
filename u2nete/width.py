"""Vessel width tools for the width tests (W1): label re-drawing at another width and width conditioning (FiLM).

Re-drawing keeps each vessel's own width pattern. For every pixel we store its distance d to the nearest label
centreline pixel and the vessel radius R at that centreline pixel; the label at width factor s is {d <= s * R + c}.
Both maps are stored as uint8 in quarter pixels (0 to 63.75 px), which is ample for retinal vessels.
"""
import math

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

Q = 4.0          # quarter-pixel quantisation of the stored maps
OFFSET = -0.25   # c above: best s = 1 fidelity (Dice 0.93-0.97 against the original label, checked on all 4 datasets)
S_GRID = (0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.45, 1.6)   # width factors at which each label's real width is measured


def mean_diameter(mask):
    """Mean vessel diameter at centreline pixels, as in label_style_test.py (2 x distance to background - 1)."""
    g = mask.astype(bool)
    sk = skeletonize(g)
    if not sk.any():
        return float("nan")
    return float((2.0 * distance_transform_edt(g) - 1.0)[sk].mean())


def relative_width(gt, fov, fov_diameter):
    """Label width relative to the FOV diameter, x 1000 (label_style_test.label_stats, width_rel x 1000)."""
    return 1000.0 * mean_diameter(gt.astype(bool) & fov.astype(bool)) / float(fov_diameter)


def render_maps(gt):
    """(d, R) as uint8 quarter-pixel maps for re-drawing the label at another width."""
    g = gt.astype(bool)
    sk = skeletonize(g)
    if not sk.any():
        z = np.full(g.shape, 255, np.uint8)
        return z, np.zeros(g.shape, np.uint8)
    inside = distance_transform_edt(g)
    d, idx = distance_transform_edt(~sk, return_indices=True)
    radius = inside[idx[0], idx[1]]
    del idx
    dq = np.minimum(np.rint(d * Q), 255).astype(np.uint8)
    rq = np.minimum(np.rint(radius * Q), 255).astype(np.uint8)
    return dq, rq


def render(dq, rq, s, offset=None):
    """Label at width factor s from the stored maps."""
    c = OFFSET if offset is None else offset
    return (dq.astype(np.float32) <= s * rq.astype(np.float32) + c * Q).astype(np.uint8)


class WidthFiLM(nn.Module):
    """Feature-wise scale and shift of the U2NET decoder stages from the target width w.

    A small MLP maps log(w / 4) to (scale - 1, shift) for every channel of every decoder stage. The last layer starts
    at zero, so an untrained conditioning leaves the network exactly as plain `rgb`. Set the width with set_width()
    before each forward pass: a tensor of shape (B,) in training, or one number for a whole image at inference.
    """

    STAGES = ("stage5d", "stage4d", "stage3d", "stage2d", "stage1d")

    def __init__(self, channels=64, hidden=32):
        super().__init__()
        self.channels = channels
        self.mlp = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, 2 * channels * len(self.STAGES)))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.width = None
        self._gb = None

    def set_width(self, w):
        dev = self.mlp[0].weight.device
        self.width = torch.as_tensor(w, dtype=torch.float32, device=dev).reshape(-1)

    def attach(self, u2net):
        u2net.register_forward_pre_hook(self._prepare)
        for i, name in enumerate(self.STAGES):
            getattr(u2net, name).register_forward_hook(self._make_hook(i))

    def _prepare(self, module, inputs):
        if self.width is None:
            raise RuntimeError("width-conditioned model: call model.wfilm.set_width(w) before the forward pass")
        x = inputs[0]
        w = self.width.to(x.device)
        if w.numel() == 1:
            w = w.expand(x.shape[0])
        if w.numel() != x.shape[0]:
            raise RuntimeError(f"width has {w.numel()} values for a batch of {x.shape[0]}")
        gb = self.mlp(torch.log(w / 4.0)[:, None])
        self._gb = gb.view(x.shape[0], len(self.STAGES), 2, self.channels)

    def _make_hook(self, i):
        def hook(module, inputs, out):
            g = self._gb[:, i, 0, :, None, None].to(out.dtype)
            b = self._gb[:, i, 1, :, None, None].to(out.dtype)
            if not torch.is_grad_enabled():
                # inference: the same arithmetic in place, so no extra full-size copies (memory-capped shared GPU)
                return out.mul_(1.0 + g).add_(b)
            return out * (1.0 + g) + b
        return hook


def log_uniform(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))

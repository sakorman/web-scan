"""Pyramidal sparse Lucas-Kanade flow on Apple Metal using PyTorch MPS."""

from pathlib import Path

import numpy as np
import torch


class MetalFlow:
    def __init__(self):
        if not torch.backends.mps.is_available():
            raise RuntimeError("Metal 设备不可用，CPU 对照请显式选择 --flow cpu")
        self.kernels = torch.mps.compile_shader(
            Path(__file__).with_suffix(".metal").read_text()
        )

    def prepare(self, image):
        base = torch.from_numpy(image).to(device="mps", dtype=torch.float32)
        levels = [base]
        while len(levels) < 4 and min(base.shape) >= 48:
            h, w = base.shape
            half = base.new_empty(((h + 1) // 2, (w + 1) // 2))
            self.kernels.downsample(half, base, w, h, threads=half.numel())
            levels.append(half)
            base = half
        return levels

    def _one_way(self, source, target, points):
        shifts = torch.zeros_like(points)
        for level in reversed(range(len(source))):
            h, w = source[level].shape
            self.kernels.track(
                shifts,
                points,
                source[level],
                target[level],
                w,
                h,
                1 << level,
                threads=len(points),
            )
        return points + shifts

    def follow(self, source, target, xy):
        points = torch.from_numpy(np.ascontiguousarray(xy, dtype=np.float32)).to("mps")
        predicted = self._one_way(source, target, points)
        returned = self._one_way(target, source, predicted)
        result = predicted.cpu().numpy()
        error = np.linalg.norm(returned.cpu().numpy() - xy, axis=1)
        return result, np.isfinite(result).all(axis=1) & (error <= 1.0)

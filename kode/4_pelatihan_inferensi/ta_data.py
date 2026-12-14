"""
ta_data.py
==========
Memuat irisan (.npy), label, dan pembagian fold untuk pelatihan M1/M2.

- Semua irisan dimuat sekali ke RAM (float16, sekitar 1,8 GB untuk 571 subjek x 2 sesi).
- Augmentasi dilakukan di GPU per batch: rotasi/translasi kecil dan variasi intensitas
  yang SAMA untuk kedua sesi dan ke-16 irisan satu subjek (perubahan antar-waktu tidak
  tercampur augmentasi). Tanpa horizontal flip.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SESI = ("ses-M000", "ses-M012")


def pid(ptid):
    return "sub-ADNI" + ptid.replace("_", "")


def baca_kohort(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["PTID"]: r for r in rows}


def baca_folds(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def muat_irisan(ptids, slices_dir, verbose=True):
    """Mengembalikan tensor (N, 2, K, H, W) float16 sesuai urutan ptids."""
    arr = None
    for i, p in enumerate(ptids):
        pair = [np.load(Path(slices_dir) / f"{pid(p)}_{s}.npy") for s in SESI]
        x = np.stack(pair)  # (2, K, H, W)
        if arr is None:
            arr = np.empty((len(ptids),) + x.shape, dtype=np.float16)
        arr[i] = x
        if verbose and (i + 1) % 100 == 0:
            print(f"  ... {i + 1}/{len(ptids)} subjek dimuat")
    return torch.from_numpy(arr)


def augmentasi(x, rot_deg=5.0, trans_frac=0.03, skala_int=0.1, geser_int=0.1):
    """x: (B, S, K, H, W) di GPU. Satu transformasi per subjek, sama untuk semua S dan K."""
    B, S, K, H, W = x.shape
    dev = x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(rot_deg)
    tx = (torch.rand(B, device=dev) * 2 - 1) * trans_frac * 2
    ty = (torch.rand(B, device=dev) * 2 - 1) * trans_frac * 2
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)  # (B,2,3)
    theta = theta.repeat_interleave(S * K, dim=0)
    xi = x.reshape(B * S * K, 1, H, W).float()
    grid = F.affine_grid(theta, xi.shape, align_corners=False)
    bg = xi.amin(dim=(2, 3), keepdim=True)
    xi = F.grid_sample(xi - bg, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + bg
    xi = xi.reshape(B, S, K, H, W)
    a = 1 + (torch.rand(B, 1, 1, 1, 1, device=dev) * 2 - 1) * skala_int
    b = (torch.rand(B, 1, 1, 1, 1, device=dev) * 2 - 1) * geser_int
    return xi * a + b


class Batcher:
    """Iterator batch sederhana di atas tensor yang sudah ada di RAM."""

    def __init__(self, X, y, idx, batch, acak, seed=0):
        self.X, self.y, self.idx, self.batch, self.acak = X, y, list(idx), batch, acak
        self.g = torch.Generator().manual_seed(seed)

    def __iter__(self):
        idx = torch.tensor(self.idx)
        if self.acak:
            idx = idx[torch.randperm(len(idx), generator=self.g)]
        for i in range(0, len(idx), self.batch):
            j = idx[i:i + self.batch]
            yield j, self.X[j], self.y[j]

    def __len__(self):
        return math.ceil(len(self.idx) / self.batch)

#!/usr/bin/env python3
"""Render E07 N = 100,000 snapshots as ink-on-paper frames for the public story page.

Every pixel is a histogram of simulated particle positions (projected onto the x-y plane);
nothing is drawn by hand. Only the tone mapping differs from benchmarks/e07_render.py.

Usage: python3 benchmarks/story_render.py <snapshots dir> assets/story
"""
import math, os, struct, sys

import numpy as np
from PIL import Image

SNAP, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

PAPER = np.array([244, 239, 228], float)  # #F4EFE4
INK = np.array([22, 20, 18], float)       # #161412
NIGHT = np.array([12, 11, 10], float)
STAR = np.array([246, 241, 230], float)


def read(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"E07SNAP1", path
        n, = struct.unpack("<i", f.read(4)); step, = struct.unpack("<q", f.read(8)); t, = struct.unpack("<d", f.read(8))
        xyz = np.frombuffer(f.read(12 * n), dtype="<f4").reshape(n, 3)
    return step, t, xyz


def frame(name, step, half, w, h, dark=False, tau=0.7):
    s, t, xyz = read(os.path.join(SNAP, f"{name}_s{step:07d}.bin"))
    px = w / (2 * half)  # pixels per length unit (square pixels)
    hh = h / px / 2
    H, _, _ = np.histogram2d(xyz[:, 1], xyz[:, 0], bins=[h, w], range=[[-hh, hh], [-half, half]])
    H = H[::-1]
    ink = 1 - np.exp(-H / tau)  # one particle is a soft dot; a crowded pixel saturates to ink
    a, b = (NIGHT, STAR) if dark else (PAPER, INK)
    img = a[None, None, :] * (1 - ink[..., None]) + b[None, None, :] * ink[..., None]
    out = os.path.join(OUT, f"{name.split('_')[0]}_t{t:05.2f}{'_dark' if dark else ''}.png")
    Image.fromarray(img.astype(np.uint8)).save(out, optimize=True)
    inside = int(H.sum())
    print(f"{out}  step={s} t={t:.3f}  half-width={half}  particles in frame={inside}/{len(xyz)}")


C = "collapse_n100000_e04_dt0.001"
P = "plummer_n100000_e04_dt0.005"
frame(C, 0, 1.35, 1000, 1000)
frame(C, 600, 1.35, 1000, 1000)
frame(C, 1000, 0.8, 1000, 1000, dark=True)
frame(C, 1200, 0.8, 1000, 1000, dark=True)
frame(C, 4000, 2.4, 2000, 860)
frame(P, 0, 1.6, 1000, 1000, dark=True)
frame(P, 2000, 1.6, 1000, 1000, dark=True)

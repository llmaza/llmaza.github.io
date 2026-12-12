#!/usr/bin/env python3
"""Stage E07: render the measured 100,000-particle snapshots into frames, an MP4 animation and still montages.

Needs numpy, Pillow and ffmpeg only (runs on the GPU pod next to the snapshots). Every pixel is computed from
simulated particle positions (E07SNAP1 files written by build/e07_sim); nothing is drawn by hand. The rendering is a
2-D histogram of orthographically projected positions (fixed camera scale, slow rotation about the z axis),
log tone-mapped with one normalisation for the whole sequence, plus a small blurred copy for glow.

Usage: python3 benchmarks/e07_render.py SNAPDIR OUTDIR
Writes OUTDIR/{e07_collapse_100k.mp4, e07_collapse_poster.png, e07_collapse_montage.png, e07_plummer_montage.png,
render_log.txt} and OUTDIR/snapshots_sub/ (every 10th collapse frame and every 10th Plummer frame, first 10,000 particles).
"""
import glob, math, os, re, struct, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SNAP, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
FR = os.path.join(OUT, "frames_tmp")
os.makedirs(FR, exist_ok=True)
SUB = os.path.join(OUT, "snapshots_sub")
os.makedirs(SUB, exist_ok=True)
T_FF = math.pi / (2 * math.sqrt(2))
log = open(os.path.join(OUT, "render_log.txt"), "w")


def read(path):
    with open(path, "rb") as f:
        magic = f.read(8)
        assert magic == b"E07SNAP1", path
        n, = struct.unpack("<i", f.read(4)); step, = struct.unpack("<q", f.read(8)); t, = struct.unpack("<d", f.read(8))
        xyz = np.frombuffer(f.read(12 * n), dtype="<f4").reshape(n, 3)
    return n, step, t, xyz


def write_sub(path, step, t, xyz):
    with open(path, "wb") as f:
        f.write(b"E07SNAP1"); f.write(struct.pack("<i", len(xyz))); f.write(struct.pack("<q", step)); f.write(struct.pack("<d", t))
        f.write(np.ascontiguousarray(xyz, dtype="<f4").tobytes())


# magma-like colour ramp (control points, linear interpolation)
CP = np.array([[0.00, 0, 0, 4], [0.13, 28, 16, 68], [0.30, 79, 18, 123], [0.48, 129, 37, 129], [0.62, 181, 54, 122],
               [0.76, 229, 80, 100], [0.88, 251, 135, 97], [0.96, 254, 194, 135], [1.00, 252, 253, 191]], float)
LUT = np.stack([np.interp(np.linspace(0, 1, 256), CP[:, 0], CP[:, k]) for k in (1, 2, 3)], 1).astype(np.uint8)


def blur(img, s):
    r = int(3 * s); x = np.arange(-r, r + 1); k = np.exp(-x * x / (2 * s * s)); k /= k.sum()
    pad = np.pad(img, r, mode="constant")
    a = np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 0, pad)
    return np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 1, a)


def project(xyz, ang, tilt):
    ca, sa, ct, st = math.cos(ang), math.sin(ang), math.cos(tilt), math.sin(tilt)
    x = ca * xyz[:, 0] - sa * xyz[:, 1]
    y = sa * xyz[:, 0] + ca * xyz[:, 1]
    z = xyz[:, 2]
    return x, ct * z - st * y  # screen x, screen y (camera tilted by `tilt` about the screen x axis)


def hist(xyz, ang, tilt, half, px):
    sx, sy = project(xyz, ang, tilt)
    H, _, _ = np.histogram2d(sy, sx, bins=px, range=[[-half, half], [-half, half]])
    return H[::-1]  # y up


def tone(H, vmax, k=0.4):
    g = H + 0.6 * blur(H, 2.0)
    v = np.log1p(g / k) / math.log1p(vmax / k)
    return LUT[(np.clip(v, 0, 1) * 255).astype(np.uint8)]


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def label(img, lines, foot):
    d = ImageDraw.Draw(img)
    y = 14
    for i, s in enumerate(lines):
        d.text((16, y), s, fill=(236, 236, 236) if i == 0 else (190, 190, 190), font=font(22 if i == 0 else 17)); y += 30 if i == 0 else 23
    d.text((16, img.height - 30), foot, fill=(150, 150, 150), font=font(15))
    return img


def frames(pattern):
    fs = sorted(glob.glob(os.path.join(SNAP, pattern)), key=lambda p: int(re.search(r"_s(\d+)\.bin$", p).group(1)))
    if not fs:
        raise SystemExit("no snapshots match " + pattern)
    return fs


FOOT = "Measured simulation data (not an illustration): every pixel is a histogram of simulated particle positions."

# ---------------------------------------------------------------- collapse animation
PX, HALF, TILT = 720, 1.35, math.radians(22)
cf = frames("collapse_n100000_e04_dt0.001_s*.bin")
print("collapse frames:", len(cf), file=log)
ang_total = math.radians(150)
# one normalisation for the whole sequence: max over sampled frames of the 99.97th percentile of the glow image
samples = []
for p in cf[:: max(1, len(cf) // 20)]:
    n, step, t, xyz = read(p)
    H = hist(xyz, 0.0, TILT, HALF, PX)
    g = H + 0.6 * blur(H, 2.0)
    samples.append(np.percentile(g, 99.97))
vmax = float(max(samples))
print("collapse vmax (glow counts per pixel):", vmax, file=log)
poster_idx = None
for i, p in enumerate(cf):
    n, step, t, xyz = read(p)
    ang = ang_total * i / max(1, len(cf) - 1)
    img = Image.fromarray(tone(hist(xyz, ang, TILT, HALF, PX), vmax))
    label(img, ["Cold collapse of 100,000 particles",
                f"t = {t:5.2f}   (t / t_ff = {t / T_FF:4.2f})   GPU leapfrog, dt = 0.001, E04 kernel"], FOOT)
    img.save(os.path.join(FR, f"c_{i:04d}.png"))
    if poster_idx is None and t >= 1.3:
        poster_idx = i; img.save(os.path.join(OUT, "e07_collapse_poster.png"))
    if i % 10 == 0:
        write_sub(os.path.join(SUB, f"collapse_n100000_e04_dt0.001_s{step:07d}_first10000.bin"), step, t, xyz[:10000])
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(FR, "c_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "slow", "-movflags", "+faststart",
                os.path.join(OUT, "e07_collapse_100k.mp4")], check=True)

# ---------------------------------------------------------------- montages (fixed camera, no rotation)
def montage(files, times, title, half, out, tff=None):
    pick = []
    for tt in times:
        best = min(files, key=lambda p: abs(read(p)[2] - tt)); pick.append(best)
    Hs = [hist(read(p)[3], math.radians(30), TILT, half, 360) for p in pick]
    vm = max(float(np.percentile(H + 0.6 * blur(H, 2.0), 99.97)) for H in Hs)
    W = Image.new("RGB", (360 * len(pick), 360 + 70), tuple(int(c) for c in LUT[0]))
    d = ImageDraw.Draw(W)
    d.text((12, 8), title, fill=(236, 236, 236), font=font(20))
    for k, (p, H) in enumerate(zip(pick, Hs)):
        t = read(p)[2]
        W.paste(Image.fromarray(tone(H, vm)), (360 * k, 40))
        s = f"t = {t:.2f}" + (f"  ({t / tff:.2f} t_ff)" if tff else "")
        d.text((360 * k + 10, 46), s, fill=(220, 220, 220), font=font(16))
    d.text((12, 360 + 46), FOOT + f"  Box half-width {half}.", fill=(150, 150, 150), font=font(13))
    W.save(out)


montage(cf, [0.0, 0.6, 1.0, 1.2, 2.0, 4.0], "Cold collapse, N = 100,000 (uniform sphere, R = 1, at rest), E04 kernel, dt = 0.001",
        HALF, os.path.join(OUT, "e07_collapse_montage.png"), T_FF)
pf = frames("plummer_n100000_e04_dt0.005_s*.bin")
print("plummer frames:", len(pf), file=log)
for i, p in enumerate(pf):
    if i % 10 == 0:
        n, step, t, xyz = read(p); write_sub(os.path.join(SUB, f"plummer_n100000_e04_dt0.005_s{step:07d}_first10000.bin"), step, t, xyz[:10000])
montage(pf, [0.0, 2.5, 5.0, 10.0], "Plummer sphere, N = 100,000 (Henon units), E04 kernel, dt = 0.005: equilibrium holds",
        1.6, os.path.join(OUT, "e07_plummer_montage.png"))
print("done", file=log)
log.close()

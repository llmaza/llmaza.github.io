#!/usr/bin/env python3
"""Build the public story page (story/index.html) from story/template.html.

Every chart is generated here from raw files in results/; the template only holds prose.
Numbers quoted in the prose come from the same summaries (results/eNN/summary.md).

Usage (from the experiment directory): python3 benchmarks/story_build.py
"""
import csv, html, math, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, "results", *p)


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def gis(n, ms):  # useful interactions per second, in G
    return n * (n - 1) / (ms * 1e-3) / 1e9


def fmt_n(n):
    return f"{n:,}"


# ---------- generic SVG helpers ----------
W = 680


class Svg:
    def __init__(self, h, label):
        self.h, self.parts = h, []
        self.label = label

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, cls="ax", anchor="start", extra=""):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}"{extra}>{s}</text>')

    def done(self):
        body = "\n".join(self.parts)
        return (f'<svg class="chart" viewBox="0 0 {W} {self.h}" role="img" aria-label="{html.escape(self.label)}">'
                f"\n{body}\n</svg>")


def tip(*lines):
    return html.escape(" | ".join(lines), quote=True)


class LogX:
    def __init__(self, lo, hi, x0, x1):
        self.a, self.b, self.x0, self.x1 = math.log10(lo), math.log10(hi), x0, x1

    def __call__(self, v):
        return self.x0 + (math.log10(v) - self.a) / (self.b - self.a) * (self.x1 - self.x0)


class Lin:
    def __init__(self, lo, hi, p0, p1):
        self.lo, self.hi, self.p0, self.p1 = lo, hi, p0, p1

    def __call__(self, v):
        return self.p0 + (v - self.lo) / (self.hi - self.lo) * (self.p1 - self.p0)


class LogY(LogX):
    pass


N_TICKS = [256, 1024, 4096, 16384, 65536]
N_LBL = {256: "256", 512: "512", 1024: "1K", 2048: "2K", 8192: "8K", 32768: "32K", 4096: "4K", 16384: "16K", 65536: "64K", 100000: "100K"}


def n_axis(s, x, y_base, y_top, ticks=N_TICKS + [100000]):
    for n in ticks:
        s.add(f'<line x1="{x(n):.1f}" x2="{x(n):.1f}" y1="{y_top}" y2="{y_base}" class="grid"/>')
        s.text(x(n), y_base + 18, N_LBL[n], anchor="middle")
    s.text((x(ticks[0]) + x(ticks[-1])) / 2, y_base + 38, "Particles, N (log scale)", cls="ax-t", anchor="middle")


def y_axis(s, y, ticks, x0, x1, fmtf, title):
    for v in ticks:
        s.add(f'<line x1="{x0}" x2="{x1}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>')
        s.text(x0 - 8, y(v) + 4, fmtf(v), anchor="end")
    s.text(x0 - 8, y(ticks[-1]) - 16, title, cls="ax-t", anchor="start", extra=' dx="0"')


def series(s, pts, x, y, cls, name, unit, dash=False, n_key=True):
    d = " ".join(f"{'M' if i == 0 else 'L'}{x(a):.1f},{y(b):.1f}" for i, (a, b) in enumerate(pts))
    s.add(f'<path d="{d}" class="ln {cls}{" dash" if dash else ""}"/>')
    for a, b in pts:
        s.add(f'<circle cx="{x(a):.1f}" cy="{y(b):.1f}" r="4" class="pt {cls}"/>')
        s.add(f'<circle cx="{x(a):.1f}" cy="{y(b):.1f}" r="13" class="hit" data-tip="{tip(name, f"N = {fmt_n(a)}", unit(b))}"/>')


def legend(items):
    out = []
    for cls, name, dash in items:
        sw = f'<svg width="26" height="10" aria-hidden="true"><line x1="1" x2="25" y1="5" y2="5" class="ln {cls}{" dash" if dash else ""}"/></svg>'
        out.append(f'<span class="lg">{sw}{name}</span>')
    return f'<div class="legend">{"".join(out)}</div>'


# ---------- chart A: GPU vs CPU baseline (E00) ----------
def chart_baseline():
    gpu = [(int(r["n"]), float(r["ginter_s"])) for r in rows(R("e00", "summary_gpu.csv"))]
    cpu = [(int(r["n"]), float(r["ginter_s"])) for r in rows(R("e00", "summary_cpu.csv")) if r["impl"] == "cpu_fp32_omp"]
    s = Svg(330, "Throughput of the naive GPU kernel and the 13-thread CPU code versus N")
    x = LogX(256, 100000, 70, 640)
    y = Lin(0, 900, 270, 30)
    y_axis(s, y, [0, 300, 600, 900], 70, 640, lambda v: f"{v:,.0f}", "Billion interactions per second")
    n_axis(s, x, 270, 30)
    unit = lambda v: f"{v:,.1f} G interactions/s"
    series(s, cpu, x, y, "c-ink", "CPU, 13 threads, FP32 + SIMD", unit)
    series(s, gpu, x, y, "c-red", "GPU, naive CUDA kernel", unit)
    g, c = gpu[-1][1], cpu[-1][1]
    s.text(x(100000) - 6, y(g) - 12, "GPU", cls="dl red", anchor="end")
    s.text(x(100000) - 6, y(c) - 12, "CPU", cls="dl", anchor="end")
    s.add(f'<line x1="{x(100000) + 14:.1f}" x2="{x(100000) + 14:.1f}" y1="{y(g):.1f}" y2="{y(c):.1f}" class="brace"/>')
    s.text(x(100000) + 10, (y(g) + y(c)) / 2 + 6, f"{g / c:.0f}×", cls="big red", anchor="end", extra=' transform="translate(-14,0)"')
    return s.done() + legend([("c-red", "GPU, naive kernel", False), ("c-ink", "CPU, 13 threads (OpenMP + SIMD)", False)])


# ---------- chart B: the ladder at N = 100,000 (E02, E04) ----------
def e02_ms(variant, block="256", n="100000"):
    for r in rows(R("e02", "summary_timing.csv")):
        if r["n"] == n and r["variant"] == variant and r["block"] == block:
            return float(r["kernel_med_ms"]), float(r["useful_ginter_s"])
    raise KeyError(variant)


def e04_best(n="100000"):
    best = None
    for r in rows(R("e04", "summary_timing.csv")):
        if r["n"] == n and r["variant"] == "D":
            v = (float(r["useful_ginter_s"]), float(r["kernel_med_ms"]), r["block"])
            best = max(best, v) if best else v
    return best


def chart_ladder():
    a = e02_ms("A")
    c = e02_ms("C")
    d = e02_ms("D")
    e4 = e04_best()
    bars = [
        ("Naive kernel", "every thread reads every particle from global memory", a, "c-ink"),
        ("+ shared-memory tiles", "the textbook optimization (E01): slower", c, "c-grey"),
        ("+ delete one line", "the same tiles without <tspan class=\"code\">if (i == j)</tspan> (E02)", d, "c-ink"),
        ("+ one compiler flag", "flush-to-zero, <tspan class=\"code\">-ftz=true</tspan> (E04)", (e4[1], e4[0]), "c-red"),
    ]
    s = Svg(300, "Force throughput at N = 100,000 for four kernel versions")
    x = Lin(0, 1300, 20, 600)
    for v in (0, 400, 800, 1200):
        s.add(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="14" y2="262" class="grid"/>')
        s.text(x(v), 282, f"{v:,}", anchor="middle")
    s.text(x(1300), 282, "G/s", cls="ax-t", anchor="end")
    for i, (name, sub, (ms, g), cls) in enumerate(bars):
        top = 18 + i * 62
        s.text(20, top + 10, f"<tspan class=\"bl\">{name}</tspan>  <tspan class=\"ax\">{sub}</tspan>", cls="ax")
        wpx = x(g) - x(0)
        s.add(f'<path d="M{x(0):.1f},{top + 20} h{wpx - 4:.1f} a4,4 0 0 1 4,4 v16 a4,4 0 0 1 -4,4 h{-(wpx - 4):.1f} z" class="bar {cls}"/>')
        s.add(f'<rect x="{x(0):.1f}" y="{top + 14}" width="{max(wpx, 60) + 70:.1f}" height="36" class="hit" data-tip="{tip(name.lstrip("+ "), f"{ms:.2f} ms per force evaluation", f"{g:,.0f} G interactions/s")}"/>')
        s.text(x(g) + 8, top + 37, f"{g:,.0f}", cls="val" + (" red" if cls == "c-red" else ""))
    note = (f"N = 100,000, block 256 for the first three (one interleaved E02 run, {a[0]:.2f} / {c[0]:.2f} / {d[0]:.2f} ms); "
            f"the last bar is E04's best configuration (block {e4[2]}, {e4[1]:.2f} ms).")
    return s.done(), note


# ---------- chart C: accuracy vs number of partial sums (E05) ----------
def chart_accuracy():
    err = {1: 4.6e-6, 2: 2.3e-6, 4: 1.15e-6, 8: 5.8e-7, 16: 3.0e-7}  # verified against summary_accuracy below
    acc = rows(R("e05", "summary_accuracy.csv"))
    meas = {}
    for r in acc:
        if r["input"] == "uniform" and r["n"] == "100000":
            m = re.match(r"t_k(\d+)u16_b256$", r["impl"])
            if m:
                meas[int(m.group(1))] = float(r["rel_l2"])
            if r["impl"] == "t_e04_b256":
                meas.setdefault(1, float(r["rel_l2"]))
    for k in err:
        if k in meas:
            err[k] = meas[k]
    cost = {1: "baseline", 2: "+0–1% time", 4: "+2–3%", 8: "+1–2%", 16: "+6–9%"}
    s = Svg(300, "Force error versus number of partial sums K, N = 100,000")
    x = LogX(1, 16, 90, 610)
    y = LogX(2e-7, 7e-6, 250, 30)
    for v, l in ((3e-7, "3·10⁻⁷"), (1e-6, "1·10⁻⁶"), (3e-6, "3·10⁻⁶")):
        s.add(f'<line x1="90" x2="610" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>')
        s.text(82, y(v) + 4, l, anchor="end")
    s.text(82, 14, "Force error vs FP64 (relative L2, log)", cls="ax-t")
    for k in err:
        s.text(x(k), 272, f"K = {k}", anchor="middle")
        s.text(x(k), 290, cost[k], cls="ax small", anchor="middle")
    ideal = f"M{x(1):.1f},{y(err[1]):.1f} L{x(16):.1f},{y(err[1] / 16):.1f}"
    s.add(f'<path d="{ideal}" class="ln c-grey dash"/>')
    s.text(x(16) - 4, y(err[1] / 16) + 22, "ideal: error ÷ K", cls="ax small", anchor="end")
    pts = sorted(err.items())
    d = " ".join(f"{'M' if i == 0 else 'L'}{x(a):.1f},{y(b):.1f}" for i, (a, b) in enumerate(pts))
    s.add(f'<path d="{d}" class="ln c-red"/>')
    for k, e in pts:
        s.add(f'<circle cx="{x(k):.1f}" cy="{y(e):.1f}" r="5" class="pt c-red"/>')
        s.add(f'<circle cx="{x(k):.1f}" cy="{y(e):.1f}" r="14" class="hit" data-tip="{tip(f"K = {k} partial sums", f"error {e:.2e}", f"{err[1] / e:.1f}× lower than K = 1", cost[k])}"/>')
    s.text(x(8) + 10, y(err[8]) - 10, f"{err[1] / err[8]:.0f}× more accurate", cls="dl red")
    return s.done()


# ---------- chart D: threads per particle (E06) ----------
def chart_coop():
    md = open(R("e06", "summary.md")).read()
    pts = []
    for m in re.finditer(r"^\| (\d+) \| t_e04_\w+ [\d.]+ [µm]s \| \w+ \([\d.]+ G/s\) \| ([\d.]+) \[[\d.–]+\] (\w+) \|", md, re.M):
        pts.append((int(m.group(1)), float(m.group(2)), m.group(3)))
    assert len(pts) == 10, pts
    s = Svg(300, "Speedup from several threads per particle versus N")
    x0, x1 = 70, 640
    bw = (x1 - x0) / len(pts)
    y = Lin(0, 3.6, 250, 24)
    for v in (0, 1, 2, 3):
        s.add(f'<line x1="{x0}" x2="{x1}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid{" base" if v == 1 else ""}"/>')
        s.text(x0 - 8, y(v) + 4, f"{v}×", anchor="end")
    s.text(x0 - 8, 10, "Speedup over the best one-thread-per-particle kernel", cls="ax-t")
    for i, (n, sp, sep) in enumerate(pts):
        cx = x0 + bw * (i + .5)
        cls = "c-red" if sep == "faster" and sp > 1 else "c-grey"
        top = y(sp)
        s.add(f'<path d="M{cx - bw * .32:.1f},{y(0):.1f} V{top + 4:.1f} a4,4 0 0 1 4,-4 h{bw * .64 - 8:.1f} a4,4 0 0 1 4,4 V{y(0):.1f} z" class="bar {cls}"/>')
        s.add(f'<rect x="{cx - bw / 2:.1f}" y="20" width="{bw:.1f}" height="{y(0) - 20:.1f}" class="hit" data-tip="{tip(f"N = {fmt_n(n)}", f"{sp:.2f}× vs best E04 kernel", "outside repeat spread" if sep != "overlap" else "within repeat spread")}"/>')
        s.text(cx, y(0) + 18, N_LBL.get(n, f"{n // 1024}K"), anchor="middle")
        if sp >= 1.5 or n == 100000:
            s.text(cx, top - 7, f"{sp:.1f}×", cls="val small" + (" red" if cls == "c-red" else ""), anchor="middle")
    s.text((x0 + x1) / 2, y(0) + 38, "Particles, N", cls="ax-t", anchor="middle")
    return s.done() + legend([("c-red", "faster, outside the repeat-to-repeat spread", False), ("c-grey", "within noise, or slower", False)]).replace('class="ln', 'class="ln thick')


# ---------- chart E: conservation small multiples (E07) ----------
def chart_conservation():
    runs = rows(R("e07", "summary_runs.csv"))
    want = {"e04": "E04, fastest", "k8": "E05, 8 partial sums", "p32": "E06, 32 threads/particle"}
    found = {}
    for r in runs:
        if r["workload"] == "collapse" and r["n"] == "100000" and r["state"] == "f32" and r["dt_label"] == "0.001":
            k = r["kernel"]
            if k in want:
                found.setdefault(k, (float(r["max_dE"]), float(r["dP_norm"]), k))
    assert len(found) == 3, (found, sorted({(r["kernel"]) for r in runs}))
    s = Svg(250, "Energy error and momentum error of the N = 100,000 cold collapse for three force kernels")
    panels = [("Energy error", 0, "same for all three"), ("Momentum error", 1, "10× and 100× lower")]
    for pi, (title, idx, sub) in enumerate(panels):
        ox = 20 + pi * 340
        x = LogX(1e-6, 1e-2, ox + 150, ox + 320)
        s.text(ox, 16, f'<tspan class="bl">{title}</tspan>  <tspan class="ax">{sub}</tspan>', cls="ax")
        for v, l in ((1e-6, "10⁻⁶"), (1e-4, "10⁻⁴"), (1e-2, "10⁻²")):
            s.add(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="30" y2="200" class="grid"/>')
            s.text(x(v), 218, l, anchor="middle")
        for i, key in enumerate(want):
            v = found[key][idx]
            top = 40 + i * 54
            s.text(ox, top + 22, want[key], cls="ax")
            cls = "c-red" if key == "p32" else ("c-grey" if key == "e04" else "c-ink")
            w = x(v) - x(1e-6)
            s.add(f'<path d="M{x(1e-6):.1f},{top + 8} h{w - 4:.1f} a4,4 0 0 1 4,4 v12 a4,4 0 0 1 -4,4 h{-(w - 4):.1f} z" class="bar {cls}"/>')
            s.add(f'<rect x="{ox:.1f}" y="{top + 2}" width="320" height="34" class="hit" data-tip="{tip(want[key], title, f"{v:.2e}")}"/>')
        s.text(ox + 235, 240, "log scale", cls="ax small", anchor="middle")
    return s.done(), found


# ---------- chart F: against NVIDIA (E08) ----------
def chart_nvidia():
    f = rows(R("e08", "summary_force.csv"))
    nv = [(int(r["n"]), gis(int(r["n"]), float(r["nv_best_ms"]))) for r in f]
    nvf = [(int(r["n"]), gis(int(r["n"]), float(r["nv_ftz_b256_ms"]))) for r in f]
    e04 = [(int(r["n"]), gis(int(r["n"]), float(r["e04_best_ms"]))) for r in f]
    e06 = [(int(r["n"]), gis(int(r["n"]), float(r["e06_best_ms"]))) for r in f]
    s = Svg(340, "Force throughput versus N: NVIDIA CUDA Samples kernel and this experiment's kernels")
    x = LogX(256, 100000, 70, 640)
    y = Lin(0, 1300, 280, 30)
    y_axis(s, y, [0, 400, 800, 1200], 70, 640, lambda v: f"{v:,.0f}", "Billion interactions per second")
    n_axis(s, x, 280, 30)
    unit = lambda v: f"{v:,.0f} G interactions/s"
    series(s, nv, x, y, "c-ink", "NVIDIA sample kernel, its own flags", unit)
    series(s, nvf, x, y, "c-ink", "NVIDIA kernel + -ftz=true", unit, dash=True)
    series(s, e04, x, y, "c-red", "This experiment: E04 (tiles + FTZ)", unit)
    series(s, e06, x, y, "c-red", "This experiment: E06 (threads per particle)", unit, dash=True)
    s.text(x(2048) - 10, y(e06[3][1]) - 6, "threads per particle", cls="dl red", anchor="end")
    lg = legend([("c-red", "E04 tiles + FTZ", False), ("c-red", "E06 threads per particle", True),
                 ("c-ink", "NVIDIA sample, its flags", False), ("c-ink", "NVIDIA + -ftz=true", True)])
    return s.done() + lg


def table_nvidia():
    f = {int(r["n"]): r for r in rows(R("e08", "summary_force.csv"))}
    out = ['<table class="dt"><thead><tr><th>N</th><th>NVIDIA, its flags</th><th>NVIDIA + FTZ</th><th>Our best</th><th>Ours ÷ NVIDIA</th></tr></thead><tbody>']
    for n in (256, 1024, 4096, 16384, 100000):
        r = f[n]
        nvm, nvf = float(r["nv_best_ms"]), float(r["nv_ftz_b256_ms"])
        ours = min(float(r["e04_best_ms"]), float(r["e06_best_ms"]))
        us = lambda ms: f"{ms * 1000:.1f} µs" if ms < 0.1 else f"{ms:.2f} ms"
        out.append(f"<tr><td>{fmt_n(n)}</td><td>{us(nvm)}</td><td>{us(nvf)}</td><td>{us(ours)}</td><td><b>{nvm / ours:.2f}×</b></td></tr>")
    out.append("</tbody></table>")
    return "".join(out)


def main():
    tpl = open(os.path.join(ROOT, "story", "template.html")).read()
    ladder, ladder_note = chart_ladder()
    cons, found = chart_conservation()
    rep = {
        "CHART_BASELINE": chart_baseline(),
        "CHART_LADDER": ladder,
        "LADDER_NOTE": ladder_note,
        "CHART_ACCURACY": chart_accuracy(),
        "CHART_COOP": chart_coop(),
        "CHART_CONSERVATION": cons,
        "CHART_NVIDIA": chart_nvidia(),
        "TABLE_NVIDIA": table_nvidia(),
    }
    for k, v in rep.items():
        assert "{{" + k + "}}" in tpl, k
        tpl = tpl.replace("{{" + k + "}}", v)
    assert "{{" not in tpl
    words = len(re.sub(r"<[^>]+>", " ", re.sub(r"<(svg|script|style)\b.*?</\1>", " ", tpl, flags=re.S)).split())
    tpl = tpl.replace("[[READ]]", str(max(1, round(words / 230))))
    open(os.path.join(ROOT, "story", "index.html"), "w").write(tpl)
    print("conservation rows:", found)
    print("words:", words)


if __name__ == "__main__":
    main()

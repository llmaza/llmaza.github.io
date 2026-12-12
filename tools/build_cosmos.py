"""Generates cuda/cosmos/index.html for llmaza.github.io (static; edit DATA and re-run, or edit the HTML directly)."""
import html, random, sys

OUT = sys.argv[1]

CHAPTERS = [
 ("Building a Universe", "Gravity, numerical integration and parallel algorithms.", "CUDA C++ · Thrust · Nsight Compute", "orbits", [
  ("Simulate the Solar System", "Integrate planetary orbits with Euler, Verlet and leapfrog methods.", "Vectorize independent systems and compare CPU vs GPU launch overhead.", "Energy drift, runtime vs batch size.", "astro"),
  ("Explore the chaotic three-body problem", "Integrate many nearby initial conditions and watch trajectories diverge.", "Batch thousands of trajectories; single vs double precision under chaos.", "Lyapunov growth, precision sensitivity.", "astro"),
  ("Simulate 100,000 gravitational particles", "All-pairs N-body gravity with softening.", "Shared-memory tiling of the O(N²) force kernel.", "Interactions per second, roofline position.", "astro hpc"),
  ("Simulate two colliding galaxies", "Two disk galaxies with dark-matter halos, merging over a billion years.", "Memory-bandwidth limits at scale; initial-condition generation on GPU.", "Energy conservation, throughput vs N.", "astro hpc"),
  ("Scale to millions of stars", "Tree-based gravity for N far beyond all-pairs reach.", "Barnes–Hut tree construction on GPU and multi-GPU decomposition.", "Scaling efficiency, force accuracy vs opening angle.", "astro hpc"),
 ]),
 ("The Quantum World", "Wave mechanics, entanglement and exponential memory growth.", "cuFFT · cuQuantum · NCCL", "waves", [
  ("Reproduce the double-slit experiment", "Propagate a wave packet through two slits and recover the interference pattern.", "FFT-based split-step propagation with cuFFT.", "Norm conservation, runtime vs grid size.", "quantum"),
  ("Simulate quantum tunneling", "Transmission through potential barriers compared with analytic results.", "Stencil kernels and time-step stability.", "Transmission error vs analytic, step size.", "quantum"),
  ("Reproduce entanglement and Bell inequalities", "Sample measurement outcomes and violate the CHSH bound.", "Parallel random-number generation and Monte Carlo sampling.", "CHSH value vs sample count.", "quantum"),
  ("Build a 28-qubit GPU simulator", "A state-vector simulator for 2²⁸ amplitudes.", "Gate kernels limited by memory bandwidth, not arithmetic.", "Gates per second vs qubit count.", "quantum hpc"),
  ("Build a distributed quantum simulator", "Split the state vector across GPUs to pass single-device memory limits.", "Inter-GPU communication with NCCL; when gates cross device boundaries.", "Scaling efficiency, communication share.", "quantum hpc"),
 ]),
 ("Black Holes and Relativity", "Spacetime geometry, adaptive solvers and ray tracing.", "CUDA C++ · adaptive ODE solvers · Nsight", "lens", [
  ("Simulate relativistic time dilation", "Clocks on fast trajectories and in gravitational wells.", "Numerical precision in relativistic kinematics.", "Error vs analytic, float vs double.", "relativity"),
  ("Calculate particle orbits near black holes", "Timelike geodesics in Schwarzschild spacetime, including precession.", "Many adaptive ODE solves in parallel with divergent step sizes.", "Constant-of-motion drift, warp efficiency.", "relativity"),
  ("Render gravitational lensing", "Trace light rays past a black hole and render the lensed sky.", "One null geodesic per pixel: embarrassingly parallel ray tracing.", "Frame time vs resolution.", "relativity"),
  ("Render a rotating Kerr black hole", "Frame dragging and the asymmetric shadow of a spinning hole.", "Register pressure and branch divergence in complex geodesic kernels.", "Occupancy, frame time vs spin.", "relativity hpc"),
  ("Build a real-time relativistic renderer", "An interactive viewer for a black hole and its accretion disk.", "Real-time frame budgets, precomputation and graphics interop.", "Frames per second at target resolution.", "relativity hpc"),
 ]),
 ("Detecting the Invisible", "Real observational data, signal processing and streaming AI.", "GWOSC open data · cuFFT · CUDA streams", "wave", [
  ("Reproduce the first gravitational-wave detection", "Recover GW150914 from public LIGO strain data.", "FFT-based whitening and band-pass filtering of real detector data.", "Recovered signal-to-noise ratio.", "astro"),
  ("Accelerate matched filtering on GPU", "Correlate strain data against a bank of waveform templates.", "Batched FFT correlation across a template bank.", "Templates per second, CPU vs GPU.", "astro hpc"),
  ("Train AI to detect black hole mergers", "A neural detector trained on simulated signals in real noise.", "Data pipelines and mixed-precision training.", "Detection rate at fixed false-alarm rate.", "astro sciml"),
  ("Infer black hole masses from waveforms", "Estimate source parameters from detected signals.", "Batched likelihood evaluation for parameter inference.", "Posterior accuracy, time to posterior.", "astro sciml"),
  ("Build a streaming gravitational-wave detector", "Process strain data as it arrives, with low latency.", "Overlap transfer and compute with CUDA streams.", "End-to-end latency, sustained throughput.", "astro hpc"),
 ]),
 ("AI Discovers Physics", "Scientific machine learning and training systems.", "PyTorch · JAX · NCCL", "network", [
  ("Train a neural network to solve Schrödinger's equation", "Physics-informed networks for bound states.", "Cost of autodiff derivatives inside the loss.", "Energy error vs exact solution.", "quantum sciml"),
  ("Learn quantum ground states with neural networks", "Neural-network wavefunctions with variational Monte Carlo.", "GPU sampling inside the training loop.", "Ground-state energy vs exact diagonalization.", "quantum sciml"),
  ("Let AI rediscover Newton's gravitational law", "Recover the inverse-square law from simulated orbits.", "Parallel evaluation of symbolic-regression candidates.", "Recovered law, robustness to noise.", "astro sciml"),
  ("Train a surrogate for cosmological simulations", "Learn to emulate expensive simulation outputs.", "Training on simulation output: I/O and data loading at scale.", "Surrogate error, speed-up vs simulation.", "astro sciml"),
  ("Scale scientific model training across GPUs", "Data- and model-parallel training of a scientific model.", "Communication scaling across devices.", "Scaling efficiency, time to accuracy.", "sciml hpc"),
 ]),
 ("Towards Fundamental Reality", "Many-body systems, quantum information and advanced HPC.", "cuTENSOR · cuSOLVER · cuQuantum", "tensor", [
  ("Simulate quantum phase transitions", "Locate a critical point in a quantum spin chain.", "Sparse matrix–vector products for exact diagonalization.", "Critical point vs known value, runtime vs size.", "quantum"),
  ("Calculate entanglement entropy", "Entanglement scaling across a phase transition.", "Dense SVD with cuSOLVER.", "Area-law vs volume-law scaling.", "quantum"),
  ("Simulate quantum information scrambling", "How fast local information spreads in a many-body system.", "Time evolution of many-body states at scale.", "Out-of-time-order correlator growth.", "quantum"),
  ("Build a tensor-network quantum simulator", "Matrix product states for systems too large for state vectors.", "Tensor contractions with cuTENSOR and contraction ordering.", "Accuracy vs bond dimension, runtime.", "quantum hpc"),
  ("Explore emergent geometry in a holographic toy model", "Tensor-network toy models linking entanglement and geometry.", "Graph-structured tensor contractions.", "Qualitative reproduction of known toy-model results.", "quantum relativity"),
 ]),
]

TOPICS = [("astro","Astrophysics"),("quantum","Quantum"),("relativity","Relativity"),("sciml","Scientific ML"),("hpc","HPC")]

def motif(kind):
    if kind=="orbits":
        return '<ellipse cx="40" cy="40" rx="36" ry="14"/><ellipse cx="40" cy="40" rx="24" ry="9" transform="rotate(-18 40 40)"/><circle cx="40" cy="40" r="4" class="f"/><circle cx="74" cy="38" r="2" class="f"/>'
    if kind=="waves":
        return '<path d="M4 40 Q14 20 24 40 T44 40 T64 40 T84 40"/><path d="M4 40 Q14 28 24 40 T44 40 T64 40 T84 40" opacity=".5"/><circle cx="40" cy="40" r="22" opacity=".35"/>'
    if kind=="lens":
        return '<circle cx="40" cy="40" r="12" class="f" style="fill:#05070d"/><circle cx="40" cy="40" r="17"/><ellipse cx="40" cy="40" rx="36" ry="7"/><circle cx="40" cy="40" r="28" opacity=".35"/>'
    if kind=="wave":
        return '<path d="M2 40 H18 Q22 40 24 36 T28 40 T32 32 T36 48 T40 24 T44 56 T48 30 T52 44 T56 40 H78"/>'
    if kind=="network":
        pts=[(12,20),(12,40),(12,60),(40,28),(40,52),(68,40)]
        lines=''.join(f'<path d="M{a[0]} {a[1]} L{b[0]} {b[1]}" opacity=".5"/>' for a in pts[:3] for b in pts[3:5])+''.join(f'<path d="M{a[0]} {a[1]} L68 40" opacity=".5"/>' for a in pts[3:5])
        return lines+''.join(f'<circle cx="{x}" cy="{y}" r="3.5" class="f"/>' for x,y in pts)
    if kind=="tensor":
        return '<path d="M8 60 L24 44 L40 60 L56 44 L72 60 M24 44 L32 28 L48 28 L56 44 M32 28 L40 14 L48 28"/>'+''.join(f'<rect x="{x-4}" y="{y-4}" width="8" height="8" class="f"/>' for x,y in [(24,44),(56,44),(32,28),(48,28),(40,14)])

TOPIC_NAME = dict([("astro","Astrophysics"),("quantum","Quantum"),("relativity","Relativity"),("sciml","Scientific ML"),("hpc","HPC")])
LOCK = '<svg class="lock" viewBox="0 0 24 24" aria-label="not yet available"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>'
PM = "".join(f'<li><span>{x}</span>{LOCK}</li>' for x in ["Technical article","Source code","Raw benchmark data"])
INFO = '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8v.01"/></svg>'
CHEV = '<svg class="chev" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 15l6-6 6 6"/></svg>'


# ---------------------------------------------------------------------------
# Experiments that have started. Keys are experiment numbers (1-30).
# status: "in-progress" | "published"; paths are relative to cuda/cosmos/.
# An entry with "story" gets a dark image tile on the board and a feature banner.
STATUS = {
    3: {"status": "in-progress", "label": "Measured · E00–E08", "dir": "experiments/03-nbody",
        "story": "experiments/03-nbody/story/", "story_title": "100,000 Bodies",
        "image": "experiments/03-nbody/assets/story/collapse_t01.20_dark.png",
        "blurb": "The optimization that made it slower, the one line that hid a 1.33× speedup, and an honest race against NVIDIA’s own code."},
}

METHOD = ["Mathematical foundations", "Reference implementation", "Optimized implementation", "Benchmark methodology",
          "Accuracy validation", "Raw measurements", "Reproducibility notes"]
HARDWARE = [("RTX PRO 4500", "Blackwell · 32 GB", "In use"), ("H200", "Hopper · 141 GB", "In use"),
            ("B200", "Blackwell", "Planned"), ("Multi-node", "Distributed", "Planned")]
GH = "https://github.com/llmaza/llmaza.github.io/tree/main/cuda/cosmos/"
E = html.escape

board, details, n = [], [], 0
for ci, (title, desc, tools, kind, exps) in enumerate(CHAPTERS, 1):
    board.append(f'<div class="ch"><b>{ci:02d}</b><h3>{E(title)}</h3><p>{E(desc)}</p><p class="tools">{E(tools)}</p></div>')
    for (t, d, lesson, measures, topics) in exps:
        n += 1
        st = STATUS.get(n)
        tp = " · ".join(TOPIC_NAME[x] for x in topics.split())
        if st and st.get("story"):
            board.append(f'<a class="tile live" href="{st["story"]}"><img src="{st["image"]}" alt="" loading="lazy">'
                         f'<span class="in"><span class="badge">Story</span><span><span class="n">{n:02d} · Measured</span>'
                         f'<span class="t">{E(st["story_title"])}</span><span class="go">Read →</span></span></span></a>')
        else:
            label = st["label"] if st else "Planned"
            board.append(f'<button type="button" class="tile{" prog" if st else ""}" data-i="{n}"><span class="n">{n:02d}</span>'
                         f'<span class="t">{E(t)}</span><span class="tp">{E(tp)}</span></button>')
            links = ""
            if st:
                links = (f'<p class="dl"><a href="{st["dir"]}/">Lab notes</a> · <a href="{GH}{st["dir"]}">Source and raw data</a></p>')
            details.append(f'<template id="x{n}"><p class="dk">Chapter {ci:02d} · Experiment {n:02d} · {E(label)}</p><h2>{E(t)}</h2>'
                           f'<p>{E(d)}</p><dl><dt>GPU lesson</dt><dd>{E(lesson)}</dd><dt>Measures</dt><dd>{E(measures)}</dd>'
                           f'<dt>Topics</dt><dd>{E(tp)}</dd></dl>{links}</template>')

live = [(k, v) for k, v in sorted(STATUS.items()) if v.get("story")]
measured = len(STATUS)
feature = ""
if live:
    k, v = live[-1]
    feature = (f'<a class="feat" href="{v["story"]}"><img src="{v["image"]}" alt="Simulation snapshot from experiment {k:02d}">'
               f'<span class="ft"><span class="k">New story · Experiment {k:02d}</span><span class="h">{E(v["story_title"])}</span>'
               f'<span class="p">{E(v["blurb"])}</span></span><span class="go">Read the story →</span></a>')

CSS = """
:root{--bg:#F7F5F0;--ink:#121212;--ink2:#444;--muted:#7E7B73;--hair:#DEDAD0;--dash:#B9B4A8;--tile:#fff;--acc:#4E8A00;--accd:#76B900;
--display:"Archivo",Arial,sans-serif;--mono:"JetBrains Mono",ui-monospace,monospace;--serif:"Source Serif 4",Georgia,serif;color-scheme:light}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#121110;--ink:#EDE6D6;--ink2:#C9C1B1;--muted:#958D80;--hair:#2C2925;--dash:#4A463F;--tile:#1A1916;--acc:#76B900;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#121110;--ink:#EDE6D6;--ink2:#C9C1B1;--muted:#958D80;--hair:#2C2925;--dash:#4A463F;--tile:#1A1916;--acc:#76B900;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:400 16px/1.55 var(--display);-webkit-font-smoothing:antialiased}
a{color:inherit}.w{max-width:1240px;margin:0 auto;padding:0 1.5rem}
.skip{position:absolute;left:-9999px}.skip:focus{left:1rem;top:1rem;background:var(--ink);color:var(--bg);padding:.4rem .7rem;z-index:9}
.top{display:flex;gap:1rem;align-items:center;padding:1rem 0;font:600 .74rem var(--display);letter-spacing:.12em;text-transform:uppercase}
.top a{text-decoration:none}.top .c{color:var(--muted)}.top .c a:hover,.top>a:hover{color:var(--acc)}.sp{flex:1}
.tt{display:inline-grid;place-items:center;width:32px;height:32px;padding:0;background:none;border:1px solid var(--hair);border-radius:50%;color:var(--ink2);cursor:pointer}
.tt:hover{color:var(--acc);border-color:currentColor}.tt svg{width:15px;height:15px}.tt .sun{display:none}.tt[aria-pressed="true"] .sun{display:block}.tt[aria-pressed="true"] .moon{display:none}
.hero{display:grid;grid-template-columns:1.4fr 1fr;gap:3rem;align-items:end;padding:3rem 0 2.5rem;border-bottom:3px solid var(--ink)}
h1{font:900 clamp(3.4rem,9vw,7.6rem)/.86 var(--display);letter-spacing:-.05em;margin:0}h1 i{font-style:normal;color:var(--acc)}
.hero p{font:400 1.15rem/1.5 var(--serif);color:var(--ink2);margin:0 0 1.2rem}
.cd{display:inline-block;width:.72em;height:.72em;margin-left:.06em;vertical-align:baseline}.cd svg{display:block;width:100%;height:100%}
.counter{display:flex;align-items:baseline;gap:.8rem}.counter b{font:900 4.4rem/1 var(--display);letter-spacing:-.04em}
.counter span{font:600 .8rem/1.3 var(--display);text-transform:uppercase;letter-spacing:.1em;color:var(--muted)}
.feat{display:grid;grid-template-columns:auto 1fr auto;gap:2rem;align-items:center;margin:2rem 0 0;padding:1.2rem;background:#0C0B0A;border:1px solid var(--hair);color:#F1EBDD;text-decoration:none;transition:transform .12s}
.feat:hover{transform:translateY(-2px)}.feat img{width:150px;height:150px;object-fit:cover;display:block}.ft{display:block}
.feat .k{display:block;font:700 .72rem var(--display);letter-spacing:.14em;text-transform:uppercase;color:var(--accd)}
.feat .h{display:block;font:900 clamp(2rem,4vw,3.2rem)/.95 var(--display);letter-spacing:-.04em;margin:.4rem 0}
.feat .p{display:block;color:#CFC7B6;font:400 1rem/1.5 var(--serif)}
.feat .go{background:var(--accd);color:#0C0B0A;font:800 1rem var(--display);padding:.9rem 1.3rem;white-space:nowrap}
.legend{display:flex;flex-wrap:wrap;gap:.6rem 1.4rem;margin:1.8rem 0 1rem;font:500 .82rem var(--display);color:var(--ink2)}
.legend i{display:inline-block;width:12px;height:12px;margin-right:.4rem;vertical-align:-1px}
.legend .l1{background:var(--accd)}.legend .l2{border:1.5px dashed var(--dash)}.legend .hint{color:var(--muted)}
.board{display:grid;grid-template-columns:200px repeat(5,minmax(0,1fr));gap:8px}
.ch{padding:.9rem .8rem .9rem 0;border-top:3px solid var(--ink)}
.ch b{display:block;font:900 1.6rem/1 var(--display);color:var(--acc)}.ch h3{font:800 1.02rem/1.15 var(--display);margin:.4rem 0 .3rem}
.ch p{margin:0;font-size:.78rem;color:var(--muted);line-height:1.35}.ch .tools{font:400 .68rem/1.4 var(--mono);margin-top:.5rem}
.tile{position:relative;display:flex;flex-direction:column;justify-content:space-between;gap:.5rem;min-height:170px;padding:.8rem;text-align:left;font:inherit;color:inherit;
background:transparent;border:1.5px dashed var(--dash);cursor:pointer;text-decoration:none;transition:transform .12s,box-shadow .12s,border-color .12s}
.tile .n{font:500 .75rem var(--mono);color:var(--muted)}.tile .t{font:700 .98rem/1.2 var(--display);color:var(--ink2)}
.tile .tp{font:500 .66rem/1.3 var(--display);letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.tile:hover,.tile:focus-visible{border-style:solid;border-color:var(--ink);background:var(--tile);outline:none}
.tile:focus-visible{box-shadow:0 0 0 3px var(--acc)}
.tile.live{border:0;background:#0C0B0A;color:#F1EBDD;padding:0;overflow:hidden}
.tile.live img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
.tile.live .in{position:relative;display:flex;flex-direction:column;justify-content:space-between;height:100%;padding:.9rem;background:linear-gradient(180deg,rgba(12,11,10,.05),rgba(12,11,10,.85))}
.tile.live .badge{align-self:flex-start;background:var(--accd);color:#0C0B0A;font:800 .62rem var(--display);letter-spacing:.1em;text-transform:uppercase;padding:.25rem .5rem}
.tile.live .n{display:block;color:var(--accd)}.tile.live .t{display:block;font:900 1.25rem/1 var(--display);color:#F1EBDD;margin-top:.3rem}
.tile.live .go{display:block;margin-top:.5rem;font:800 .9rem var(--display);color:var(--accd)}
.tile.live:hover{transform:translateY(-2px);box-shadow:0 6px 0 var(--ink)}
.strip{display:grid;grid-template-columns:1fr 1fr;gap:3rem;margin-top:5rem;padding-top:1.4rem;border-top:3px solid var(--ink)}
.strip h2{font:900 2rem/1 var(--display);letter-spacing:-.03em;margin:0 0 1rem}
.chips{display:flex;flex-wrap:wrap;gap:8px}.chips span{border:1.5px solid var(--ink);padding:.45rem .7rem;font:600 .88rem var(--display)}
.chips b{color:var(--acc);margin-right:.35rem;font:500 .78rem var(--mono)}
.hw div{display:flex;justify-content:space-between;gap:1rem;padding:.7rem 0;border-bottom:1px solid var(--hair)}
.hw span{color:var(--muted)}.hw span b{color:var(--ink)}.hw em{font:700 .72rem var(--display);font-style:normal;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}.hw .on em{color:var(--acc)}
.foot{margin:5rem 0 0;padding:1rem 0 3rem;border-top:3px solid var(--ink);display:flex;flex-wrap:wrap;gap:1rem;justify-content:space-between;font:800 .78rem var(--display);letter-spacing:.08em;text-transform:uppercase}
.foot a{text-decoration:none}.foot a:hover{color:var(--acc)}
dialog{max-width:560px;width:calc(100% - 2rem);border:3px solid var(--ink);background:var(--bg);color:var(--ink);padding:1.6rem 1.6rem 1.3rem}
dialog::backdrop{background:rgba(10,10,10,.55)}
dialog .dk{font:700 .72rem var(--display);letter-spacing:.12em;text-transform:uppercase;color:var(--acc);margin:0}
dialog h2{font:900 1.9rem/1 var(--display);letter-spacing:-.03em;margin:.5rem 0 .7rem}dialog p{margin:.4rem 0;color:var(--ink2);font:400 1.05rem/1.5 var(--serif)}
dialog dl{display:grid;grid-template-columns:auto 1fr;gap:.4rem 1rem;margin:1rem 0 0;padding-top:1rem;border-top:1px solid var(--hair);font-size:.92rem}
dialog dt{font-weight:700}dialog dd{margin:0;color:var(--ink2)}dialog .dl a{color:var(--acc);font-weight:700}
dialog .x{float:right;margin:-.6rem -.6rem 0 0;width:40px;height:40px;border:0;background:none;color:var(--ink);font-size:1.6rem;cursor:pointer}
@media(max-width:900px){.hero,.strip,.feat{grid-template-columns:1fr}.feat img{width:100%;height:220px}
.board{grid-template-columns:repeat(2,minmax(0,1fr))}.ch{grid-column:1/-1}.tile{min-height:140px}}
@media(prefers-reduced-motion:reduce){.tile,.feat{transition:none}}
"""

PAGE = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<!-- Generated by tools/build_cosmos.py. Edit the generator, not this file. -->
<title>CUDA &amp; Cosmos · Azamat Ryskulbekov</title>
<meta name="description" content="CUDA &amp; Cosmos: an independent research program on astrophysics, quantum simulation, relativity and GPU performance engineering. Thirty experiments in six chapters, each built on a tested reference, a strong baseline and raw data.">
<meta name="robots" content="noindex">
<link rel="canonical" href="https://llmaza.github.io/cuda/cosmos/">
<meta property="og:type" content="website">
<meta property="og:title" content="CUDA &amp; Cosmos · Computing the universe">
<meta property="og:description" content="Thirty GPU experiments that compute the universe, from planetary orbits to holographic toy models.">
<meta property="og:url" content="https://llmaza.github.io/cuda/cosmos/">
<meta name="theme-color" content="#F7F5F0">
<link rel="icon" href="../../favicon.svg" type="image/svg+xml">
<script>try {{ var t = localStorage.getItem("theme"); if (t === "dark" || t === "light") document.documentElement.dataset.theme = t; }} catch (e) {{}}</script>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;700;800;900&family=Source+Serif+4:opsz,wght@8..60,400&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<a class="skip" href="#board">Skip to the experiments</a>
<div class="w">
<header class="top"><a href="../../">Azamat Ryskulbekov</a><span class="c">/ <a href="../">CUDA</a> / Cosmos</span><span class="sp"></span>
<a href="https://github.com/llmaza">GitHub</a>
<button class="tt" type="button" aria-label="Dark theme" aria-pressed="false" title="Toggle dark theme"><svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/></svg><svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg></button></header>

<section class="hero"><h1>CUDA <span class="cd" role="img" aria-label="and"><svg viewBox="0 0 100 100" aria-hidden="true"><circle cx="50" cy="50" r="45" fill="none" stroke="currentColor" stroke-width="6"/><circle cx="50" cy="50" r="28" fill="none" stroke="currentColor" stroke-width="6"/><circle cx="50" cy="50" r="8" fill="currentColor"/></svg></span><br><i>Cosmos</i></h1>
<div><p>Thirty experiments that compute the universe, from planetary orbits to holographic toy models, each built on a tested reference, a strong baseline and raw data.</p>
<div class="counter"><b>{measured:02d}/{n}</b><span>experiments<br>measured</span></div></div></section>

{feature}

<div class="legend"><span><i class="l1"></i>Measured, story published</span><span><i class="l2"></i>Planned</span><span class="hint">Tap a tile for details</span></div>
<div class="board" id="board">
{chr(10).join(board)}
</div>

<section class="strip"><div><h2>Every result ships with</h2><div class="chips">{"".join(f"<span><b>{i:02d}</b>{E(m)}</span>" for i, m in enumerate(METHOD, 1))}</div></div>
<div class="hw"><h2>Hardware</h2>{"".join(f'<div class="{"on" if s == "In use" else ""}"><span><b>{E(a)}</b> · {E(b)}</span><em>{s}</em></div>' for a, b, s in HARDWARE)}</div></section>

<footer class="foot"><a href="../">← CUDA programs</a><span>Accelerating intelligence. Computing the universe.</span><a href="../inference/">CUDA &amp; Inference →</a></footer>
</div>

<dialog id="dlg" aria-labelledby="dlg-h"><button class="x" type="button" aria-label="Close">×</button><div id="dlg-b"></div></dialog>
{chr(10).join(details)}
<script>
(function () {{
  var root = document.documentElement, btn = document.querySelector(".tt"), mq = matchMedia("(prefers-color-scheme: dark)");
  function isDark() {{ return root.dataset.theme ? root.dataset.theme === "dark" : mq.matches; }}
  function sync() {{ btn.setAttribute("aria-pressed", String(isDark())); }}
  btn.addEventListener("click", function () {{ root.dataset.theme = isDark() ? "light" : "dark"; try {{ localStorage.setItem("theme", root.dataset.theme); }} catch (e) {{}} sync(); }});
  if (mq.addEventListener) mq.addEventListener("change", sync); sync();

  var dlg = document.getElementById("dlg"), body = document.getElementById("dlg-b");
  document.querySelectorAll("button.tile").forEach(function (b) {{
    b.addEventListener("click", function () {{
      var t = document.getElementById("x" + b.dataset.i); if (!t || !dlg.showModal) return;
      body.replaceChildren(t.content.cloneNode(true));
      var h = body.querySelector("h2"); if (h) h.id = "dlg-h";
      dlg.showModal();
    }});
  }});
  dlg.querySelector(".x").addEventListener("click", function () {{ dlg.close(); }});
  dlg.addEventListener("click", function (e) {{ if (e.target === dlg) dlg.close(); }});
}})();
</script>
</body>
</html>
'''
open(OUT, "w").write(PAGE)
print("experiments:", n)

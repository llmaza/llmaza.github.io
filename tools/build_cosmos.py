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

# Experiments that have started. Keys are experiment numbers (1-30).
# status: "in-progress" | "published"; dir is relative to cuda/cosmos/.
STATUS = {
    3: {"status": "in-progress", "label": "Measured · E00–E08", "dir": "experiments/03-nbody", "story": "experiments/03-nbody/story/"},
}

chap_html=[]
n=0
for ci,(title,desc,tools,kind,exps) in enumerate(CHAPTERS,1):
    rows=[]
    for (t,d,lesson,measures,topics) in exps:
        n+=1
        st = STATUS.get(n)
        status_key, status_label = (st["status"], st["label"]) if st else ("planned", "Planned")
        if st:
            gh = "https://github.com/llmaza/llmaza.github.io/blob/main/cuda/cosmos/" + st["dir"]
            story = (f'<p class="exp-read"><a class="btn primary" href="{st["story"]}">Read the story →</a>'
                     f'<a class="btn" href="{st["dir"]}/">Lab notes</a></p>') if st.get("story") else ""
            materials = (story + f'<p class="pm-h">Publication materials</p><ul class="pm">'
                         + (f'<li><a href="{st["story"]}">Illustrated story</a><span class="pm-s">Published</span></li>' if st.get("story") else "")
                         + f'<li><a href="{st["dir"]}/">Lab notes (technical article)</a><span class="pm-s">{st["label"]}</span></li>'
                         f'<li><a href="{gh}/EXPERIMENT.md">Research notebook</a><span class="pm-s">13 sections</span></li>'
                         f'<li><a href="{gh.replace("/blob/", "/tree/")}/src">Source code</a><span class="pm-s">CUDA + FP64 reference</span></li>'
                         f'<li><a href="{gh.replace("/blob/", "/tree/")}/results">Raw benchmark data</a><span class="pm-s">E00–E08</span></li></ul>')
        else:
            materials = f'<p class="pm-h">Planned publication materials</p>\n            <ul class="pm">{PM}</ul>'
        rows.append(f'''      <li class="exp" data-status="{status_key}" data-topics="{topics}">
        <details>
          <summary><span class="num">{n:02d}</span><span class="exp-main"><span class="exp-title">{html.escape(t)}</span><span class="exp-status">{status_label}</span></span>{INFO}</summary>
          <div class="exp-body">
            <p class="eyebrow">Chapter {ci:02d} / Experiment {n:02d}</p>
            <p>{html.escape(d)}</p>
            <dl><dt>GPU lesson</dt><dd>{html.escape(lesson)}</dd><dt>Measures</dt><dd>{html.escape(measures)}</dd></dl>
            <p class="chips">{"".join(f'<span>{TOPIC_NAME[t]}</span>' for t in topics.split())}</p>
            {materials}
          </div>
        </details>
      </li>''')
    chap_html.append(f'''  <details class="chapter c{ci}"{" open" if ci == 1 else ""}>
    <summary class="ch-head">
      <span class="ch-label">Chapter {ci:02d}</span>
      <span class="ch-count">0/{len(exps)} {CHEV}</span>
      <span class="ch-title">{html.escape(title)}</span>
      <span class="ch-desc">{html.escape(desc)}</span>
      <span class="ch-tools">{html.escape(tools)}</span>
      <svg class="motif" viewBox="0 0 80 80" aria-hidden="true">{motif(kind)}</svg>
    </summary>
    <ol class="exps">
{chr(10).join(rows)}
    </ol>
  </details>''')

# starfield (deterministic)
rnd=random.Random(7)
stars=''.join(f'<circle cx="{rnd.uniform(0,1200):.0f}" cy="{rnd.uniform(0,440):.0f}" r="{rnd.choice([0.6,0.8,1,1.2,1.6]):.1f}" opacity="{rnd.uniform(.25,.9):.2f}"/>' for _ in range(170))
grid=''.join(f'<path d="M{x} 0V440"/>' for x in range(0,1201,60))+''.join(f'<path d="M0 {y}H1200"/>' for y in range(20,441,60))

CHIP = '<svg class="chip" viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/></svg>'
HERO=f'''<svg class="hero-art" viewBox="0 0 1200 440" role="img" aria-label="Illustration: a black hole with a glowing accretion disk and lensed light ring, surrounded by orbit lines and stars.">
  <defs>
    <radialGradient id="glow" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#5B6CFF" stop-opacity=".35"/><stop offset=".55" stop-color="#8A5CFF" stop-opacity=".10"/><stop offset="1" stop-color="#0B0F19" stop-opacity="0"/></radialGradient>
    <linearGradient id="disk" x1="0" x2="1"><stop offset="0" stop-color="#8A5CFF" stop-opacity="0"/><stop offset=".25" stop-color="#8A5CFF"/><stop offset=".5" stop-color="#E8ECF8"/><stop offset=".75" stop-color="#7FD6FF"/><stop offset="1" stop-color="#7FD6FF" stop-opacity="0"/></linearGradient>
    <linearGradient id="ring" x1="0" x2="1" y1="0" y2="1"><stop offset="0" stop-color="#7FD6FF"/><stop offset=".5" stop-color="#E8ECF8"/><stop offset="1" stop-color="#8A5CFF"/></linearGradient>
    <filter id="blur" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="6"/></filter>
    <filter id="soft" x="-20%" y="-50%" width="140%" height="200%"><feGaussianBlur stdDeviation="2"/></filter>
  </defs>
  <g class="grid">{grid}</g>
  <g class="stars">{stars}</g>
  <ellipse cx="600" cy="220" rx="420" ry="210" fill="url(#glow)"/>
  <g class="orbits">
    <ellipse cx="600" cy="220" rx="560" ry="120" transform="rotate(-8 600 220)"/>
    <ellipse cx="600" cy="220" rx="470" ry="150" transform="rotate(6 600 220)"/>
    <ellipse cx="600" cy="220" rx="340" ry="190" transform="rotate(-20 600 220)" opacity=".6"/>
    <circle cx="160" cy="268" r="3.5" class="body"/><circle cx="1040" cy="150" r="2.5" class="body"/><circle cx="330" cy="70" r="2" class="body"/>
  </g>
  <!-- lensed light: back half of the disk bent over the hole -->
  <path d="M488 214 C 500 120, 700 120, 712 214" fill="none" stroke="url(#ring)" stroke-width="7" filter="url(#soft)" opacity=".9"/>
  <ellipse cx="600" cy="232" rx="250" ry="30" fill="none" stroke="url(#disk)" stroke-width="14" filter="url(#blur)" opacity=".7"/>
  <circle cx="600" cy="220" r="78" fill="none" stroke="url(#ring)" stroke-width="3" filter="url(#soft)" opacity=".9"/>
  <circle cx="600" cy="220" r="70" fill="#03050a"/>
  <!-- front of the disk passes in front of the hole -->
  <path d="M350 232 C 420 268, 780 268, 850 232" fill="none" stroke="url(#disk)" stroke-width="9" filter="url(#soft)"/>
  <path d="M370 232 C 440 260, 760 260, 830 232" fill="none" stroke="#E8ECF8" stroke-width="1.5" opacity=".7"/>
  <text x="36" y="420" class="mono">GRAVITY / QUANTUM / SPACETIME</text>
</svg>'''

filters_status=''.join(f'<button type="button" data-filter="status" data-value="{v}" aria-pressed="{"true" if v=="all" else "false"}">{l}</button>' for v,l in [("all","All"),("published","Published"),("in-progress","In progress"),("planned","Planned")])
filters_topic=''.join(f'<button type="button" data-filter="topic" data-value="{v}" aria-pressed="false">{l}</button>' for v,l in TOPICS)
chapter_bars=''.join(f'<li><span>Ch {i:02d}</span><span class="mini"><span style="width:0%"></span></span><span>0/5</span></li>' for i in range(1,7))

PAGE=f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CUDA &amp; Cosmos · Azamat Ryskulbekov</title>
<meta name="description" content="CUDA &amp; Cosmos: an independent research program on astrophysics, quantum simulation, relativity and GPU performance engineering. 30 planned experiments in six chapters.">
<meta name="robots" content="noindex">
<link rel="canonical" href="https://llmaza.github.io/cuda/cosmos/">
<meta property="og:type" content="website">
<meta property="og:title" content="CUDA &amp; Cosmos · Computing the universe">
<meta property="og:description" content="An independent research program on astrophysics, quantum simulation, relativity and GPU performance engineering.">
<meta property="og:url" content="https://llmaza.github.io/cuda/cosmos/">
<meta name="theme-color" content="#0B0F19">
<link rel="icon" href="../../favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="cosmos.css?v=3">
</head>
<body>
<a class="skip" href="#roadmap">Skip to roadmap</a>
<div class="page">

<header class="top">
  <a class="owner" href="../../">Azamat Ryskulbekov</a>
  <p class="crumb"><a href="../../#research">Independent Research</a> / <a href="../">CUDA</a> / Cosmos</p>
</header>

<section class="hero">
  <p class="kicker"><span class="dot"></span>Independent research program — 2027</p>
  <h1><span>CUDA &amp;</span><span class="accent">COSMOS</span></h1>
  {HERO}
  <a class="feature" href="experiments/03-nbody/story/"><span class="feature-k">New · Experiment 03</span><span class="feature-t">100,000 Bodies: a gravity simulation on the GPU</span><span class="feature-s">The optimization that made it slower, the one line that hid a 1.33× speedup, and an honest race against NVIDIA&rsquo;s own code.</span><span class="feature-go">Read the story →</span></a>
  <p class="mission">Computing the universe through astrophysics, quantum simulation and GPU performance engineering.</p>
  <p class="topics">Astrophysics · Quantum Physics · Relativity · Scientific Computing</p>
  <p class="actions">
    <a class="btn primary" href="#roadmap">Explore roadmap</a>
    <a class="btn" href="https://github.com/llmaza"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 19c-4.3 1.4-4.3-2.5-6-3m12 5v-3.5c0-1 .1-1.4-.5-2 2.8-.3 5.5-1.4 5.5-6a4.6 4.6 0 0 0-1.3-3.2 4.2 4.2 0 0 0-.1-3.2s-1.1-.3-3.5 1.3a12.3 12.3 0 0 0-6.2 0C6.5 2.8 5.4 3.1 5.4 3.1a4.2 4.2 0 0 0-.1 3.2A4.6 4.6 0 0 0 4 9.5c0 4.6 2.7 5.7 5.5 6-.6.6-.6 1.2-.5 2V21"/></svg>GitHub</a>
    <button class="btn" type="button" id="share"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><path d="M8.6 13.5l6.8 4M15.4 6.5l-6.8 4"/></svg><span>Share</span></button>
  </p>
</section>

<section class="progress" aria-labelledby="prog-h">
  <ul class="counters">
    <li><b>30</b><span>Experiments</span></li>
    <li><b>06</b><span>Chapters</span></li>
    <li><b>00</b><span>Published</span></li>
  </ul>
  <div class="prog-row"><h2 id="prog-h">Research progress</h2><span class="prog-n">0 / 30</span></div>
  <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="30" aria-valuenow="0" aria-label="Experiments published"><span style="width:0%"></span></div>
  <ul class="chapter-bars">{chapter_bars}</ul>
</section>

<section id="roadmap" class="index" aria-labelledby="idx-h">
  <h2 id="idx-h">Research index</h2>
  <div class="filters" role="group" aria-label="Filter by status">{filters_status}</div>
  <div class="filters topic" role="group" aria-label="Filter by topic">{filters_topic}</div>
  <p class="empty" hidden>No experiments match this filter yet. Results will appear here as studies are published.</p>
{chr(10).join(chap_html)}
</section>

<section class="philosophy" aria-labelledby="ph-h">
  <h2 id="ph-h">Research philosophy</h2>
  <p class="lead">Every result begins with a tested CPU reference, a strong baseline and a profiler trace.</p>
  <div class="ph-grid">
    <ul>
      <li>Mathematical foundations</li>
      <li>Reference implementation</li>
      <li>Optimized implementation</li>
      <li>Benchmark methodology</li>
    </ul>
    <ul>
      <li>Accuracy validation</li>
      <li>Raw measurements</li>
      <li>Reproducibility notes</li>
    </ul>
  </div>
  <p class="sign">Independent research. Openly published. Experiment 03 has measured results (E00–E08) and a published story; its completion gate is still open.</p>
</section>

<section class="hardware" aria-labelledby="hw-h">
  <h2 id="hw-h">Hardware laboratory</h2>
  <ul class="hw">
    <li>{CHIP}<b>RTX PRO 4500</b><span>Blackwell · 32 GB</span></li>
    <li>{CHIP}<b>H200</b><span>Hopper · 141 GB</span></li>
    <li>{CHIP}<b>B200</b><span>Blackwell · planned</span></li>
    <li>{CHIP}<b>Multi-node</b><span>Distributed · planned</span></li>
  </ul>
</section>

<footer class="foot">
  <p>Independent research. Not affiliated with NVIDIA.</p>
  <p>Built for curiosity. Measured in precision.</p>
  <p class="foot-links"><a href="../">← CUDA programs</a><span>Accelerating intelligence. Computing the universe.</span><a href="../inference/">CUDA &amp; Inference →</a></p>
</footer>
<button class="scroll-down" type="button" aria-label="Scroll down"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M6 13l6 6 6-6"/></svg></button>
</div>

<script>
(function () {{
  // filters: one status + optional topics (any match)
  var state = {{ status: "all", topics: [] }};
  var btns = document.querySelectorAll(".filters button");
  var exps = document.querySelectorAll(".exp");
  var chapters = document.querySelectorAll(".chapter");
  var empty = document.querySelector(".empty");
  function apply() {{
    var shown = 0;
    exps.forEach(function (e) {{
      var okS = state.status === "all" || e.dataset.status === state.status;
      var t = e.dataset.topics.split(" ");
      var okT = !state.topics.length || state.topics.some(function (x) {{ return t.indexOf(x) > -1; }});
      e.hidden = !(okS && okT);
      if (!e.hidden) shown++;
    }});
    chapters.forEach(function (c) {{ c.hidden = !c.querySelector(".exp:not([hidden])"); }});
    empty.hidden = shown > 0;
  }}
  btns.forEach(function (b) {{
    b.addEventListener("click", function () {{
      if (b.dataset.filter === "status") {{
        state.status = b.dataset.value;
        document.querySelectorAll('[data-filter="status"]').forEach(function (x) {{ x.setAttribute("aria-pressed", String(x === b)); }});
      }} else {{
        var on = b.getAttribute("aria-pressed") !== "true";
        b.setAttribute("aria-pressed", String(on));
        state.topics = on ? state.topics.concat(b.dataset.value) : state.topics.filter(function (x) {{ return x !== b.dataset.value; }});
      }}
      apply();
    }});
  }});
  // scroll-down button: one screen at a time, hidden near the end of the page
  var sd = document.querySelector(".scroll-down");
  sd.addEventListener("click", function () {{ window.scrollBy({{ top: window.innerHeight * 0.8, behavior: "smooth" }}); }});
  function sdSync() {{ sd.hidden = window.innerHeight + window.scrollY > document.body.scrollHeight - 160; }}
  window.addEventListener("scroll", sdSync, {{ passive: true }}); sdSync();
  // share: native share sheet where available, otherwise copy the link
  var share = document.getElementById("share");
  share.addEventListener("click", function () {{
    var data = {{ title: document.title, url: location.href }};
    if (navigator.share) {{ navigator.share(data).catch(function () {{}}); return; }}
    if (navigator.clipboard) navigator.clipboard.writeText(location.href).then(function () {{
      var s = share.querySelector("span"); s.textContent = "Link copied"; setTimeout(function () {{ s.textContent = "Share"; }}, 1800);
    }});
  }});
}})();
</script>
</body>
</html>
'''
open(OUT,"w").write(PAGE)
print("experiments:", n)

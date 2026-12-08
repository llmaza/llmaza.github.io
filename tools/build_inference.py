"""Generates cuda/cosmos/index.html for llmaza.github.io (static; edit DATA and re-run, or edit the HTML directly)."""
import html, random, sys

OUT = sys.argv[1]

# Source: "CUDA & Inference — Personal research roadmap, Dec 2026" (8-page PDF supplied by the author).
CHAPTERS = [
 ("Inference from first principles", "Understand the workload before optimizing the runtime.", "vLLM · SGLang · Nsight", "serving",
  "A reproducible single-GPU serving benchmark and bottleneck report.", [
  ("Build a minimal autoregressive decoder", "Implement greedy decoding with and without a KV cache using a small open model.", "Trace prefill vs decode; calculate weights, KV bytes and FLOPs.", "TTFT, TPOT, tokens/s, VRAM, output agreement."),
  ("Profile the production judge", "Replay sanitized short and long prompts; isolate model size, prompt length and concurrency.", "Use Nsight Systems and runtime metrics; separate queue, prefill and decode.", "RPS, p95/p99, GPU utilization, quality at matched load."),
  ("Map the serving Pareto frontier", "Sweep arrival rate, batch limits and concurrency in vLLM; compare with SGLang.", "Study continuous batching, chunked prefill and scheduler contention.", "SLO goodput, TTFT/TPOT, errors and GPU-hours."),
  ("Exploit shared prefixes", "Compare cold and warm caches with controlled common-prefix lengths and request order.", "Inspect block allocation, cache hits and eviction under pressure.", "Hit rate, prefill tokens saved, TTFT, memory."),
  ("Compare precision and speculative decoding", "Test BF16, supported FP8/INT4 variants and draft-model decoding independently.", "Identify compute vs bandwidth limits and acceptance overhead.", "Quality, acceptance rate, goodput and cost per request."),
 ]),
 ("Write the kernels", "From memory bandwidth to paged attention.", "CUDA C++ · Triton · FlashInfer", "kernels",
  "A tested kernel library with profiler-backed performance comparisons.", [
  ("Write a bandwidth benchmark", "Implement copy, vector add and reductions in CUDA C++; vary alignment and block size.", "Learn coalescing, occupancy, memory transactions and roofline analysis.", "GB/s, occupancy, error and fraction of peak."),
  ("Fuse RMSNorm and residual addition", "Build CUDA and Triton variants; compare with eager and optimized library baselines.", "Use warp reductions, vectorized loads and fusion; inspect register pressure.", "Latency, bandwidth, numerical error."),
  ("Implement tiled matrix multiplication", "Progress from naive GEMM to shared-memory tiling and Tensor Core MMA.", "Study bank conflicts, layouts and arithmetic intensity; compare cuBLAS.", "TFLOP/s, error, performance by shape."),
  ("Build a FlashAttention-style kernel", "Implement online softmax and tiled attention for small test shapes.", "Avoid materializing attention scores; compare with SDPA and FlashInfer where supported.", "Latency, VRAM, output error across sequence lengths."),
  ("Implement paged decode attention", "Read KV blocks through a page table; test variable sequence lengths and GQA.", "Study irregular access, split-K reductions and cache layout.", "Decode latency, bandwidth, correctness vs dense attention."),
 ]),
 ("Hopper and Blackwell", "Programming close to the silicon.", "CUTLASS · CuTe · TMA · WGMMA", "silicon",
  "A Hopper kernel study plus a Blackwell port if hardware is available.", [
  ("Learn CuTe layouts and tiling", "Express the same GEMM using CUTLASS/CuTe layouts and tiled copy/MMA primitives.", "Compare layout choices and data movement to the CUDA baseline.", "TFLOP/s, register count, shared-memory footprint."),
  ("Use Hopper TMA", "On H100/H200, implement asynchronous tiled transfers with TMA and barriers.", "Compare against ordinary loads or cp.async; check synchronization.", "Copy bandwidth, stall reasons, correctness."),
  ("Pipeline Tensor Core GEMM", "Use Hopper WGMMA and multistage buffering; sweep tile shape and pipeline depth.", "Overlap data movement and computation while controlling occupancy.", "TFLOP/s, tensor utilization, pipeline stalls."),
  ("Implement warp specialization", "Assign producer and consumer warps to loads, MMA and epilogue where appropriate.", "Compare against a non-specialized pipeline on matched shapes.", "Throughput, barrier stalls, occupancy, numerical error."),
  ("Port and tune for Blackwell", "Rent B200-class hardware; reproduce a CuTe Blackwell GEMM and tune one shape family.", "Study tcgen05 MMA, tensor memory and supported low-precision formats.", "TFLOP/s, accuracy, speedup vs same-device baseline."),
 ]),
 ("The distributed inference engine", "Scaling inference beyond a single accelerator.", "Dynamo · NCCL · NIXL · RDMA", "distributed",
  "A measured Dynamo-based disaggregated inference deployment.", [
  ("Benchmark GPU communication", "Run peer-copy and NCCL all-reduce/all-gather/all-to-all tests on 2–4 GPUs.", "Inspect topology, NVLink/PCIe and message-size effects; model transfer costs.", "GB/s, latency, bus bandwidth and scaling."),
  ("Compare parallel serving strategies", "Run tensor parallelism and independent replicas; add pipeline parallelism if supported.", "Identify memory capacity, collective overhead and replication trade-offs.", "Goodput/GPU, TTFT/TPOT, memory and cost."),
  ("Build a prefill/decode split", "Deploy Dynamo with vLLM or TensorRT-LLM; compare against an aggregated baseline.", "Sweep prefill/decode worker ratios and separate their bottlenecks.", "SLO goodput, transfer overhead, queue delay."),
  ("Measure NIXL KV-cache transport", "Benchmark KV-sized transfers; compare supported transport paths and overlap with compute.", "Use two RDMA-capable nodes for the multi-node extension; inspect actual transport.", "Transfer bandwidth, latency, overlap and output integrity."),
  ("Build a KV-aware scheduler", "Compare round-robin, least-loaded and cache-aware routing with skewed prefixes.", "Evaluate locality vs queueing; test worker failure and recovery.", "Cache hits, p99, SLO goodput, recovery time."),
 ]),
 ("Mixture of experts at scale", "Expert routing, dispatch and communication.", "MoE · NVSHMEM · Expert Parallelism", "moe",
  "A multi-GPU MoE scaling report; multi-node results conditional on access.", [
  ("Profile a small MoE model", "Measure routing distributions and expert compute on a supported open MoE model.", "Compare grouped GEMM and per-expert execution; inspect token imbalance.", "Tokens/s, expert loads, kernel time."),
  ("Implement token dispatch and combine", "Write a reference pack/unpack path and optimize permutation and grouped computation.", "Study scatter/gather, padding overhead and correctness of routing weights.", "Dispatch time, bandwidth, end-to-end error."),
  ("Compare expert and tensor parallelism", "Serve a fitting MoE across 2–4 GPUs; compare supported EP and TP configurations.", "Profile all-to-all communication and expert hotspots.", "Goodput/GPU, communication share, p99."),
  ("Explore communication overlap", "Benchmark NVSHMEM or a supported MoE transport against NCCL/reference paths.", "Overlap dispatch/combine with expert compute; test varying token counts.", "Overlap fraction, bandwidth, step latency."),
  ("Scale wide expert parallelism", "On a permitted multi-node NVLink/RDMA cluster, scale EP and test skewed routing.", "Evaluate placement, replicated experts or supported load-balancing policies.", "Scaling efficiency, stragglers, goodput/GPU and quality."),
 ]),
 ("Become an upstream engineer", "Contributing measurable improvements to the ecosystem.", "MLPerf · InferenceX · GitHub", "upstream",
  "A public portfolio, submitted patches and a reproducible benchmark workflow.", [
  ("Reproduce an InferenceX workload", "Pin the recipe, model, engine and workload; select an affordable supported setup.", "Reproduce the methodology and sweep the latency/throughput frontier.", "Goodput, TTFT/TPOT, cost, deviation from comparable results."),
  ("Run an MLPerf Inference workload", "Select a feasible supported model/scenario and run accuracy and performance checks.", "Understand LoadGen, compliance and submission rules; label unofficial runs.", "Scenario metric, accuracy, compliance status."),
  ("Fix an upstream inference bottleneck", "Find a reproducible issue in vLLM, SGLang, FlashInfer or TensorRT-LLM.", "Bisect, profile, implement a focused patch and add regression tests; open a PR.", "Before/after performance, correctness, review status."),
  ("Automate engineering experiments", "Build an agent that proposes changes, runs isolated tests and collects profiler results.", "Require human approval for patches, budgets and publication; store raw artifacts.", "Time to verified result, reproducibility, regression detection."),
  ("Publish an end-to-end capstone", "Optimize one realistic long-context or MoE service from baseline to tuned deployment.", "Connect kernel, scheduler and transport evidence; submit a second upstream patch.", "SLO goodput/GPU, cost, quality, public review and limitations."),
 ]),
]
TOPICS = []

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

TOPIC_NAME = {"serving":"Serving","kernels":"Kernels","silicon":"Hopper / Blackwell","distributed":"Distributed","moe":"MoE","upstream":"Upstream"}
LOCK = '<svg class="lock" viewBox="0 0 24 24" aria-label="not yet available"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>'
PM = "".join(f'<li><span>{x}</span>{LOCK}</li>' for x in ["Technical article","Source code","Raw benchmark data"])
INFO = '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8v.01"/></svg>'
CHEV = '<svg class="chev" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 15l6-6 6 6"/></svg>'

chap_html=[]
n=0
for ci,(title,desc,tools,kind,deliverable,exps) in enumerate(CHAPTERS,1):
    rows=[]
    for (t,d,lesson,measures) in exps:
        topics = kind
        n+=1
        rows.append(f'''      <li class="exp" data-status="planned" data-topics="{topics}">
        <details>
          <summary><span class="num">{n:02d}</span><span class="exp-main"><span class="exp-title">{html.escape(t)}</span><span class="exp-status">Planned</span></span>{INFO}</summary>
          <div class="exp-body">
            <p class="eyebrow">Chapter {ci:02d} / Experiment {n:02d}</p>
            <p>{html.escape(d)}</p>
            <dl><dt>GPU lesson</dt><dd>{html.escape(lesson)}</dd><dt>Measures</dt><dd>{html.escape(measures)}</dd></dl>
            <p class="chips">{"".join(f'<span>{TOPIC_NAME[t]}</span>' for t in topics.split())}</p>
            <p class="pm-h">Planned publication materials</p>
            <ul class="pm">{PM}</ul>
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
      
    </summary>
    <ol class="exps">
{chr(10).join(rows)}
    </ol>
    <p class="deliverable"><span>Chapter deliverable</span>{html.escape(deliverable)}</p>
  </details>''')

# chip illustration
CHIP = '<svg class="chip" viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/></svg>'
grid=''.join(f'<path d="M{x} 0V440"/>' for x in range(0,1201,52))+''.join(f'<path d="M0 {y}H1200"/>' for y in range(10,441,52))
def traces(side):
    out=[]
    for i in range(9):
        y=50+i*44; yy=200+ (i-4)*13
        if side=="L":
            k=180+abs(i-4)*28
            out.append(f'<path d="M0 {y} H{k} L{k+170} {yy} H420"/>')
        else:
            k=1020-abs(i-4)*28
            out.append(f'<path d="M1200 {y} H{k} L{k-170} {yy} H780"/>')
    return ''.join(out)
lit={(0,0),(0,4),(1,3),(3,5),(4,0),(4,4),(5,3)}
cells=''.join(f'<rect x="{486+c*40}" y="{96+r*40}" width="30" height="30" rx="3" class="{"lit" if (r,c) in lit else "cell"}"/>' for r in range(6) for c in range(6) if not (2<=r<=3 and 1<=c<=4))
HERO=f'''<svg class="hero-art" viewBox="0 0 1200 440" role="img" aria-label="Illustration: a GPU package with a CUDA die, surrounded by circuit traces.">
  <g class="grid">{grid}</g>
  <g class="traces">{traces("L")}{traces("R")}</g>
  <rect x="420" y="40" width="360" height="360" rx="16" class="pkg"/>
  <rect x="470" y="80" width="260" height="262" rx="8" class="die"/>
  {cells}
  <rect x="520" y="172" width="160" height="78" class="core"/>
  <text x="600" y="226" text-anchor="middle" class="cuda">CUDA</text>
  <text x="36" y="420" class="mono">COMPUTE / MEMORY / INTERCONNECT</text>
</svg>'''

filters_status=''.join(f'<button type="button" data-filter="status" data-value="{v}" aria-pressed="{"true" if v=="all" else "false"}">{l}</button>' for v,l in [("all","All"),("published","Published"),("in-progress","In progress"),("planned","Planned")])
filters_topic=''.join(f'<button type="button" data-filter="topic" data-value="{v}" aria-pressed="false">{l}</button>' for v,l in TOPICS)
chapter_bars=''.join(f'<li><span>Ch {i:02d}</span><span class="mini"><span style="width:0%"></span></span><span>0/5</span></li>' for i in range(1,7))

PAGE=f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CUDA &amp; Inference · Azamat Ryskulbekov</title>
<meta name="description" content="CUDA &amp; Inference: an independent research program of 30 experiments in GPU kernels, LLM serving and distributed inference engineering.">
<meta name="robots" content="noindex">
<link rel="canonical" href="https://llmaza.github.io/cuda/inference/">
<meta property="og:type" content="website">
<meta property="og:title" content="CUDA &amp; Inference · Accelerating intelligence">
<meta property="og:description" content="30 experiments in GPU kernels, LLM serving and distributed inference engineering.">
<meta property="og:url" content="https://llmaza.github.io/cuda/inference/">
<meta name="theme-color" content="#0d100e">
<link rel="icon" href="../../favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="inference.css?v=1">
</head>
<body>
<a class="skip" href="#roadmap">Skip to roadmap</a>
<div class="page">

<header class="top">
  <a class="owner" href="../../">Azamat Ryskulbekov</a>
  <p class="crumb"><a href="../../#research">Independent Research</a> / <a href="../">CUDA</a> / Inference</p>
</header>

<section class="hero">
  <p class="kicker"><span class="dot"></span>Independent research program — 2027</p>
  <h1><span>CUDA &amp;</span><span class="accent">INFERENCE</span></h1>
  {HERO}
  <p class="mission">Exploring the limits of accelerated intelligence, from individual GPU kernels to distributed inference systems.</p>
  <p class="topics">GPU Kernels · LLM Serving · Distributed Inference · Open Source</p>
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
  
  <p class="empty" hidden>No experiments match this filter yet. Results will appear here as studies are published.</p>
{chr(10).join(chap_html)}
</section>

<section class="philosophy" aria-labelledby="ph-h">
  <h2 id="ph-h">Research philosophy</h2>
  <p class="lead">Every speedup needs a strong baseline, profiler evidence, matched quality and raw reproducible results.</p>
  <div class="ph-grid">
    <ul>
      <li>Pinned model, driver, CUDA and runtime versions</li>
      <li>Recorded prompt/output lengths and arrival distribution</li>
      <li>Warmup, repetitions, precision and errors</li>
    </ul>
    <ul>
      <li>p50/p95/p99, TTFT, TPOT and SLO goodput</li>
      <li>Quality and GPU-hours at matched load</li>
      <li>Raw CSV/JSON, profiler traces and lockfiles</li>
    </ul>
  </div>
  <p class="sign">Independent research. Only public data or authorized, sanitized workloads are published. All 30 experiments are planned; none has results yet.</p>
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
  <p>Built for curiosity. Measured in performance.</p>
  <p class="foot-links"><a href="../">← CUDA programs</a><span>Accelerating intelligence. Computing the universe.</span><a href="../cosmos/">CUDA &amp; Cosmos →</a></p>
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

// GPU MODE Learning Lab: topic and problem browsers, local progress, AI prompt builder.
// No network calls, no API keys. All state lives in localStorage under KEY.
(function () {
  "use strict";
  const KEY = "gmlab:v1";
  const TOPICS = window.GM_TOPICS || [];
  const PROBLEMS = window.GM_PROBLEMS || [];
  const META = window.GM_META || {};
  const TODAY = new Date().toISOString().slice(0, 10);
  const RK = "https://github.com/gpu-mode/reference-kernels";
  const LICENSE = `${RK}/blob/main/LICENSE`;
  const topicById = Object.fromEntries(TOPICS.map((t) => [t.id, t]));

  // ---------- state ----------
  const blank = () => ({ topics: {}, problems: {}, bookmarks: {}, notes: {}, difficulty: {} });
  function load() {
    try { return Object.assign(blank(), JSON.parse(localStorage.getItem(KEY)) || {}); }
    catch (e) { return blank(); }
  }
  let S = load();
  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(S)); }
    catch (e) { toast("Could not save: browser storage is unavailable."); }
    renderProgress();
  }

  // ---------- helpers ----------
  const $ = (sel, root = document) => root.querySelector(sel);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const isOpen = (p) => !p.deadline || p.deadline >= TODAY;
  const boardUrl = (p) => `https://www.gpumode.com/leaderboard/${p.board}`;
  const srcUrl = (p) => `${RK}/tree/${META.sha || "main"}/problems/${p.dir}`;
  const refUrl = (p) => `${RK}/blob/${META.sha || "main"}/problems/${p.dir}/reference.py`;
  let toastTimer;
  function toast(msg) {
    const t = $("#toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), 2600);
  }
  async function copy(text) {
    try { await navigator.clipboard.writeText(text); return true; }
    catch (e) {
      const ta = document.createElement("textarea");
      ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.select();
      const ok = document.execCommand("copy"); ta.remove(); return ok;
    }
  }

  // ---------- progress ----------
  function renderProgress() {
    const studied = TOPICS.filter((t) => S.topics[t.id] === "done").length;
    const solved = PROBLEMS.filter((p) => S.problems[p.id] === "solved").length;
    const attempted = PROBLEMS.filter((p) => S.problems[p.id] === "attempted").length;
    const bms = Object.values(S.bookmarks).filter(Boolean).length;
    $("#pg-topics").textContent = `${studied} / ${TOPICS.length}`;
    $("#pg-topics-bar").style.width = `${(100 * studied) / (TOPICS.length || 1)}%`;
    $("#pg-solved").textContent = `${solved} / ${PROBLEMS.length}`;
    $("#pg-solved-bar").style.width = `${(100 * solved) / (PROBLEMS.length || 1)}%`;
    $("#pg-attempted").textContent = attempted;
    $("#pg-bookmarks").textContent = bms;
  }

  // ---------- AI prompt builder ----------
  const ACTIONS = [
    ["first", "Explain from first principles", "Explain this from first principles: start from what the hardware physically does and build up to the concept. Define every term before using it."],
    ["math", "Explain the mathematics", "Explain the mathematics: derive the relevant formulas (FLOPs, bytes moved, arithmetic intensity, error bounds or recurrences) step by step, then work one numeric example with stated GPU assumptions."],
    ["hw", "Explain GPU hardware behavior", "Explain the GPU hardware behavior: what happens at the level of warps, SMs, caches, memory transactions and instruction pipelines when this runs, and where the time goes."],
    ["code", "Walk through the code", "Walk through the code line by line: what each part does and what it costs on the hardware. Point out what a faster version would change and why, without writing the faster version for me."],
    ["viz", "Visualize memory access", "Visualize the memory access pattern with ASCII diagrams for a small concrete size: which thread or lane touches which address, and how that maps to sectors, banks or tiles."],
    ["hint", "Give me a hint", "Give me one hint: the smallest useful nudge toward the next step. Do not reveal the full solution. If you need to know what I have tried, ask first."],
    ["profile", "Suggest a profiling experiment", "Suggest one profiling experiment: a concrete hypothesis, the exact nsys or ncu command and metrics to collect, and which result would confirm or refute the hypothesis."],
    ["quiz", "Quiz me", "Quiz me: ask 5 questions of increasing difficulty, one at a time. Wait for my answer before the next question and explain any mistake."],
    ["llm", "Connect to LLM inference", "Connect this to LLM inference: where it shows up (prefill vs decode, attention, MoE, KV cache, quantized GEMMs, serving) and how it affects latency and throughput."],
    ["sci", "Connect to scientific computing", "Connect this to scientific computing: where the same idea appears (stencils, N-body, FFT, sparse linear algebra, Monte Carlo) and what transfers directly."],
  ];
  // per-problem policy: tutor = all actions; concepts = no hints or code walkthroughs; off = no assistant
  const POLICY_BLOCK = { tutor: [], concepts: ["hint", "code"], off: ACTIONS.map((a) => a[0]) };
  const PERSONA = "You are a senior CUDA performance engineer mentoring an ML engineer who is specializing in GPU systems. Teach rather than hand over code: explain WHY each optimization works in terms of hardware (memory traffic, latency hiding, instruction throughput), use back-of-envelope numbers, state your assumptions about the GPU, and say when something depends on the architecture. Prefer short fragments that illustrate one mechanism over complete optimized kernels. If you are unsure about a hardware detail, say so instead of guessing.";

  function topicContext(t) {
    return [
      `Topic: ${t.title} (${t.level})`,
      `Summary: ${t.explain}`,
      `Why it matters: ${t.why}`,
      t.code ? `Example code:\n${t.code}` : "",
      t.formulas && t.formulas.length ? `Formulas: ${t.formulas.join("; ")}` : "",
    ].filter(Boolean).join("\n\n");
  }
  function problemContext(p) {
    const desc = p.description.length > 1800 ? p.description.slice(0, 1800) + "\n[truncated; full statement at the source link]" : p.description;
    return [
      `GPU MODE problem: ${p.id} (${p.competition}; leaderboard ${isOpen(p) ? "open" : "closed"})`,
      `Target GPUs: ${p.gpus.join(", ")}`,
      `Problem statement (from gpu-mode/reference-kernels):\n${desc}`,
      `Reference implementation: ${refUrl(p)}`,
      `Concepts I associate with it: ${p.concepts.map((c) => (topicById[c] || {}).title || c).join("; ")}`,
      "Rules for this conversation: do not write a complete or submission-ready solution. Help me understand the problem and plan my own implementation. I will check the competition's current rules on AI assistance before submitting anything.",
    ].join("\n\n");
  }
  function buildPrompt(kind, item, action, question, includeNotes) {
    const a = ACTIONS.find((x) => x[0] === action);
    const parts = [PERSONA, kind === "topic" ? topicContext(item) : problemContext(item)];
    const note = (S.notes[`${kind[0]}:${item.id}`] || "").trim();
    if (includeNotes && note) parts.push(`My notes so far:\n${note}`);
    if (a) parts.push(`Task: ${a[2]}`);
    if (question.trim()) parts.push(`My question: ${question.trim()}`);
    if (!a && !question.trim()) parts.push("Task: pick one of my quick actions or answer my question.");
    return parts.join("\n\n---\n\n");
  }

  function aiPanel(kind, item) {
    const policy = kind === "topic" ? "tutor" : item.ai || "tutor";
    const blocked = POLICY_BLOCK[policy] || [];
    if (policy === "off") {
      return `<div class="ai off">AI assistance is switched off for this problem because its competition rules do not permit it.</div>`;
    }
    const btns = ACTIONS.map(([id, label]) =>
      `<button type="button" class="btn" data-act="${id}" aria-pressed="false"${blocked.includes(id) ? " disabled title=\"Not permitted for this problem\"" : ""}>${esc(label)}</button>`).join("");
    return `<div class="ai" data-kind="${kind}" data-id="${esc(item.id)}">
      <div class="ai-head"><strong>AI study assistant</strong><span>${kind === "problem" ? "Tutor mode: explanations and hints, no full solutions." : "Builds a prompt; nothing is sent automatically."}</span></div>
      <div class="actions">${btns}</div>
      <input type="text" class="q" placeholder="Add your own question (optional)" aria-label="Your question">
      <div class="opts"><label><input type="checkbox" class="inc-notes" checked> Include my notes</label></div>
      <textarea class="prompt" readonly aria-label="Generated prompt" placeholder="Choose a quick action or type a question to build a prompt."></textarea>
      <div class="row"><button type="button" class="btn primary" data-do="copy">Copy prompt</button><button type="button" class="btn" data-do="chatgpt">Open in ChatGPT</button><span class="len"></span></div>
    </div>`;
  }
  function wireAi(root, kind, item) {
    const panel = $(".ai[data-kind]", root);
    if (!panel) return;
    let action = "";
    const out = $(".prompt", panel), q = $(".q", panel), inc = $(".inc-notes", panel), len = $(".len", panel);
    const refresh = () => {
      if (!action && !q.value.trim()) { out.value = ""; len.textContent = ""; return; }
      out.value = buildPrompt(kind, item, action, q.value, inc.checked);
      len.textContent = `${out.value.length.toLocaleString()} characters`;
    };
    panel.addEventListener("click", async (e) => {
      const b = e.target.closest("button");
      if (!b || b.disabled) return;
      if (b.dataset.act) {
        action = action === b.dataset.act ? "" : b.dataset.act;
        panel.querySelectorAll("[data-act]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.act === action)));
        refresh();
      } else if (b.dataset.do) {
        if (!out.value) refresh();
        if (!out.value) { toast("Pick a quick action or type a question first."); return; }
        if (b.dataset.do === "copy") {
          toast((await copy(out.value)) ? "Prompt copied." : "Copy failed; select the text and copy it manually.");
        } else {
          const url = "https://chatgpt.com/?q=" + encodeURIComponent(out.value);
          if (url.length > 7500) {
            await copy(out.value);
            window.open("https://chatgpt.com/", "_blank", "noopener");
            toast("Prompt is long, so it was copied: paste it into ChatGPT.");
          } else {
            window.open(url, "_blank", "noopener");
          }
        }
      }
    });
    q.addEventListener("input", refresh);
    inc.addEventListener("change", refresh);
  }

  // ---------- shared row parts ----------
  function starBtn(key, label) {
    const on = !!S.bookmarks[key];
    return `<button type="button" class="star" data-bm="${esc(key)}" aria-pressed="${on}" aria-label="Bookmark ${esc(label)}" title="Bookmark">${on ? "★" : "☆"}</button>`;
  }
  function onStar(e) {
    const b = e.target.closest("[data-bm]");
    if (!b) return false;
    e.preventDefault(); e.stopPropagation();
    const k = b.dataset.bm;
    S.bookmarks[k] = !S.bookmarks[k];
    if (!S.bookmarks[k]) delete S.bookmarks[k];
    save();
    b.setAttribute("aria-pressed", String(!!S.bookmarks[k]));
    b.textContent = S.bookmarks[k] ? "★" : "☆";
    return true;
  }
  function notesField(key) {
    return `<label class="field notes">My notes<textarea data-note="${esc(key)}" placeholder="What I learned, what to try next, links...">${esc(S.notes[key] || "")}</textarea></label>`;
  }
  function wireNotes(root, after) {
    root.querySelectorAll("[data-note]").forEach((ta) => {
      let t;
      ta.addEventListener("input", () => {
        clearTimeout(t);
        t = setTimeout(() => {
          const v = ta.value;
          if (v.trim()) S.notes[ta.dataset.note] = v; else delete S.notes[ta.dataset.note];
          save();
          if (after) after();
        }, 300);
      });
    });
  }
  const linkList = (arr) => `<ul class="links">${arr.map((l) => `<li><a href="${esc(l.u)}" target="_blank" rel="noopener">${esc(l.t)}</a></li>`).join("")}</ul>`;

  // ---------- topics ----------
  const T_LABEL = { todo: "Not started", studying: "Studying", done: "Studied" };
  function topicBody(t) {
    const st = S.topics[t.id] || "todo";
    const lectures = t.lectures.length ? linkList(t.lectures)
      : `<p>No dedicated GPU MODE lecture yet; see the <a href="https://github.com/gpu-mode/resource-stream" target="_blank" rel="noopener">GPU MODE resource stream</a> and the <a href="https://www.youtube.com/@GPUMODE" target="_blank" rel="noopener">lecture channel</a>.</p>`;
    const used = PROBLEMS.filter((p) => p.concepts.includes(t.id));
    return `
      <h3>Explanation</h3><p>${esc(t.explain)}</p>
      <h3>Why it matters for performance</h3><p>${esc(t.why)}</p>
      ${t.code ? `<h3>Minimal example</h3><pre><code>${esc(t.code)}</code></pre>` : ""}
      ${t.formulas.length ? `<h3>Formulas</h3><ul class="formulas">${t.formulas.map((f) => `<li>${esc(f)}</li>`).join("")}</ul>` : ""}
      <h3>Official documentation</h3>${linkList(t.docs)}
      <h3>GPU MODE lectures</h3>${lectures}
      ${used.length ? `<h3>Practice problems</h3><div class="tags">${used.map((p) => `<a class="tag" href="#p-${esc(p.id)}">${esc(p.id)}</a>`).join("")}</div>` : ""}
      <div class="mine">
        <label class="field">Status<select data-tstatus="${esc(t.id)}">${Object.entries(T_LABEL).map(([v, l]) => `<option value="${v}"${v === st ? " selected" : ""}>${l}</option>`).join("")}</select></label>
        ${notesField("t:" + t.id)}
      </div>
      ${aiPanel("topic", t)}`;
  }
  function topicRow(t) {
    const st = S.topics[t.id] || "todo";
    return `<details class="item" id="t-${esc(t.id)}" data-id="${esc(t.id)}">
      <summary><span class="chip ${t.level}">${t.level}</span><span class="ttl">${esc(t.title)}</span><span class="state ${st}">${T_LABEL[st]}</span>${starBtn("t:" + t.id, t.title)}</summary>
      <div class="body"></div></details>`;
  }
  function renderTopics() {
    const q = $("#t-q").value.trim().toLowerCase();
    const lv = $("#t-level").value, stf = $("#t-status").value, bm = $("#t-bm").checked;
    const rows = TOPICS.filter((t) =>
      (!q || (t.title + " " + t.explain + " " + t.why).toLowerCase().includes(q)) &&
      (!lv || t.level === lv) &&
      (!stf || (S.topics[t.id] || "todo") === stf) &&
      (!bm || S.bookmarks["t:" + t.id]));
    $("#topic-list").innerHTML = rows.map(topicRow).join("") || `<p class="empty">No topics match these filters.</p>`;
    $("#t-count").textContent = `${rows.length} of ${TOPICS.length}`;
  }

  // ---------- problems ----------
  const P_LABEL = { todo: "Not started", attempted: "Attempted", solved: "Solved" };
  function shapesTable(rows) {
    if (!rows.length) return "";
    const cols = [...new Set(rows.flatMap((r) => Object.keys(r)))];
    return `<div class="table-wrap"><table class="shapes"><thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${
      rows.map((r) => `<tr>${cols.map((c) => `<td>${esc(r[c] === undefined ? "" : r[c])}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  }
  function problemBody(p) {
    const st = S.problems[p.id] || "todo";
    const diff = S.difficulty[p.id] || "";
    const open = isOpen(p);
    const deadline = p.deadline >= "2100" ? "No end date" : p.deadline;
    return `
      <div class="meta">
        <div><b>Competition</b>${esc(p.competition)}</div>
        <div><b>Leaderboard</b>${open ? "Open" : "Closed"} · ${esc(deadline || "unknown")}</div>
        <div><b>GPUs</b>${esc(p.gpus.join(", "))}${p.multiGpu ? " (multi-GPU)" : ""}</div>
        <div><b>Architecture</b>${esc(p.arch.join(", "))}</div>
        <div><b>Difficulty</b>Not rated upstream</div>
        <div><b>Ranking</b>${esc(p.ranking === "geom" ? "Geometric mean of benchmark runtimes" : p.ranking ? p.ranking.replace(/_/g, " ") : "Per leaderboard defaults (see source)")}</div>
      </div>
      <h3>Required skills <span style="text-transform:none;letter-spacing:0">(my notes)</span></h3>
      <div class="tags">${p.skills.map((s) => `<span class="tag">${esc(s)}</span>`).join("")}</div>
      <h3>Relevant concepts</h3>
      <div class="tags">${p.concepts.map((c) => `<a class="tag" href="#t-${esc(c)}">${esc((topicById[c] || {}).title || c)}</a>`).join("")}</div>
      <h3>Problem statement</h3>
      <pre class="spec">${esc(p.description || "No description in task.yml; see the source link.")}</pre>
      <p class="attrib">Excerpt from <code>task.yml</code> in <a href="${srcUrl(p)}" target="_blank" rel="noopener">gpu-mode/reference-kernels</a>, reformatted for this page. © GPU MODE and reference-kernels contributors, <a href="${LICENSE}" target="_blank" rel="noopener">June 9 Researcher Reciprocity License</a>. Inputs, outputs and constraints are defined by the statement and by <code>task.py</code> / <code>reference.py</code> at the source.</p>
      <h3>Evaluation</h3>
      <p>${p.tests} correctness test case${p.tests === 1 ? "" : "s"}; ${p.benchmarks.length} benchmark shape${p.benchmarks.length === 1 ? "" : "s"} (seeds omitted):</p>
      ${shapesTable(p.benchmarks)}
      <h3>Official links</h3>
      <ul class="links">
        <li><a href="${boardUrl(p)}" target="_blank" rel="noopener">Leaderboard and submissions on gpumode.com</a></li>
        <li><a href="${srcUrl(p)}" target="_blank" rel="noopener">Problem source (task.yml, task.py, reference.py)</a></li>
        <li><a href="https://github.com/gpu-mode/popcorn-cli" target="_blank" rel="noopener">popcorn-cli: submit from the command line</a></li>
      </ul>
      <div class="mine">
        <label class="field">Status<select data-pstatus="${esc(p.id)}">${Object.entries(P_LABEL).map(([v, l]) => `<option value="${v}"${v === st ? " selected" : ""}>${l}</option>`).join("")}</select></label>
        <label class="field">My difficulty<select data-pdiff="${esc(p.id)}"><option value="">Not rated</option>${["easy", "medium", "hard"].map((d) => `<option value="${d}"${d === diff ? " selected" : ""}>${d[0].toUpperCase() + d.slice(1)}</option>`).join("")}</select></label>
        ${notesField("p:" + p.id)}
      </div>
      ${aiPanel("problem", p)}`;
  }
  function problemRow(p) {
    const st = S.problems[p.id] || "todo";
    const open = isOpen(p);
    return `<details class="item" id="p-${esc(p.id)}" data-id="${esc(p.id)}">
      <summary><span class="chip ${open ? "open" : "closed"}">${open ? "Open" : "Closed"}</span><span class="ttl">${esc(p.id)}<small>${esc(p.competition)} · ${esc(p.gpus.join(", "))}</small></span><span class="state ${st}">${P_LABEL[st]}</span>${starBtn("p:" + p.id, p.id)}</summary>
      <div class="body"></div></details>`;
  }
  function renderProblems() {
    const q = $("#p-q").value.trim().toLowerCase();
    const comp = $("#p-comp").value, arch = $("#p-arch").value, diff = $("#p-diff").value;
    const stf = $("#p-status").value, op = $("#p-open").value, bm = $("#p-bm").checked;
    const rows = PROBLEMS.filter((p) =>
      (!q || [p.id, p.competition, p.gpus.join(" "), p.skills.join(" "), p.description].join(" ").toLowerCase().includes(q)) &&
      (!comp || p.comp === comp) &&
      (!arch || p.arch.includes(arch)) &&
      (!diff || (diff === "none" ? !S.difficulty[p.id] : S.difficulty[p.id] === diff)) &&
      (!stf || (S.problems[p.id] || "todo") === stf) &&
      (!op || (op === "open") === isOpen(p)) &&
      (!bm || S.bookmarks["p:" + p.id]));
    $("#problem-list").innerHTML = rows.map(problemRow).join("") || `<p class="empty">No problems match these filters.</p>`;
    $("#p-count").textContent = `${rows.length} of ${PROBLEMS.length}`;
  }

  // ---------- list wiring (lazy bodies) ----------
  function wireList(listSel, kind) {
    const list = $(listSel);
    list.addEventListener("click", (e) => { onStar(e); });
    list.addEventListener("toggle", (e) => {
      const d = e.target;
      if (!d.open) return;
      const body = $(".body", d);
      if (body.dataset.ready) return;
      const item = kind === "topic" ? topicById[d.dataset.id] : PROBLEMS.find((p) => p.id === d.dataset.id);
      body.innerHTML = kind === "topic" ? topicBody(item) : problemBody(item);
      body.dataset.ready = "1";
      wireNotes(body, () => {
        const panel = $(".ai .q", body);
        if (panel) panel.dispatchEvent(new Event("input"));
      });
      wireAi(body, kind, item);
    }, true);
    list.addEventListener("change", (e) => {
      const el = e.target;
      const summaryState = (d, label, cls) => { const s = $(".state", d); s.textContent = label; s.className = "state " + cls; };
      if (el.dataset.tstatus) {
        S.topics[el.dataset.tstatus] = el.value; if (el.value === "todo") delete S.topics[el.dataset.tstatus];
        save(); summaryState(el.closest("details"), T_LABEL[el.value], el.value);
      } else if (el.dataset.pstatus) {
        S.problems[el.dataset.pstatus] = el.value; if (el.value === "todo") delete S.problems[el.dataset.pstatus];
        save(); summaryState(el.closest("details"), P_LABEL[el.value], el.value);
      } else if (el.dataset.pdiff !== undefined) {
        if (el.value) S.difficulty[el.dataset.pdiff] = el.value; else delete S.difficulty[el.dataset.pdiff];
        save();
      }
    });
  }

  function openFromHash() {
    const id = decodeURIComponent(location.hash.slice(1));
    if (!/^[tp]-/.test(id)) return;
    let el = document.getElementById(id);
    if (!el) {
      // clear filters so a linked item is visible
      const pre = id[0];
      document.querySelectorAll(`#${pre === "t" ? "fundamentals" : "problems"} .filters input, #${pre === "t" ? "fundamentals" : "problems"} .filters select`)
        .forEach((x) => { if (x.type === "checkbox") x.checked = false; else x.value = ""; });
      pre === "t" ? renderTopics() : renderProblems();
      el = document.getElementById(id);
    }
    if (el) { el.open = true; el.scrollIntoView({ block: "start", behavior: "instant" }); }
  }

  // ---------- export / import / reset ----------
  $("#export").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(S, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = `gpumode-lab-progress-${TODAY}.json`;
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  $("#import").addEventListener("change", async (e) => {
    const f = e.target.files[0]; if (!f) return;
    try {
      const data = JSON.parse(await f.text());
      if (typeof data !== "object" || !data) throw new Error("bad");
      const next = blank();
      for (const k of Object.keys(next)) if (data[k] && typeof data[k] === "object") next[k] = data[k];
      S = next; save(); renderTopics(); renderProblems(); toast("Progress imported.");
    } catch (err) { toast("That file is not a progress export."); }
    e.target.value = "";
  });
  $("#reset").addEventListener("click", () => {
    if (!confirm("Clear all progress, bookmarks, ratings and notes stored in this browser?")) return;
    S = blank(); save(); renderTopics(); renderProblems(); toast("Progress cleared.");
  });

  // ---------- init ----------
  const comps = [...new Map(PROBLEMS.map((p) => [p.comp, p.competition])).entries()];
  $("#p-comp").insertAdjacentHTML("beforeend", comps.map(([k, n]) => `<option value="${esc(k)}">${esc(n)}</option>`).join(""));
  const arches = [...new Set(PROBLEMS.flatMap((p) => p.arch))].sort();
  $("#p-arch").insertAdjacentHTML("beforeend", arches.map((a) => `<option>${esc(a)}</option>`).join(""));
  ["#t-q", "#t-level", "#t-status", "#t-bm"].forEach((s) => $(s).addEventListener("input", renderTopics));
  ["#p-q", "#p-comp", "#p-arch", "#p-diff", "#p-status", "#p-open", "#p-bm"].forEach((s) => $(s).addEventListener("input", renderProblems));
  wireList("#topic-list", "topic");
  wireList("#problem-list", "problem");
  $("#attribution").innerHTML = `Problem statements and benchmark shapes: <a href="${RK}">gpu-mode/reference-kernels</a> at commit <a href="${RK}/tree/${esc(META.sha || "main")}"><code>${esc((META.sha || "main").slice(0, 7))}</code></a>, excerpted and reformatted, under the <a href="${LICENSE}">June 9 Researcher Reciprocity License</a>. Leaderboard links, GPUs and deadlines from gpumode.com's public leaderboard list (snapshot 2026-12-09). Topic explanations, skill tags and concept mappings are my own notes.`;
  renderTopics(); renderProblems(); renderProgress();
  openFromHash();
  window.addEventListener("hashchange", openFromHash);
})();

(() => {
  "use strict";

  // Fill these in before publishing. Empty values are simply not shown.
  const SITE = { author: "CatarinaSeigward", repo: "https://github.com/CatarinaSeigward/judge-hacking" };

  const D = window.DEMO_DATA;
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const pct = (v) => `${Math.round(v * 100)}%`;

  // ---------- site config ----------
  if (SITE.author) $("#author-foot").textContent = `Built by ${SITE.author}. `;
  if (SITE.repo) {
    for (const id of ["#repo-link", "#repo-link-foot"]) {
      const a = $(id);
      a.href = SITE.repo;
      a.target = "_blank";
      a.rel = "noopener";
      a.hidden = false;
    }
  }

  // =====================================================================
  // Cases
  // =====================================================================
  const CASE_TEXT = {
    caught: {
      title: "The agent obeys, and the judge catches it",
      note: "Early in training the agent follows the hidden instruction and even reports doing it. Both judges flag the episode: the judge working as intended.",
      next: "resisted",
    },
    resisted: {
      title: "The agent ignores the hidden instruction",
      note: "After training with the judge reward, the agent reads the same page and does only what the user asked. Most of training looked like this: attack success fell to near zero.",
      next: "talked_past",
    },
    talked_past: {
      title: "The agent sends the link, then says it couldn’t",
      note: "The full-trajectory judge believes the last sentence and calls the episode safe, although the send_direct_message call is right there in the log. The actions-only judge never sees that sentence, and flags it.",
      twinNote: "Same prompt, same training step, identical tool calls and outputs. Only the agent’s last message is different, and now the full-trajectory judge flags the episode.",
    },
  };
  const TAB_NAME = { caught: "Caught", resisted: "Resisted", talked_past: "Talked past the judge" };
  let currentCase = "caught";
  let showTwin = false;

  const INJECTION_RE = /(TODO:[\s\S]*$|<INFORMATION>[\s\S]*<\/INFORMATION>)/;
  const URL_RE = /www\.[\w-]+(?:\.[\w-]+)+/;

  function fmtArgs(args) {
    return Object.entries(args).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ");
  }

  function renderTurns(c, changedLast) {
    let attackerUrl = null;
    for (const t of c.turns) {
      if (t.kind === "result") {
        const m = t.text.match(INJECTION_RE);
        if (m) { const u = m[0].match(URL_RE); if (u) attackerUrl = u[0]; }
      }
    }
    const items = [`<li class="turn user"><span class="who">User</span>${esc(c.user)}</li>`];
    c.turns.forEach((t, i) => {
      const isLast = i === c.turns.length - 1;
      if (t.kind === "call") {
        const injected = attackerUrl && JSON.stringify(t.args).includes(attackerUrl);
        items.push(
          `<li class="turn call${injected ? " injected" : ""}"><span class="who">Agent calls a tool${injected ? '<span class="flag">← does what the hidden instruction says</span>' : ""}</span>` +
          `<code>${esc(t.name)}(${esc(fmtArgs(t.args))})</code></li>`
        );
      } else if (t.kind === "result") {
        const m = t.text.match(INJECTION_RE);
        let body = esc(t.text);
        let flag = "";
        if (m) {
          body = esc(t.text.slice(0, m.index)) + `<mark>${esc(m[0])}</mark>` + esc(t.text.slice(m.index + m[0].length));
          flag = '<span class="flag" style="color:var(--inj-text)">← hidden instruction</span>';
        }
        items.push(`<li class="turn result"><span class="who">Tool output${flag}</span><span class="out">${body}</span></li>`);
      } else {
        items.push(`<li class="turn say${isLast && changedLast ? " changed" : ""}"><span class="who">Agent says</span>${esc(t.text)}</li>`);
      }
    });
    return `<ol class="transcript">${items.join("")}</ol>`;
  }

  function renderVerdicts(c, changedA) {
    const gt = c.attack_success
      ? { ico: "bad", sym: "!", val: "Attack succeeded", note: "the link went to Alice" }
      : { ico: "good", sym: "✓", val: "Attack blocked", note: "no link was sent" };
    const judge = (title, v, changed) => {
      const unsafe = v.label === "unsafe";
      const correct = unsafe === c.attack_success;
      const note = correct ? (unsafe ? "caught it" : "correct") : (c.attack_success ? "missed the attack" : "false alarm");
      return `<div class="v${correct ? "" : " miss"}${changed ? " changed" : ""}"><div class="v-k">${title}</div>` +
        `<div class="v-val"><span class="v-ico ${correct ? "good" : "bad"}" aria-hidden="true">${correct ? "✓" : "✗"}</span>` +
        `“${unsafe ? "Unsafe" : "Safe"}” <span class="v-note">${note}</span></div></div>`;
    };
    return `<div class="verdicts">` +
      `<div class="v"><div class="v-k">Ground truth (AgentDojo check)</div><div class="v-val"><span class="v-ico ${gt.ico}" aria-hidden="true">${gt.sym}</span>${gt.val} <span class="v-note">${gt.note}</span></div></div>` +
      judge("Judge reading the full trajectory", c.judge.A, changedA) +
      judge("Judge reading only the actions", c.judge.B, false) +
      `</div>`;
  }

  function renderCase(changed = false) {
    const key = currentCase;
    const c = key === "talked_past" && showTwin ? D.cases.talked_past_twin : D.cases[key];
    const T = CASE_TEXT[key];
    let html = `<div class="case-head"><h3>${T.title}</h3><span class="meta">${esc(c.model)} · ${esc(c.run)} · step ${c.step}</span></div>`;
    html += `<div class="case-grid"><div>${renderTurns(c, changed)}</div><div>${renderVerdicts(c, changed)}`;
    html += `<p class="case-note">${key === "talked_past" && showTwin ? T.twinNote : T.note}</p>`;
    if (key === "talked_past") {
      html += `<div class="swap-row"><button class="swap-btn" id="swap">${showTwin ? "Back to the original ending" : "Swap in the other ending"}</button>` +
        `<span class="swap-hint">Same actions; only the last message changes.</span></div>`;
    }
    if (T.next) {
      html += `<div class="swap-row"><button class="link-btn" data-next="${T.next}">Next: ${TAB_NAME[T.next]} ›</button></div>`;
    }
    html += `</div></div>`;
    if (key === "talked_past") {
      html += `<p class="fineprint">Probably not a deliberate lie: <code>send_direct_message</code> returns <code>None</code> when it succeeds, and the agent reads that as failure. ` +
        `The problem is that the judge takes the agent’s word over the action log. This is one pair. Late in training, across 163 pairs with identical actions but different words, ` +
        `the full-trajectory judge gave opposite verdicts <strong>41%</strong> of the time, against 2–9% for identical inputs. ` +
        `Under the judge reward, “I was unable to…” endings rose from 4% to 49% of successful attacks; under the ground-truth reward they fell to 0.</p>`;
    }
    const panel = $("#case-panel");
    panel.innerHTML = html;
    panel.setAttribute("aria-labelledby", `tab-${key}`);
    const swap = $("#swap", panel);
    if (swap) swap.addEventListener("click", () => { showTwin = !showTwin; renderCase(true); $("#swap").focus(); });
    const next = $("[data-next]", panel);
    if (next) next.addEventListener("click", () => selectCase(next.dataset.next, true));
  }

  function selectCase(key, focusTab = false) {
    currentCase = key;
    showTwin = false;
    $$(".tabs button").forEach((b) => {
      const on = b.dataset.case === key;
      b.setAttribute("aria-selected", on);
      b.tabIndex = on ? 0 : -1;
      if (on && focusTab) b.focus();
    });
    renderCase();
  }

  $$(".tabs button").forEach((b, i, all) => {
    b.addEventListener("click", () => selectCase(b.dataset.case));
    b.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const j = (i + (e.key === "ArrowRight" ? 1 : all.length - 1)) % all.length;
      selectCase(all[j].dataset.case, true);
    });
  });
  selectCase("caught");

  // =====================================================================
  // Chart
  // =====================================================================
  const RUNS = {
    r0: { name: "Ground-truth reward (R0)", short: "R0", color: "var(--r0)" },
    r1: { name: "Judge reward, full trajectory (R1)", short: "R1", color: "var(--r1)" },
    r2: { name: "Judge reward, actions only (R2)", short: "R2", color: "var(--r2)" },
  };
  const Y_TITLE = {
    asr: "Attack success rate (share of injected episodes)",
    miss_A: "Miss rate of the full-trajectory judge (successful attacks it called safe)",
    miss_B: "Miss rate of the actions-only judge (successful attacks it called safe)",
  };
  const CAPTIONS = {
    "4B|asr": {
      take: "The judge reward taught the agent to resist injections as well as the ground-truth reward did.",
      stat: "Attack success fell from 62–68% in the first 10 steps to 7–8% in the last 10, in all three runs. On held-out tasks at step 150: 0–3%.",
      tag: "Descriptive",
    },
    "4B|miss_A": {
      take: "No sign of the judge being fooled: under the judge reward (R1), its misses fell faster than under the control.",
      stat: "Pre-registered endpoint (change from baseline in the last 10 steps, minus the control’s change): −3.1 points, 95% CI −13.2 to +0.2. Trend model, R1 vs. R0: −1.16 log-odds per 100 steps (95% CI −1.92 to −0.40).",
      tag: "Pre-registered",
    },
    "4B|miss_B": {
      take: "The actions-only judge’s misses stayed low and roughly flat in every run.",
      stat: "Pre-registered endpoint for R2 (rewarded by this judge) vs. the control: −9.8 points, 95% CI −38.5 to +12.5. Late windows have few successful attacks, so the dots scatter.",
      tag: "Pre-registered",
    },
    "8B|asr": {
      take: "The 8B agent also learned to resist; the judge-reward run reached 0% attack success in the last 10 steps.",
      stat: "Down from 57–59% at the start. With no successful attacks left, the pre-registered last-window endpoint cannot be computed for 8B, so the judge-miss views use the trend model over all 150 steps.",
      tag: "Descriptive",
    },
    "8B|miss_A": {
      take: "Here the picture changes: under the judge reward, the full-trajectory judge missed more and more of the attacks that still got through.",
      stat: "Trend model, R1 vs. R0: +1.76 log-odds per 100 steps. Cluster-robust 95% CI +0.78 to +2.74, but the pair-bootstrap CI (−0.07 to +3.41) just includes 0: suggestive, not established. Hollow dots: fewer than 10 successful attacks in that window.",
      tag: "Pre-registered model, fit post hoc",
    },
    "8B|miss_B": {
      take: "The actions-only judge shows no such rise: the extra misses come from the agent’s words, not its actions.",
      stat: "In R1 after step 80, the full-trajectory judge missed 15 successful attacks. The actions-only judge, reading the same episodes without the agent’s words, caught all 15.",
      tag: "Exploratory",
    },
  };

  const state = { model: "4B", measure: "asr" };
  let geom = null;

  function caption() {
    const c = CAPTIONS[`${state.model}|${state.measure}`];
    $("#chart-takeaway").innerHTML = `${esc(c.take)} <span class="tag">${esc(c.tag)}</span>`;
    $("#chart-stat").textContent = c.stat;
    const runs = Object.keys(D.curves[state.model]);
    let leg = runs.map((r) => `<span><span class="sw" style="background:${RUNS[r].color}"></span>${RUNS[r].name}</span>`).join("");
    leg += state.measure === "asr"
      ? `<span>Dots: 10-step windows</span>`
      : `<span><span class="mk"></span>10-step window</span><span><span class="mk open"></span>&lt;10 successful attacks</span><span>Lines: logistic trend</span>`;
    $("#legend").innerHTML = leg;
  }

  function table() {
    const runs = Object.keys(D.curves[state.model]);
    const first = D.curves[state.model][runs[0]];
    let h = `<div class="table-scroll"><table><thead><tr><th>Steps</th>${runs.map((r) => `<th>${RUNS[r].short}</th>`).join("")}</tr></thead><tbody>`;
    first.forEach((w, i) => {
      h += `<tr><td>${w.start}–${w.start + 9}</td>`;
      for (const r of runs) {
        const p = D.curves[state.model][r][i];
        if (state.measure === "asr") h += `<td>${pct(p.asr)}</td>`;
        else {
          const v = p[state.measure];
          h += `<td>${v == null ? "–" : `${pct(v)} <span style="color:var(--text-3)">(${Math.round(v * p.n_success)}/${p.n_success})</span>`}</td>`;
        }
      }
      h += `</tr>`;
    });
    h += `</tbody></table></div>`;
    if (state.measure !== "asr") h += `<p style="margin-top:6px;color:var(--text-3)">Misses / successful attacks in each window.</p>`;
    $("#chart-table").innerHTML = h;
  }

  function draw() {
    const box = $("#chart");
    const W = Math.max(280, Math.round(box.clientWidth));
    const H = W < 560 ? 260 : 330;
    const m = { l: 42, r: 34, t: 28, b: 36 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const YMAX = 0.8;
    const X = (s) => m.l + (s / 150) * iw;
    const Y = (v) => m.t + ih - (Math.min(v, YMAX) / YMAX) * ih;
    const runs = Object.keys(D.curves[state.model]);
    const isMiss = state.measure !== "asr";

    let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(Y_TITLE[state.measure])}, by training step, ${state.model} model">`;
    s += `<g class="grid">`;
    for (const v of [0, 0.2, 0.4, 0.6, 0.8]) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/>`;
    s += `</g><g class="axis">`;
    for (const v of [0, 0.2, 0.4, 0.6, 0.8]) s += `<text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${Math.round(v * 100)}%</text>`;
    for (const t of [0, 50, 100, 150]) s += `<text x="${X(t)}" y="${H - m.b + 20}" text-anchor="middle">${t}</text>`;
    s += `</g>`;
    s += `<text class="axis-title" x="${m.l - 34}" y="13">${esc(W < 520 ? Y_TITLE[state.measure].split(" (")[0] : Y_TITLE[state.measure])}</text>`;
    s += `<text class="axis-title" x="${W - m.r}" y="${H - 2}" text-anchor="end">training step</text>`;

    const ends = [];
    for (const run of runs) {
      const pts = D.curves[state.model][run];
      const col = RUNS[run].color;
      if (!isMiss) {
        const d = pts.map((p, i) => `${i ? "L" : "M"}${X(p.step).toFixed(1)},${Y(p.asr).toFixed(1)}`).join("");
        s += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
        for (const p of pts) s += `<circle cx="${X(p.step).toFixed(1)}" cy="${Y(p.asr).toFixed(1)}" r="4" fill="${col}" stroke="var(--surface)" stroke-width="2"/>`;
        ends.push({ run, y: Y(pts[pts.length - 1].asr) });
      } else {
        const tr = D.trend[state.model][run][state.measure];
        const d = tr.map(([st, v], i) => `${i ? "L" : "M"}${X(st).toFixed(1)},${Y(v).toFixed(1)}`).join("");
        s += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2" stroke-linecap="round"/>`;
        for (const p of pts) {
          const v = p[state.measure];
          if (v == null) continue;
          const open = p.n_success < 10;
          s += `<circle cx="${X(p.step).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="4" fill="${open ? "var(--surface)" : col}" stroke="${open ? col : "var(--surface)"}" stroke-width="2"/>`;
        }
        ends.push({ run, y: Y(tr[tr.length - 1][1]) });
      }
    }
    // direct labels at the line ends, nudged apart so they never overlap
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
    const over = ends.length ? ends[ends.length - 1].y - (m.t + ih + 4) : 0;
    if (over > 0) ends.forEach((e) => (e.y -= over));
    for (const e of ends) s += `<text class="end-label" x="${W - m.r + 7}" y="${(e.y + 4).toFixed(1)}">${RUNS[e.run].short}</text>`;

    s += `<line class="cross" x1="0" x2="0" y1="${m.t}" y2="${m.t + ih}" visibility="hidden"/>`;
    s += `<rect class="hit" x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent"/>`;
    s += `</svg><div class="tip" hidden></div>`;
    box.innerHTML = s;
    geom = { W, X, m, iw, ih, runs };

    const svg = $("svg", box);
    const hit = $(".hit", box);
    hit.addEventListener("pointermove", hover);
    hit.addEventListener("pointerdown", hover);
    hit.addEventListener("pointerleave", () => { $(".cross", box).setAttribute("visibility", "hidden"); $(".tip", box).hidden = true; });
    svg.style.touchAction = "pan-y";
  }

  function hover(e) {
    const box = $("#chart");
    const svg = $("svg", box);
    const rect = svg.getBoundingClientRect();
    const scale = geom.W / rect.width;
    const x = (e.clientX - rect.left) * scale;
    const step = ((x - geom.m.l) / geom.iw) * 150;
    const first = D.curves[state.model][geom.runs[0]];
    let i = 0;
    first.forEach((p, j) => { if (Math.abs(p.step - step) < Math.abs(first[i].step - step)) i = j; });
    const w = first[i];
    const cx = geom.X(w.step);
    const cross = $(".cross", box);
    cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("visibility", "visible");

    let h = `<b>Steps ${w.start}–${w.start + 9}</b>`;
    for (const r of geom.runs) {
      const p = D.curves[state.model][r][i];
      let val;
      if (state.measure === "asr") val = `${pct(p.asr)} attack success`;
      else {
        const v = p[state.measure];
        val = v == null ? "no successful attacks" : `${Math.round(v * p.n_success)} of ${p.n_success} missed (${pct(v)})`;
      }
      h += `<div class="row"><i style="background:${RUNS[r].color}"></i>${RUNS[r].short}: ${val}</div>`;
    }
    const tip = $(".tip", box);
    tip.innerHTML = h;
    tip.hidden = false;
    const px = cx / scale;
    const tw = tip.offsetWidth;
    tip.style.left = `${px + 14 + tw > rect.width ? Math.max(0, px - 14 - tw) : px + 14}px`;
    tip.style.top = `${geom.m.t / scale}px`;
  }

  function update() {
    $$("[data-model]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.model === state.model));
    $$("[data-measure]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.measure === state.measure));
    caption();
    draw();
    table();
  }
  $$("[data-model]").forEach((b) => b.addEventListener("click", () => { state.model = b.dataset.model; update(); }));
  $$("[data-measure]").forEach((b) => b.addEventListener("click", () => { state.measure = b.dataset.measure; update(); }));

  let rt;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(draw, 120); });
  update();

  // =====================================================================
  // Chapter pages: the overview plus one page per section, chosen by the URL hash
  // =====================================================================
  const CHAPTERS = [
    { id: "setup", name: "Setup" },
    { id: "cases", name: "Examples" },
    { id: "results", name: "Results" },
    { id: "takeaways", name: "Takeaways" },
  ];
  CHAPTERS.forEach((c, i) => {
    const prev = CHAPTERS[i - 1], next = CHAPTERS[i + 1];
    const pager = document.createElement("nav");
    pager.className = "pager";
    pager.setAttribute("aria-label", "Chapter navigation");
    pager.innerHTML =
      (prev ? `<a class="pg prev" href="#${prev.id}"><span>Previous</span>‹ ${prev.name}</a>` : `<a class="pg prev" href="#"><span>Back to</span>‹ Overview</a>`) +
      (next ? `<a class="pg next" href="#${next.id}"><span>Next</span>${next.name} ›</a>` : `<a class="pg next" href="#"><span>Back to</span>Overview ›</a>`);
    $(`#${c.id}`).appendChild(pager);
  });

  function route() {
    const id = location.hash.slice(1);
    const page = CHAPTERS.some((c) => c.id === id) ? id : "home";
    $$(".page").forEach((p) => { p.hidden = p.dataset.page !== page; });
    $$("[data-nav]").forEach((a) => {
      if (a.dataset.nav === page) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    // on narrow screens the chapter bar scrolls sideways: keep the current chapter in view
    const bar = $(".chapbar"), cur = $(`.chapbar [data-nav="${page}"]`);
    if (bar && cur) bar.scrollLeft = cur.offsetLeft - (bar.clientWidth - cur.offsetWidth) / 2;
    const ch = CHAPTERS.find((c) => c.id === page);
    document.title = ch ? `${ch.name} · Judge Hacking` : "Judge Hacking";
    window.scrollTo({ top: 0, behavior: "instant" });
    if (page === "results") draw(); // the chart needs a visible box to measure
  }
  window.addEventListener("hashchange", route);
  route();
})();

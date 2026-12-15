"use strict";
const PAGE = 1500;
const CTORS = { int32: Int32Array, uint8: Uint8Array, float32: Float32Array, float64: Float64Array };
const RUN_COLORS = ["#4C78A8", "#F58518", "#B279A2", "#54A24B", "#E45756", "#72B7B2", "#9D755D", "#79706E"];
const TABS = [["overview", "Overview"], ["tokens", "Per-token error"], ["sequences", "Sequences"], ["routing", "Expert routing"], ["hidden", "Hidden states"],
  ["explorer", "Token explorer"], ["worst", "Worst tokens"], ["metrics", "All metrics"], ["glossary", "Glossary"]];
const S = { dist: "full", tokens: "output", base: null, baseline: -1, tab: "overview", page: 0, highlight: -1,
  hiddenRuns: new Set(), sortCol: "oob", sortDir: -1,
  histView: "ccdf", bucketStat: "abs_mean", routerStat: "per_layer_exact", hiddenStat: "rel_l2_median", hiddenSub: "all", hiddenRun: "0", hiddenRows: "bucket", worstRun: 0, worstKind: "output" };
let H, A, PROMPT_MASK, BASES = [];
const dirty = new Set(), cache = new Map();
const $ = s => document.querySelector(s);

async function decode() {
  const el = $("#payload");
  let compressed;
  if (el.dataset.src) {
    $("#sub").textContent = `Loading ${el.dataset.src}…`;
    const resp = await fetch(el.dataset.src);
    if (!resp.ok) throw new Error(`fetch ${el.dataset.src}: ${resp.status}; serve this directory over HTTP`);
    compressed = await resp.blob();
  } else {
    const raw = atob(el.textContent.trim()), bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    compressed = new Blob([bytes]);
  }
  const stream = compressed.stream().pipeThrough(new DecompressionStream("gzip"));
  const buf = await new Response(stream).arrayBuffer();
  const hlen = new DataView(buf).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
  const base = 4 + hlen, arrays = {};
  for (const [name, a] of Object.entries(header.arrays))
    arrays[name] = new CTORS[a.dtype](buf, base + a.offset, a.length);
  return [header, arrays];
}

// ---------- formatting ----------
const isNum = x => typeof x === "number" && Number.isFinite(x);
const fmt = (x, p = 3) => !isNum(x) ? "–" : x === 0 ? "0" :
  (Math.abs(x) < 1e-3 || Math.abs(x) >= 1e5) ? x.toExponential(p - 1) : String(+x.toPrecision(p));
const fmtS = x => isNum(x) && x > 0 ? "+" + fmt(x) : fmt(x);
const pct = x => !isNum(x) ? "–" : fmt(100 * x) + "%";
const int = x => !isNum(x) ? "–" : Math.round(x).toLocaleString("en-US");
const fmtF = f => !isNum(f) ? "–" : (f >= 10 ? f.toFixed(0) : f >= 2 ? f.toFixed(1) : f.toFixed(2)) + "×";
const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const visible = s => esc(s).replace(/\n/g, "↵\n").replace(/\t/g, "→");
const tok = id => H.vocab[id] ?? `<${id}>`;
const off = i => A.offsets[i];
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const info = t => `<i class="i" data-tip="${esc(t)}">?</i>`;

// ---------- data access ----------
const runK = r => (H.runs[r] && H.runs[r].metrics.top_k) || null;
const anyTopK = () => H.runs.some((_, r) => runK(r));
const firstK = () => { for (let r = 0; r < H.runs.length; r++) if (runK(r)) return runK(r); return null; };
const runName = r => H.runs[r].name;
const runColor = r => r < RUN_COLORS.length ? RUN_COLORS[r] : `hsl(${Math.round((r * 137.508) % 360)}, 58%, 48%)`;
const allRunIdx = () => H.runs.map((_, r) => r);
const runIdx = () => {
  const vis = allRunIdx().filter(r => !S.hiddenRuns.has(r) && (!S.base || H.runs[r].metrics.modes[S.base]));
  return vis.length ? vis : allRunIdx().filter(r => !S.base || H.runs[r].metrics.modes[S.base]);
};
const hasBase = () => S.baseline >= 0 && runIdx().includes(S.baseline);
function modeOf(r, dist = S.dist) {
  const k = runK(r), m = `${S.base}_top${k}`;
  return dist === "topk" && k && H.runs[r].modes[m] ? m : S.base;
}
const MM = (r, mode = modeOf(r)) => H.runs[r].metrics.modes[mode];
const isTop = mode => /_top\d+$/.test(mode);
const modeLabel = mode => { const m = mode.match(/^(.*)_top(\d+)$/); return m ? `top-${m[2]} renormalized · ${m[1]}` : `full softmax · ${mode}`; };
const distWord = r => isTop(modeOf(r)) ? `top-${runK(r)}` : "full-softmax";
const lpS = (r, mode = modeOf(r)) => A[`r${r}.${mode}.lp_s`];
const lpT = (r, mode = modeOf(r)) => A[`r${r}.${H.runs[r].modes[mode].trainer_key}.lp_t`];
const entT = (r, mode = modeOf(r)) => A[`r${r}.${H.runs[r].modes[mode].trainer_key}.ent_t`];
const routerArr = (r, mode = modeOf(r)) => A[`r${r}.${mode}.router`];
const tokenLabel = () => S.tokens === "output" ? "OUTPUT tokens" : "PROMPT / env tokens";
const BAND = () => H.runs[0].metrics.band;

// ---------- cues ----------
function cue(v, b, higherBetter = false) {
  if (!isNum(v) || !isNum(b)) return null;
  const a = higherBetter ? 1 - v : v, c = higherBetter ? 1 - b : b;
  if (c <= 1e-12) return a <= 1e-12 ? { cls: "good", text: "= baseline" } : { cls: "bad", text: "baseline: 0" };
  const f = a / c;
  return { cls: f <= 1.25 ? "good" : f <= 2 ? "warn" : "bad", f, text: `${fmtF(f)} baseline` };
}
const chip = c => c ? `<span class="chip ${c.cls}">${esc(c.text)}</span>` : "";

// ---------- canvas chart helpers ----------
function chartBase(cv, height, pad) {
  const w = Math.max(320, cv.parentElement.clientWidth || 600), dpr = window.devicePixelRatio || 1;
  cv.style.height = height + "px"; cv.width = Math.round(w * dpr); cv.height = Math.round(height * dpr);
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.font = "11.5px system-ui, -apple-system, Segoe UI, sans-serif"; ctx.textBaseline = "middle";
  cv._hits = [];
  return [ctx, { l: pad.l, r: w - pad.r, t: pad.t, b: height - pad.b, w, h: height }];
}
function niceTicks(lo, hi, n = 5) {
  if (!(hi > lo)) hi = lo + 1;
  const step0 = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(step0)), q = step0 / mag;
  const step = (q < 1.5 ? 1 : q < 3 ? 2 : q < 7 ? 5 : 10) * mag, out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}
function gridY(ctx, P, ticks, Y, f) {
  ctx.textAlign = "right";
  for (const t of ticks) {
    const y = Math.round(Y(t)) + 0.5;
    ctx.strokeStyle = css("--grid"); ctx.beginPath(); ctx.moveTo(P.l, y); ctx.lineTo(P.r, y); ctx.stroke();
    ctx.fillStyle = css("--muted"); ctx.fillText(f(t), P.l - 7, y);
  }
}
function gridX(ctx, P, ticks, X, f, lines = true) {
  ctx.textAlign = "center";
  for (const t of ticks) {
    const x = Math.round(X(t)) + 0.5;
    if (lines) { ctx.strokeStyle = css("--grid"); ctx.beginPath(); ctx.moveTo(x, P.t); ctx.lineTo(x, P.b); ctx.stroke(); }
    ctx.fillStyle = css("--muted"); ctx.fillText(f(t), x, P.b + 13);
  }
}
function axisLabels(ctx, P, xl, yl) {
  ctx.fillStyle = css("--muted"); ctx.textAlign = "center";
  if (xl) ctx.fillText(xl, (P.l + P.r) / 2, P.h - 9);
  if (yl) { ctx.save(); ctx.translate(13, (P.t + P.b) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(yl, 0, 0); ctx.restore(); }
  ctx.strokeStyle = css("--axis"); ctx.beginPath(); ctx.moveTo(P.l + 0.5, P.t); ctx.lineTo(P.l + 0.5, P.b + 0.5); ctx.lineTo(P.r, P.b + 0.5); ctx.stroke();
}
const legendHTML = items => `<div class="legend">${items.map(([name, color, shape]) =>
  `<span><span class="${shape || "sw"}" style="background:${color}"></span>${esc(name)}</span>`).join("")}</div>`;
const runLegend = (rs = runIdx()) => legendHTML(rs.map(r => [r === S.baseline ? `${runName(r)} (baseline)` : runName(r), runColor(r)]));

function barChart(cv, o) {
  const [ctx, P] = chartBase(cv, o.height || 250, { l: 62, r: 14, t: 14, b: o.sub ? 58 : 44 });
  const f = o.fmtV || fmt, vals = o.series.flatMap(s => s.values).filter(isNum);
  if (!vals.length) { ctx.fillStyle = css("--muted"); ctx.textAlign = "center"; ctx.fillText("no data", P.w / 2, P.h / 2); return; }
  let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
  if (hi === lo) hi = lo + 1;
  const ticks = niceTicks(lo, hi, 5), step = ticks.length > 1 ? ticks[1] - ticks[0] : 1;
  if (ticks[ticks.length - 1] < hi - 1e-12) ticks.push(+(ticks[ticks.length - 1] + step).toPrecision(12));
  if (ticks[0] > lo + 1e-12) ticks.unshift(+(ticks[0] - step).toPrecision(12));
  lo = Math.min(lo, ticks[0]); hi = Math.max(hi, ticks[ticks.length - 1]);
  const Y = v => P.b - (v - lo) / (hi - lo) * (P.b - P.t);
  gridY(ctx, P, ticks, Y, f);
  const nc = o.cats.length, gw = (P.r - P.l) / nc, ns = o.series.length, bw = Math.min(30, gw * 0.74 / ns);
  o.cats.forEach((c, i) => {
    const cx = P.l + gw * (i + 0.5);
    ctx.fillStyle = css("--fg"); ctx.textAlign = "center"; ctx.fillText(c, cx, P.b + 14);
    if (o.sub) { ctx.fillStyle = css("--faint"); ctx.fillText(o.sub[i], cx, P.b + 28); }
    o.series.forEach((s, k) => {
      const v = s.values[i], x = cx - ns * bw / 2 + k * bw;
      cv._hits.push({ x0: x, x1: x + bw, y0: P.t, y1: P.b,
        html: `<b>${esc(s.name)}</b><br>${esc(o.catTip ? o.catTip[i] : c)}<br>${esc(o.yLabel)}: <b>${f(v)}</b>${s.extra ? s.extra[i] : ""}` });
      if (!isNum(v)) return;
      const y0 = Y(0), y1 = Y(v);
      ctx.fillStyle = s.color; ctx.fillRect(x + 1.5, Math.min(y0, y1), bw - 3, Math.max(1, Math.abs(y1 - y0)));
    });
  });
  if (lo < 0) { ctx.strokeStyle = css("--axis"); ctx.beginPath(); ctx.moveTo(P.l, Math.round(Y(0)) + .5); ctx.lineTo(P.r, Math.round(Y(0)) + .5); ctx.stroke(); }
  axisLabels(ctx, P, o.xLabel, o.yLabel);
}

function lineChart(cv, o) {
  const [ctx, P] = chartBase(cv, o.height || 280, { l: 62, r: 16, t: 14, b: 44 });
  const X = x => P.l + (x - o.xr[0]) / (o.xr[1] - o.xr[0]) * (P.r - P.l);
  const Y = y => P.b - (Math.max(o.yr[0], Math.min(o.yr[1], y)) - o.yr[0]) / (o.yr[1] - o.yr[0]) * (P.b - P.t);
  gridY(ctx, P, o.yTicks, Y, o.yFmt); gridX(ctx, P, o.xTicks, X, o.xFmt);
  if (o.vlines) for (const [x, color, label] of o.vlines) {
    ctx.strokeStyle = color; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(X(x), P.t); ctx.lineTo(X(x), P.b); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = color; ctx.textAlign = "left"; ctx.fillText(label, X(x) + 4, P.t + 6);
  }
  for (const s of o.series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.beginPath();
    let pen = false;
    s.ys.forEach((y, i) => {
      if (!isNum(y)) { pen = false; return; }
      pen ? ctx.lineTo(X(o.xs[i]), Y(y)) : ctx.moveTo(X(o.xs[i]), Y(y)); pen = true;
    });
    ctx.stroke(); ctx.lineWidth = 1;
    if (o.dots) { ctx.fillStyle = s.color; s.ys.forEach((y, i) => { if (isNum(y)) { ctx.beginPath(); ctx.arc(X(o.xs[i]), Y(y), 2.5, 0, 7); ctx.fill(); } }); }
  }
  o.xs.forEach((x, i) => {
    const xa = i ? (X(o.xs[i - 1]) + X(x)) / 2 : P.l, xb = i < o.xs.length - 1 ? (X(x) + X(o.xs[i + 1])) / 2 : P.r;
    cv._hits.push({ x0: xa, x1: xb, y0: P.t, y1: P.b, html: o.hover(i) });
  });
  axisLabels(ctx, P, o.xLabel, o.yLabel);
}

// ---------- tooltip ----------
function showTip(ev, html) {
  const el = $("#tip"); el.innerHTML = html; el.style.display = "block";
  const w = el.offsetWidth, h = el.offsetHeight;
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + w > innerWidth - 8) x = ev.clientX - w - 14;
  if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
  el.style.left = Math.max(4, x) + "px"; el.style.top = Math.max(4, y) + "px";
}
const hideTip = () => { $("#tip").style.display = "none"; };
function hitAt(cv, ev) {
  const rect = cv.getBoundingClientRect(), x = ev.clientX - rect.left, y = ev.clientY - rect.top;
  return (cv._hits || []).find(h => x >= h.x0 && x <= h.x1 && y >= h.y0 && y <= h.y1);
}
document.addEventListener("mousemove", ev => {
  const cv = ev.target.closest && ev.target.closest("canvas.chart");
  if (cv) {
    const h = hitAt(cv, ev);
    cv.style.cursor = h && h.click ? "pointer" : (cv.id === "posPlot" ? "crosshair" : "default");
    return h ? showTip(ev, h.html) : hideTip();
  }
  const t = ev.target.closest && ev.target.closest("[data-tip]");
  if (t) return showTip(ev, esc(t.dataset.tip));
  if (!(ev.target.closest && ev.target.closest(".tokens"))) hideTip();
});
document.addEventListener("click", ev => {
  const cv = ev.target.closest && ev.target.closest("canvas.chart");
  if (!cv) return;
  const h = hitAt(cv, ev);
  if (h && h.click) h.click();
});

// ---------- global controls ----------
function makeSeg(el, key, options) {
  el.innerHTML = options.map(([v, label, tip]) => `<button data-v="${esc(v)}"${tip ? ` title="${esc(tip)}"` : ""}>${esc(label)}</button>`).join("");
  const sync = () => el.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.v === String(S[key])));
  el.onclick = ev => { const b = ev.target.closest("button"); if (!b) return; S[key] = b.dataset.v; sync(); changed(); };
  sync();
}
function setupControls() {
  BASES = [...new Set(H.runs.flatMap(r => Object.keys(r.metrics.modes)).filter(m => !isTop(m)))];
  S.base = BASES.includes("prefill") ? "prefill" : BASES[0];
  if (anyTopK()) {
    const ks = [...new Set(runIdx().map(runK).filter(Boolean))];
    S.dist = "topk";
    $("#ctlDist").hidden = false;
    makeSeg($("#segDist"), "dist", [["topk", `Top-${ks.join("/")} (as sampled)`, "Truncated to the k most likely tokens and renormalized: what the RL importance ratio sees"], ["full", "Full softmax"]]);
  }
  makeSeg($("#segTokens"), "tokens", [["output", "Output (policy)"], ["prompt", "Prompt / env"]]);
  if (BASES.length > 1) { $("#ctlBase").hidden = false; makeSeg($("#segBase"), "base", BASES.map(b => [b, b])); }
  const sel = $("#baselineSel");
  if (H.runs.length > 1) {
    $("#ctlBaseline").hidden = false;
    const bi = H.runs.findIndex(r => /bf16/i.test(r.name));
    S.baseline = bi >= 0 ? bi : -1;
    sel.innerHTML = `<option value="-1">None (absolute)</option>` +
      allRunIdx().map(r => `<option value="${r}">${esc(runName(r))}</option>`).join("");
    sel.value = String(S.baseline);
    sel.onchange = () => { S.baseline = +sel.value; changed(); };
    const bar = $("#runBar");
    bar.hidden = false;
    const drawBar = () => {
      bar.innerHTML = `<span class="rlab">Runs (${runIdx().length}/${H.runs.length}):</span>` +
        allRunIdx().map(r => {
          const off = S.hiddenRuns.has(r);
          return `<button class="rpill${off ? " off" : ""}" data-r="${r}" style="--rc:${runColor(r)}"><span class="sw"></span>${esc(runName(r))}</button>`;
        }).join("");
    };
    bar.onclick = ev => {
      const b = ev.target.closest("button[data-r]");
      if (!b) return;
      const r = +b.dataset.r;
      if (S.hiddenRuns.has(r)) S.hiddenRuns.delete(r);
      else if (H.runs.length - S.hiddenRuns.size > 1) S.hiddenRuns.add(r);
      drawBar();
      changed(false);
    };
    drawBar();
  } else {
    S.baseline = -1;
  }
  $("#themeBtn").onclick = () => {
    const root = document.documentElement;
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    changed(false);
  };
}
function changed(resetExplorer = true) {
  for (const [id] of TABS) dirty.add(id);
  if (resetExplorer) explorerTrajOptions();
  renderNote();
  render(S.tab);
}
function renderNote() {
  const el = $("#distNote");
  let h = "";
  if (anyTopK()) {
    if (S.dist === "topk") {
      const counts = runIdx().map(r => {
        const o = MM(r)[S.tokens];
        return `<b>${esc(runName(r))}</b> ${int(o.num_outside_topk_sampler)} / ${int(o.num_outside_topk_trainer)}`;
      }).join(" · ");
      h = `Showing <b>top-${firstK() || "k"} renormalized</b> distributions. Rollouts sample from each position's k most likely tokens,
        so the RL importance ratio compares these truncated, renormalized distributions.
        ${tokenLabel()} outside top-k (sampler / trainer): ${counts}. Those tokens have an undefined Δ: they are left out of token
        statistics and count as 0 in sequence ratios.`;
    } else {
      h = `Showing <b>full-softmax</b> distributions (no truncation). Rollouts sample with top-k; switch Distribution to
        <i>Top-k</i> to see what the RL importance ratio sees.`;
    }
  }
  if (S.tokens === "prompt")
    h += `${h ? "<br>" : ""}Token metrics now use <b>PROMPT / env</b> tokens (not trained on). Sequence rejection and the error
      breakdowns are defined over OUTPUT tokens only and do not change.`;
  el.innerHTML = h;
}

function setupNav() {
  const nav = $("#nav");
  const hasRouter = H.runs.some(r => Object.values(r.metrics.modes).some(m => m.router));
  const hasHidden = H.runs.some(r => r.metrics.hidden_states);
  const visibleTabs = TABS.filter(([id]) => (id !== "routing" || hasRouter) && (id !== "hidden" || hasHidden));
  nav.innerHTML = visibleTabs.map(([id, label]) => `<button data-tab="${id}">${label}</button>`).join("");
  nav.onclick = ev => { const b = ev.target.closest("button"); if (b) showTab(b.dataset.tab); };
  const want = location.hash.slice(1);
  showTab(visibleTabs.some(([id]) => id === want) ? want : "overview");
}
function showTab(id) {
  S.tab = id;
  history.replaceState(null, "", "#" + id);
  for (const b of document.querySelectorAll("#nav button")) b.classList.toggle("on", b.dataset.tab === id);
  for (const s of document.querySelectorAll("section.tab")) s.classList.toggle("on", s.id === id);
  hideTip();
  render(id);
}
const RENDER = {};
function render(id) {
  if (!dirty.has(id)) return;
  dirty.delete(id);
  RENDER[id]();
}

// ---------- overview ----------
function runCard(r) {
  const hb = hasBase(), b = hb ? S.baseline : -1, m = MM(r), mb = hb ? MM(b) : null;
  const o = m[S.tokens], ob = mb ? mb[S.tokens] : null, s = m.sequence, sb = mb ? mb.sequence : null;
  const isB = hb && r === b;
  const c = (v, w, higher) => (!hb || isB) ? "" : chip(cue(v, w, higher));
  const rej = s.num_below + s.num_above;
  const row = (k, tip, v, cueHTML) => `<span class="k">${k}${info(tip)}</span><span class="v num">${v}</span><span>${cueHTML}</span>`;
  let kv = `<span class="sect">Per token · ${tokenLabel()}</span>`;
  kv += row("Mean |Δ|", "Average absolute logprob difference |logp_sampler − logp_trainer| per token (nats).", fmt(o.abs_mean), c(o.abs_mean, ob && ob.abs_mean));
  kv += row("p99.9 |Δ|", "99.9th percentile of |Δ|: the size of the worst 1-in-1000 token mismatch.", fmt(o.abs_p999), c(o.abs_p999, ob && ob.abs_p999));
  kv += row("Top-1 flip rate", "Share of positions where sampler and trainer disagree on the most likely next token.", pct(o.top1_flip_rate), c(o.top1_flip_rate, ob && ob.top1_flip_rate));
  kv += row("Tokens outside band", "Share of tokens whose own ratio exp(−Δ) is outside the TIS band. Much stricter than the sequence test, so usually large.", pct(o.per_token_oob), c(o.per_token_oob, ob && ob.per_token_oob));
  if (isTop(modeOf(r)))
    kv += row("Outside top-k (s / t)", "Tokens in the trajectory that are not among the sampler's / trainer's top-k at their position; under top-k sampling they could not have been sampled.",
      `${int(o.num_outside_topk_sampler)} / ${int(o.num_outside_topk_trainer)}`, "");
  if (m.router) {
    kv += `<span class="sect">MoE routing</span>`;
    kv += row("Expert set agreement", "Share of (token, MoE layer) pairs where sampler and trainer route to exactly the same set of experts.",
      pct(m.router.mean_exact), c(m.router.mean_exact, mb && mb.router && mb.router.mean_exact, true));
  }
  const heroColor = rej ? ((!hb || isB) ? "var(--bad)" : `var(--${(cue(s.is_oob_ratio, sb && sb.is_oob_ratio) || { cls: "fg" }).cls})`) : "var(--good)";
  return `<div class="card runcard" style="--rc:${runColor(r)}">
    <div class="name">${esc(runName(r))}${isB ? `<span class="chip base">baseline</span>` : ""}</div>
    <div class="meta">sampler <span class="mono">${esc(H.runs[r].sampler)}</span> · trainer <span class="mono">${esc(H.runs[r].trainer)}</span> · ${distWord(r)}</div>
    <div class="hero">
      <div class="lab">Sequences rejected by seq-mask-TIS${info("Share of trajectories whose sequence importance ratio g = exp(mean over OUTPUT tokens of logp_trainer − logp_sampler) falls outside the band; the RL loss masks them out. The most direct measure of training impact.")}</div>
      <div class="row"><span class="big num" style="color:${heroColor}">${pct(s.is_oob_ratio)}</span>
        <span class="small num">${rej} of ${s.num_sequences} · ${s.num_below} below, ${s.num_above} above</span>${c(s.is_oob_ratio, sb && sb.is_oob_ratio)}</div>
    </div>
    <div class="kv">${kv}</div></div>`;
}
function hiddenFinalRelL2(r) {
  const h = H.runs[r].metrics.hidden_states;
  if (!h || !h.points || !h.points.length) return NaN;
  const fin = h.points.find(p => p.point === "final_norm") || h.points[h.points.length - 1];
  return fin ? fin.rel_l2_median : NaN;
}
function summaryMatrix() {
  const rs = runIdx(), hb = hasBase(), b = hb ? S.baseline : -1, mb = hb ? MM(b) : null;
  const anyRouter = rs.some(r => MM(r).router);
  const anyHidden = rs.some(r => isNum(hiddenFinalRelL2(r)));
  const cols = [
    ["name", "Run", true, r => runName(r)],
    ["oob", "TIS OOB", false, r => MM(r).sequence.is_oob_ratio],
    ["mean", "Mean |Δ|", false, r => MM(r)[S.tokens].abs_mean],
    ["p99", "p99 |Δ|", false, r => MM(r)[S.tokens].abs_p99],
    ["p999", "p99.9 |Δ|", false, r => MM(r)[S.tokens].abs_p999],
    ["flip", "Top-1 flip", false, r => MM(r)[S.tokens].top1_flip_rate],
    ...(anyRouter ? [["router", "Router exact", false, r => (MM(r).router || {}).mean_exact]] : []),
    ...(anyHidden ? [["hidden", "Final hidden rel L2", false, r => hiddenFinalRelL2(r)]] : []),
  ];
  const sortDef = cols.find(c => c[0] === S.sortCol) || cols[1];
  const sorted = [...rs].sort((ra, rb) => {
    const va = sortDef[3](ra), vb = sortDef[3](rb);
    if (typeof va === "string") return S.sortDir * va.localeCompare(vb);
    const na = isNum(va) ? va : -Infinity, nb = isNum(vb) ? vb : -Infinity;
    return S.sortDir * (na - nb);
  });
  const relBadge = (r, v, bv, higher = false) => {
    if (!hb || r === b) return "";
    const cq = cue(v, bv, higher);
    return cq && isNum(cq.f) ? ` <span class="chip ${cq.cls}">${fmtF(cq.f)}</span>` : "";
  };
  const th = ([id, lab, left]) => {
    const on = S.sortCol === id, arrow = on ? (S.sortDir > 0 ? " ▲" : " ▼") : "";
    return `<th class="${left ? "l " : ""}sort${on ? " on" : ""}" data-sort="${id}">${lab}${arrow}</th>`;
  };
  const body = sorted.map(r => {
    const m = MM(r), o = m[S.tokens], s = m.sequence, rej = s.num_below + s.num_above;
    const isB = hb && r === b;
    const hVal = hiddenFinalRelL2(r), hBase = hb ? hiddenFinalRelL2(b) : NaN;
    return `<tr>
      <td class="l"><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${runColor(r)};margin-right:7px"></span><b>${esc(runName(r))}</b>${isB ? ` <span class="chip base">baseline</span>` : ""}<span class="matrix-sub">${esc(H.runs[r].sampler)} · ${esc(H.runs[r].trainer)} · ${distWord(r)}</span></td>
      <td class="num"><b style="color:${rej ? "var(--bad)" : "var(--good)"}">${pct(s.is_oob_ratio)}</b> <span class="muted">(${rej}/${s.num_sequences})</span>${relBadge(r, s.is_oob_ratio, mb && mb.sequence.is_oob_ratio)}</td>
      <td class="num">${fmt(o.abs_mean)}${relBadge(r, o.abs_mean, mb && mb[S.tokens].abs_mean)}</td>
      <td class="num">${fmt(o.abs_p99)}${relBadge(r, o.abs_p99, mb && mb[S.tokens].abs_p99)}</td>
      <td class="num">${fmt(o.abs_p999)}${relBadge(r, o.abs_p999, mb && mb[S.tokens].abs_p999)}</td>
      <td class="num">${pct(o.top1_flip_rate)}${relBadge(r, o.top1_flip_rate, mb && mb[S.tokens].top1_flip_rate)}</td>
      ${anyRouter ? `<td class="num">${m.router ? pct(m.router.mean_exact) : "–"}${relBadge(r, m.router && m.router.mean_exact, mb && mb.router && mb.router.mean_exact, true)}</td>` : ""}
      ${anyHidden ? `<td class="num">${fmt(hVal)}${relBadge(r, hVal, hBase)}</td>` : ""}
    </tr>`;
  }).join("");
  const band = BAND();
  return `<div class="card"><h2>Run comparison</h2>
    <p class="desc">${tokenLabel()} · seq-mask-TIS band [${band.ratio_min}, ${band.ratio_max}]${hb ? ` · multipliers relative to <b>${esc(runName(b))}</b>` : " · absolute metrics (pick a Baseline above for relative multipliers)"}. Click any column header to sort.</p>
    <div class="tscroll full"><table class="t" id="ovMatrix"><thead><tr>${cols.map(th).join("")}</tr></thead><tbody>${body}</tbody></table></div></div>`;
}
function gatesTable() {
  const gates = H.runs.flatMap((r, i) => (r.metrics.gates || []).map(g => [i, g]));
  if (!gates.length) return "";
  return `<div class="card"><h2>Gates</h2><p class="desc">Pass / fail checks passed to compare (<span class="mono">--gate</span>);
    an <span class="mono">x</span> threshold is relative to the control run.</p><div class="tscroll"><table class="t"><thead><tr><th class="l">Run</th>
    <th class="l">Gate</th><th>Actual</th><th>Threshold</th><th>Result</th></tr></thead><tbody>` +
    gates.map(([r, g]) => `<tr><td class="l">${esc(runName(r))}</td><td class="l mono">${esc(g.gate)}</td><td>${fmt(g.actual)}</td>
      <td>${fmt(g.threshold)}</td><td><span class="chip ${g.passed ? "good" : "bad"}">${g.passed ? "PASS" : "FAIL"}</span></td></tr>`).join("") +
    `</tbody></table></div></div>`;
}
RENDER.overview = () => {
  const band = BAND(), rs = runIdx();
  $("#overview").innerHTML = summaryMatrix() +
    (rs.length <= 4 ? `<div class="grid runcards">${rs.map(runCard).join("")}</div>` : "") +
    `<div class="card"><h2>Per-sequence importance ratio</h2>
      <p class="desc">One dot per trajectory: the log of its sequence importance ratio g, averaged over OUTPUT tokens. Dots inside the shaded
        band [${band.ratio_min}, ${band.ratio_max}] are kept by seq-mask-TIS; red dots are masked out of the loss. Click a dot to open the trajectory.</p>
      ${legendHTML([["kept (run color)", css("--faint"), "dot"], ["rejected (outside band)", css("--bad"), "dot"], ["TIS band", css("--band")]])}
      <canvas id="ovStrip" class="chart"></canvas></div>` + gatesTable();
  const mat = $("#ovMatrix");
  if (mat) mat.querySelector("thead").onclick = ev => {
    const th = ev.target.closest("th[data-sort]");
    if (!th) return;
    const col = th.dataset.sort;
    if (S.sortCol === col) S.sortDir *= -1;
    else { S.sortCol = col; S.sortDir = col === "name" ? 1 : -1; }
    dirty.add("overview");
    render("overview");
  };
  drawStrip($("#ovStrip"));
};

// ---------- sequences ----------
function drawStrip(cv) {
  const rs = runIdx(), band = BAND(), lo = Math.log(band.ratio_min), hi = Math.log(band.ratio_max);
  const rowH = 44, [ctx, P] = chartBase(cv, rs.length * rowH + 62, { l: 150, r: 110, t: 22, b: 40 });
  const c = Math.max(1e-6, (hi - lo) / 2), sl = x => Math.sign(x) * Math.log10(1 + Math.abs(x) / c);
  const vals = rs.flatMap(r => MM(r).sequence.per_sequence.map(p => p.log_ratio)).filter(isNum);
  const vmax = Math.max(hi * 3, -lo * 3, ...vals.map(Math.abs)) * 1.08;
  const L = sl(-vmax), R = sl(vmax), X = v => P.l + (sl(v) - L) / (R - L) * (P.r - P.l);
  ctx.fillStyle = css("--band"); ctx.fillRect(X(lo), P.t, X(hi) - X(lo), P.b - P.t);
  const ticks = [0];
  for (let e = Math.floor(Math.log10(c)); 10 ** e <= vmax; e++) for (const m of [1, 2, 5]) { const v = m * 10 ** e; if (v <= vmax && v > c * 1.2) ticks.push(v, -v); }
  const tks = ticks.length > 14 ? ticks.filter(v => v === 0 || Math.abs(Math.log10(Math.abs(v)) % 1) < 1e-9) : ticks;
  gridX(ctx, P, tks, X, v => fmt(v, 2));
  ctx.strokeStyle = css("--good"); ctx.setLineDash([3, 3]);
  for (const v of [lo, hi]) { ctx.beginPath(); ctx.moveTo(X(v), P.t); ctx.lineTo(X(v), P.b); ctx.stroke(); }
  ctx.setLineDash([]); ctx.fillStyle = css("--good"); ctx.textAlign = "right"; ctx.fillText(`g = ${band.ratio_min}`, X(lo) - 4, P.t - 9);
  ctx.textAlign = "left"; ctx.fillText(`${band.ratio_max}`, X(hi) + 4, P.t - 9);
  rs.forEach((r, k) => {
    const y0 = P.t + k * rowH, yc = y0 + rowH / 2, seq = MM(r).sequence;
    if (k) { ctx.strokeStyle = css("--grid"); ctx.beginPath(); ctx.moveTo(P.l - 140, y0 + .5); ctx.lineTo(P.r + 100, y0 + .5); ctx.stroke(); }
    ctx.fillStyle = runColor(r); ctx.fillRect(P.l - 144, yc - 5, 4, 10);
    ctx.fillStyle = css("--fg"); ctx.textAlign = "left"; ctx.fillText(runName(r).slice(0, 20), P.l - 134, yc);
    const rej = seq.num_below + seq.num_above;
    ctx.fillStyle = rej ? css("--bad") : css("--muted"); ctx.fillText(`${rej} / ${seq.num_sequences} rejected`, P.r + 10, yc);
    seq.per_sequence.forEach((p, j) => {
      if (!isNum(p.log_ratio)) return;
      const jit = (((j * 2654435761) >>> 0) % 1000) / 1000 - 0.5, x = X(p.log_ratio), y = yc + jit * rowH * 0.55;
      const out = p.below || p.above;
      ctx.beginPath(); ctx.arc(x, y, 4.5, 0, 7);
      ctx.fillStyle = out ? css("--bad") : runColor(r); ctx.globalAlpha = out ? 0.95 : 0.7; ctx.fill(); ctx.globalAlpha = 1;
      ctx.strokeStyle = css("--surface"); ctx.stroke();
      const ti = H.dataset.ids.indexOf(p.id);
      cv._hits.push({ x0: x - 6, x1: x + 6, y0: y - 6, y1: y + 6,
        html: `<b>${esc(p.id)}</b> · ${esc(runName(r))}<br>${int(p.num_output_tokens)} OUTPUT tokens<br>log g = ${fmtS(p.log_ratio)} · g = ${Math.exp(p.log_ratio).toFixed(5)}<br>${out ? `<span class="bad-t">rejected (${p.below ? "below" : "above"} band)</span>` : `<span class="good-t">kept</span>`}<br><span class="muted">click to open in the explorer</span>`,
        click: () => openTraj(r, ti, -1) });
    });
  });
  axisLabels(ctx, P, "log g = mean(logp_trainer − logp_sampler) over OUTPUT tokens   (symmetric log scale)", "");
}
const lengthLabels = edges => [`< ${int(edges[0])}`, ...edges.slice(1).map((e, i) => `${int(edges[i])}–${int(e)}`), `≥ ${int(edges[edges.length - 1])}`];
RENDER.sequences = () => {
  const rs = runIdx(), band = BAND(), refR = hasBase() ? S.baseline : rs[0];
  const edges = MM(refR).sequence.length_edges, labels = lengthLabels(edges);
  let h = `<div class="card"><h2>Per-sequence importance ratio</h2>
    <p class="desc">Each dot is one trajectory's log g (mean of logp<sub>trainer</sub> − logp<sub>sampler</sub> over its OUTPUT tokens; tokens with
    undefined Δ count as 0). seq-mask-TIS keeps a trajectory when g ∈ [${band.ratio_min}, ${band.ratio_max}] (shaded). Dots left of the band mean
    the sampler assigned higher probability than the trainer. Click a dot to open it.</p>
    ${legendHTML([["kept (run color)", css("--faint"), "dot"], ["rejected (outside band)", css("--bad"), "dot"], ["TIS band", css("--band")]])}
    <canvas id="seqStrip" class="chart"></canvas></div>`;
  h += `<div><div class="card"><h2>Rejected share by trajectory length</h2>
    <p class="desc">Share of trajectories outside the band, grouped by number of OUTPUT tokens. Longer sequences average over more tokens, so a
    small systematic bias weighs more there.</p>${runLegend()}<canvas id="lenBars" class="chart"></canvas>
    <div class="tscroll" style="margin-top:12px"><table class="t"><thead><tr><th class="l">Run</th>${labels.map(l => `<th>${l}</th>`).join("")}</tr></thead><tbody>` +
    rs.map(r => `<tr><td class="l">${esc(runName(r))}</td>${MM(r).sequence.by_length.map(x => `<td>${pct(x.is_oob_ratio)} <span class="muted">(${x.count})</span></td>`).join("")}</tr>`).join("") +
    `</tbody></table></div></div></div>`;
  const ids = H.dataset.ids, per = rs.map(r => Object.fromEntries(MM(r).sequence.per_sequence.map(p => [p.id, p])));
  const order = ids.map((id, i) => i).filter(i => per.some(m => m[ids[i]]))
    .sort((x, y) => Math.max(...per.map(m => Math.abs(m[ids[y]]?.log_ratio ?? 0))) - Math.max(...per.map(m => Math.abs(m[ids[x]]?.log_ratio ?? 0))));
  h += `<div class="card"><h2>All trajectories</h2><p class="desc">log g per run, sorted by the largest |log g|; red = rejected. Click a row to open it.</p>
    <div class="tscroll"><table class="t"><thead><tr><th class="l">Trajectory</th><th>OUTPUT tokens</th>${rs.map(r => `<th>${esc(runName(r))}</th>`).join("")}</tr></thead><tbody>` +
    order.map(i => {
      const any = per.map(m => m[ids[i]]).find(Boolean);
      return `<tr class="click" data-traj="${i}"><td class="l mono">${esc(ids[i])}</td><td>${int(any.num_output_tokens)}</td>` +
        per.map(m => { const p = m[ids[i]]; if (!p) return `<td>–</td>`; const out = p.below || p.above;
          return `<td class="${out ? "bad-t" : ""}">${fmtS(p.log_ratio)}${out ? (p.below ? " ▼" : " ▲") : ""}</td>`; }).join("") + `</tr>`;
    }).join("") + `</tbody></table></div></div>`;
  $("#sequences").innerHTML = h;
  drawStrip($("#seqStrip"));
  barChart($("#lenBars"), { cats: labels, sub: MM(refR).sequence.by_length.map(x => `n = ${x.count}`), yLabel: "share rejected", fmtV: pct,
    xLabel: "OUTPUT tokens per trajectory",
    series: rs.map(r => ({ name: runName(r), color: runColor(r), values: MM(r).sequence.by_length.map(x => x.is_oob_ratio),
      extra: MM(r).sequence.by_length.map(x => `<br>${x.count} trajectories`) })) });
  $("#sequences").querySelectorAll("tr.click").forEach(tr => tr.onclick = () => openTraj(refR, +tr.dataset.traj, -1));
};

// ---------- per-token error ----------
const HB = { lo: -7, hi: 2, nb: 90 };
function deltaHist(r, mode, tokens) {
  const key = `${r}|${mode}|${tokens}`;
  if (cache.has(key)) return cache.get(key);
  const s = lpS(r, mode), t = lpT(r, mode), mask = tokens === "output" ? A.loss_mask : PROMPT_MASK;
  const counts = new Float64Array(HB.nb), scale = HB.nb / (HB.hi - HB.lo);
  let n = 0, nf = 0;
  for (let i = 0; i < s.length; i++) {
    if (!mask[i]) continue;
    const d = Math.abs(s[i] - t[i]);
    if (!(d < Infinity)) { nf++; continue; }
    n++;
    const b = d > 0 ? Math.floor((Math.log10(d) - HB.lo) * scale) : 0;
    counts[b < 0 ? 0 : b >= HB.nb ? HB.nb - 1 : b]++;
  }
  const frac = Array.from(counts, v => n ? v / n : 0), ccdf = new Array(HB.nb);
  let acc = 0;
  for (let b = HB.nb - 1; b >= 0; b--) { acc += frac[b]; ccdf[b] = acc; }
  const out = { frac, ccdf, n, nf };
  cache.set(key, out);
  return out;
}
const pow10 = e => e === 0 ? "1" : `1e${e}`;
function drawHist() {
  const rs = runIdx(), hs = rs.map(r => deltaHist(r, modeOf(r), S.tokens)), ccdf = S.histView === "ccdf";
  const n = Math.max(1, ...hs.map(h => h.n)), ymin = Math.min(-1, Math.floor(Math.log10(1 / n)) - 0.3);
  const xs = Array.from({ length: HB.nb }, (_, b) => HB.lo + (b + (ccdf ? 0 : 0.5)) * (HB.hi - HB.lo) / HB.nb);
  const ylog = v => v > 0 ? Math.log10(v) : NaN, yt = [];
  for (let e = Math.ceil(ymin); e <= 0; e++) yt.push(e);
  const xt = []; for (let e = HB.lo; e <= HB.hi; e++) xt.push(e);
  lineChart($("#hist"), {
    xs, xr: [HB.lo, HB.hi], yr: [ymin, 0], xTicks: xt, yTicks: yt, xFmt: pow10, yFmt: e => e === 0 ? "100%" : e >= -2 ? `${10 ** (e + 2)}%` : `1e${e}`,
    xLabel: ccdf ? "|Δ| threshold x (nats, log scale)" : "|Δ| (nats, log scale)", yLabel: ccdf ? "share of tokens with |Δ| ≥ x" : "share of tokens per bin",
    vlines: [[0, css("--faint"), "1 nat"]],
    series: rs.map((r, k) => ({ color: runColor(r), ys: (ccdf ? hs[k].ccdf : hs[k].frac).map(ylog) })),
    hover: i => {
      const lo = HB.lo + i * (HB.hi - HB.lo) / HB.nb, hi = lo + (HB.hi - HB.lo) / HB.nb;
      return `<b>${ccdf ? `|Δ| ≥ ${fmt(10 ** lo)}` : `${fmt(10 ** lo)} ≤ |Δ| < ${fmt(10 ** hi)}`}</b><table>` +
        rs.map((r, k) => `<tr><td class="l" style="color:${runColor(r)}">${esc(runName(r))}</td><td>${pct((ccdf ? hs[k].ccdf : hs[k].frac)[i])}</td></tr>`).join("") + `</table>`;
    },
  });
}
function bucketCard(id, title, desc, key, xLabel, catsFn) {
  return { id, title, desc, key, xLabel, catsFn };
}
const BUCKETS = [
  bucketCard("bEnt", "By trainer entropy", "Entropy H of the trainer's next-token distribution. High H = the policy is uncertain, so a mismatch there changes which token gets sampled.",
    "entropy", "trainer entropy H (nats)", e => [[`< ${e[0]}`, ...e.slice(1).map((x, i) => `${e[i]}–${x}`), `≥ ${e[e.length - 1]}`], null]),
  bucketCard("bConf", "By sampler confidence", "logp the sampler assigned to the token. Low-probability tokens (left) usually carry the largest |Δ|.",
    "confidence", "sampler logp of the token", e => [[`< ${e[0]}`, ...e.slice(1).map((x, i) => `${e[i]} – ${x}`), `≥ ${e[e.length - 1]}`],
      [`p < ${Math.exp(e[0]).toFixed(2)}`, ...e.slice(1).map((x, i) => `p ${Math.exp(e[i]).toFixed(2)}–${Math.exp(x).toFixed(2)}`), `p ≥ ${Math.exp(e[e.length - 1]).toFixed(2)}`]]),
  bucketCard("bPos", "By position in the trajectory", "Relative position among each trajectory's OUTPUT tokens, in eighths. A trend means the error accumulates with context length.",
    "position", "relative position of OUTPUT tokens", () => [Array.from({ length: 8 }, (_, i) => `${i * 12.5 | 0}–${(i + 1) * 12.5 | 0}%`), null]),
];
const STAT_LABEL = { abs_mean: "mean |Δ| (nats)", abs_p99: "p99 |Δ| (nats)", signed_mean: "mean signed Δ (nats)" };
RENDER.tokens = () => {
  const rs = runIdx();
  let h = `<div class="card"><div class="card-head"><div><h2>How large are the per-token differences?</h2>
    <p class="desc">Distribution of |Δ| = |logp<sub>sampler</sub> − logp<sub>trainer</sub>| over ${tokenLabel()}, all trajectories. The tail view reads as
    "this share of tokens is off by at least x nats"; lower and further left is better.</p></div>
    <div class="seg" id="segHist"></div></div>${runLegend()}<canvas id="hist" class="chart"></canvas>
    <div class="tscroll" style="margin-top:14px"><table class="t"><thead><tr><th class="l">Run</th><th>Tokens</th><th>Mean Δ${info("Signed mean of logp_sampler − logp_trainer: a systematic bias. Positive = the sampler is more confident than the trainer.")}</th>
    <th>Mean |Δ|</th><th>Median |Δ|</th><th>p99 |Δ|</th><th>p99.9 |Δ|</th><th>Max |Δ|</th><th>|Δ| &gt; 1 nat</th><th>Top-1 flip</th><th>Top-k overlap${info("Average share of the stored top-k token ids that appear in both the sampler's and the trainer's top-k.")}</th><th>Undefined Δ${info("Tokens whose Δ is NaN or infinite (e.g. outside top-k); excluded from these statistics.")}</th></tr></thead><tbody>` +
    rs.map(r => { const o = MM(r)[S.tokens]; return `<tr><td class="l"><span class="legend" style="display:inline"><span class="sw" style="background:${runColor(r)}"></span></span>${esc(runName(r))}</td>
      <td>${int(o.num_tokens)}</td><td>${fmtS(o.mean_signed)}</td><td>${fmt(o.abs_mean)}</td><td>${fmt(o.abs_p50)}</td><td>${fmt(o.abs_p99)}</td><td>${fmt(o.abs_p999)}</td>
      <td>${fmt(o.abs_max)}</td><td>${pct(o.frac_abs_gt_1)}</td><td>${pct(o.top1_flip_rate)}</td><td>${pct(o.topk_overlap)}</td><td>${int(o.num_nonfinite)}</td></tr>`; }).join("") +
    `</tbody></table></div></div>`;
  h += `<div class="card"><div class="card-head"><div><h2>Where does the error come from?</h2>
    <p class="desc">The same error split three ways, over OUTPUT tokens (the policy's own tokens). Hover a bar for its token count.</p></div>
    <div class="seg" id="segStat"></div></div>${runLegend()}<div class="grid cols3">` +
    BUCKETS.map(bk => `<div><h3>${bk.title}</h3><p class="desc">${bk.desc}</p><canvas id="${bk.id}" class="chart"></canvas></div>`).join("") + `</div></div>`;
  $("#tokens").innerHTML = h;
  makeSeg($("#segHist"), "histView", [["ccdf", "Tail (|Δ| ≥ x)"], ["hist", "Histogram"]]);
  makeSeg($("#segStat"), "bucketStat", Object.entries({ abs_mean: "Mean |Δ|", abs_p99: "p99 |Δ|", signed_mean: "Mean signed Δ" }));
  drawHist();
  for (const bk of BUCKETS) {
    const m0 = MM(0).buckets, rows0 = m0[bk.key];
    if (!rows0) { const cv = $("#" + bk.id); cv.outerHTML = `<div class="empty">No trainer entropy in these runs.</div>`; continue; }
    const [cats, sub] = bk.catsFn(m0[`${bk.key}_edges`] || []);
    barChart($("#" + bk.id), { cats, sub, height: 260, yLabel: STAT_LABEL[S.bucketStat], xLabel: bk.xLabel,
      fmtV: S.bucketStat === "signed_mean" ? fmtS : fmt,
      series: rs.map(r => { const rows = MM(r).buckets[bk.key] || [], tot = rows.reduce((a, x) => a + x.count, 0) || 1;
        return { name: runName(r), color: runColor(r), values: rows.map(x => x[S.bucketStat]),
          extra: rows.map(x => `<br>${int(x.count)} tokens (${pct(x.count / tot)})`) }; }) });
  }
};

// ---------- routing ----------
RENDER.routing = () => {
  const rs = runIdx().filter(r => MM(r).router);
  const el = $("#routing");
  if (!rs.length) { el.innerHTML = `<div class="card"><h2>Expert routing</h2><div class="empty">No routed-expert data in these runs.</div></div>`; return; }
  const exact = S.routerStat === "per_layer_exact";
  el.innerHTML = `<div class="card"><div class="card-head"><div><h2>Do sampler and trainer pick the same experts?</h2>
    <p class="desc">For every MoE layer: share of token positions where the sampler routes to the same experts as the trainer. <i>Exact</i> counts
    a position only if the whole top-k expert set matches; <i>overlap</i> is the average share of experts in common. A routing flip sends the token
    through different weights, so it is a common source of large |Δ|. Routing does not depend on the sampling distribution.</p></div>
    <div class="seg" id="segRouter"></div></div>${runLegend(rs)}<canvas id="routerPlot" class="chart"></canvas></div>
    <div class="card"><h2>Summary</h2><div class="tscroll"><table class="t"><thead><tr><th class="l">Run</th><th>Mean exact agreement</th><th>Mean overlap</th>
    <th>Worst layer (exact)</th><th>Best layer (exact)</th></tr></thead><tbody>` +
    rs.map(r => { const rt = MM(r).router, pe = rt.per_layer_exact, po = rt.per_layer_overlap, wl = pe.indexOf(Math.min(...pe)), bl = pe.indexOf(Math.max(...pe));
      return `<tr><td class="l">${esc(runName(r))}</td><td>${pct(rt.mean_exact)}</td><td>${pct(po.reduce((a, x) => a + x, 0) / po.length)}</td>
        <td>layer ${wl}: ${pct(pe[wl])}</td><td>layer ${bl}: ${pct(pe[bl])}</td></tr>`; }).join("") + `</tbody></table></div></div>`;
  makeSeg($("#segRouter"), "routerStat", [["per_layer_exact", "Exact set match"], ["per_layer_overlap", "Expert overlap"]]);
  const series = rs.map(r => MM(r).router[S.routerStat]), nl = series[0].length;
  const lo = Math.min(...series.flat()), ymin = Math.max(0, Math.floor((lo - 0.02) * 20) / 20);
  lineChart($("#routerPlot"), {
    xs: Array.from({ length: nl }, (_, i) => i), xr: [-0.5, nl - 0.5], yr: [ymin, 1], dots: true,
    xTicks: niceTicks(0, nl - 1, Math.min(nl, 12)).filter(v => Number.isInteger(v)), yTicks: niceTicks(ymin, 1, 5), xFmt: String, yFmt: pct,
    xLabel: "MoE layer", yLabel: exact ? "exact expert-set agreement" : "expert overlap",
    series: rs.map((r, k) => ({ color: runColor(r), ys: series[k] })),
    hover: i => `<b>MoE layer ${i}</b><table>` + rs.map((r, k) => `<tr><td class="l" style="color:${runColor(r)}">${esc(runName(r))}</td><td>${pct(series[k][i])}</td></tr>`).join("") + `</table>`,
  });
};

// ---------- hidden states ----------
// Reads only H.runs[r].metrics.hidden_states (compare.hidden_metrics): per
// capture point (embed, layer<i>.attn, layer<i>, final_norm) rel-L2 / cosine
// stats, first threshold crossings, point x position-bucket / trajectory grids.
const HIDDEN_STATS = [
  ["rel_l2_median", "Median rel L2", "median over tokens of ||h_s − h_t|| / ||h_t||"],
  ["rel_l2_p90", "p90 rel L2", "90th percentile of the per-token relative L2 error"],
  ["delta_rel_l2_median", "Increment rel L2", "relative error of what this point added over the previous point (new error vs carried error)"],
  ["cosine_dist", "1 − cosine", "one minus the mean cosine similarity"],
  ["err_norm_mean", "Mean ||h_s − h_t||", "absolute L2 error"],
];
const hiddenOf = r => H.runs[r].metrics.hidden_states;
const hiddenVal = (row, k) => k === "cosine_dist" ? 1 - row.cosine_mean : row[k];
const hiddenTick = p => p === "final_norm" ? "norm" : p.replace("layer", "L");
RENDER.hidden = () => {
  const rs = runIdx().filter(r => hiddenOf(r));
  const el = $("#hidden");
  if (!rs.length) { el.innerHTML = `<div class="card"><h2>Hidden states</h2><div class="empty">No hidden-state captures in these runs (recipe key <span class="mono">scoring.hidden_states</span> on both sides).</div></div>`; return; }
  if (!rs.includes(+S.hiddenRun)) S.hiddenRun = String(rs[0]);
  const m0 = hiddenOf(rs[0]);
  el.innerHTML = `<div class="card"><div class="card-head"><div><h2>Where along the depth does the sampler leave the trainer?</h2>
    <p class="desc">Residual stream of the sampler vs the trainer at the same positions, in the same teacher-forced pass, at each capture point:
    <span class="mono">embed</span>, <span class="mono">L<i>i</i>.attn</span> (after the attention / GatedDeltaNet residual add),
    <span class="mono">L<i>i</i></span> (after the block) and <span class="mono">norm</span> (the lm_head input). Log scale.
    A curve that starts near bf16 rounding (~4e-3) and grows steadily is accumulated noise; a step marks the sublayer that adds new error.</p></div>
    <div><div class="seg" id="segHiddenStat"></div><div class="seg" id="segHiddenSub" style="margin-top:6px"></div></div></div>
    ${runLegend(rs)}<canvas id="hiddenDepth" class="chart"></canvas></div>
    <div class="card"><h2>Summary</h2><div class="tscroll"><table class="t"><thead><tr><th class="l">Run</th><th>Positions</th><th>dtype s / t</th>` +
    Object.keys(m0.first_exceeding).map(t => `<th>First point &gt; ${t}</th>`).join("") +
    `<th class="l">Largest rel-L2 increases</th></tr></thead><tbody>` +
    rs.map(r => { const m = hiddenOf(r);
      return `<tr><td class="l">${esc(runName(r))}</td><td>${int(m.num_positions)}</td><td>${m.dtypes.sampler} / ${m.dtypes.trainer}</td>` +
        Object.values(m.first_exceeding).map(p => `<td>${p ? hiddenTick(p) : "–"}</td>`).join("") +
        `<td class="l">${m.largest_growth.map(g => `${hiddenTick(g.point)} (+${fmt(g.rel_l2_increase)})`).join(", ")}</td></tr>`; }).join("") +
    `</tbody></table></div></div>
    <div class="card"><div class="card-head"><div><h2>Median rel L2 by point and position</h2>
    <p class="desc">Rows: token position within the trajectory (count of captured positions), or trajectory. Color: log10 median rel L2.</p></div>
    <div><div class="seg" id="segHiddenRun"></div><div class="seg" id="segHiddenRows" style="margin-top:6px"></div></div></div>
    <canvas id="hiddenHeat" class="chart"></canvas></div>`;
  makeSeg($("#segHiddenStat"), "hiddenStat", HIDDEN_STATS);
  makeSeg($("#segHiddenSub"), "hiddenSub", [["all", "All points"], ["layers", "Block outputs only"]]);
  makeSeg($("#segHiddenRun"), "hiddenRun", rs.map(r => [String(r), runName(r)]));
  makeSeg($("#segHiddenRows"), "hiddenRows", [["bucket", "By position"], ["traj", "By trajectory"]]);
  const pts = hiddenOf(rs.reduce((a, r) => hiddenOf(r).points.length > hiddenOf(a).points.length ? r : a, rs[0])).points
    .map(row => row.point).filter(p => S.hiddenSub === "all" || !p.endsWith(".attn"));
  const series = rs.map(r => { const by = new Map(hiddenOf(r).points.map(row => [row.point, row]));
    return pts.map(p => { const v = by.has(p) ? hiddenVal(by.get(p), S.hiddenStat) : null; return isNum(v) && v > 0 ? Math.log10(v) : null; }); });
  const vals = series.flat().filter(isNum);
  const lo = Math.floor(Math.min(...vals) * 2) / 2, hi = Math.ceil(Math.max(...vals) * 2) / 2;
  const label = HIDDEN_STATS.find(([k]) => k === S.hiddenStat)[1];
  const xt = pts.map((p, i) => [p, i]).filter(([p, i]) => p === "embed" || p === "final_norm" || (/^layer\d+$/.test(p) && +p.slice(5) % 5 === 4 && i < pts.length - 3)).map(([, i]) => i);
  lineChart($("#hiddenDepth"), {
    xs: pts.map((_, i) => i), xr: [-0.5, pts.length - 0.5], yr: [lo, hi], dots: true, height: 320,
    xTicks: xt, yTicks: niceTicks(lo, hi, 5), xFmt: i => hiddenTick(pts[i]), yFmt: v => fmt(10 ** v),
    xLabel: "capture point (depth)", yLabel: label,
    series: rs.map((r, k) => ({ color: runColor(r), ys: series[k] })),
    hover: i => `<b>${esc(pts[i])}</b><table>` + rs.map((r, k) => `<tr><td class="l" style="color:${runColor(r)}">${esc(runName(r))}</td><td>${isNum(series[k][i]) ? fmt(10 ** series[k][i]) : "–"}</td></tr>`).join("") + `</table>`,
  });
  drawHiddenHeat(hiddenOf(+S.hiddenRun));
};
function drawHiddenHeat(m) {
  const byTraj = S.hiddenRows === "traj", grid = byTraj ? m.by_trajectory : m.by_position_bucket, e = m.position_edges;
  const labels = byTraj ? m.trajectories : [`< ${e[0]}`, ...e.slice(1).map((x, i) => `${e[i]}–${x}`), `≥ ${e[e.length - 1]}`].map((l, b) => `${l} (${m.bucket_counts[b]})`);
  const rows = labels.map((_, b) => b).filter(b => grid.some(col => isNum(col[b])));
  const cv = $("#hiddenHeat"), ch = 20;
  const [ctx, P] = chartBase(cv, 50 + ch * rows.length, { l: 190, r: 16, t: 8, b: 42 });
  const vals = grid.flat().filter(v => isNum(v) && v > 0);
  if (!vals.length) return;
  const lo = Math.log10(Math.min(...vals)), hi = Math.log10(Math.max(...vals));
  const cw = (P.r - P.l) / grid.length, color = runColor(+S.hiddenRun);
  grid.forEach((col, p) => rows.forEach((b, j) => {
    const v = col[b]; if (!isNum(v)) return;
    ctx.globalAlpha = 0.08 + 0.92 * (Math.log10(Math.max(v, 1e-30)) - lo) / Math.max(hi - lo, 1e-9);
    ctx.fillStyle = color; ctx.fillRect(P.l + p * cw, P.t + j * ch, Math.ceil(cw), ch - 2);
    cv._hits.push({ x0: P.l + p * cw, x1: P.l + (p + 1) * cw, y0: P.t + j * ch, y1: P.t + (j + 1) * ch, html: `<b>${esc(m.points[p].point)}</b> · ${esc(labels[b])}<br>median rel L2 ${fmt(v)}` });
  }));
  ctx.globalAlpha = 1; ctx.fillStyle = css("--muted"); ctx.textAlign = "right";
  rows.forEach((b, j) => ctx.fillText(labels[b].slice(0, 30), P.l - 7, P.t + j * ch + ch / 2 - 1));
  ctx.textAlign = "center";
  m.points.forEach((row, p) => {
    const q = row.point;
    if (q === "embed" || q === "final_norm" || (/^layer\d+$/.test(q) && +q.slice(5) % 5 === 4 && p < m.points.length - 3))
      ctx.fillText(hiddenTick(q), P.l + (p + 0.5) * cw, P.t + rows.length * ch + 12);
  });
  ctx.fillText(`color: log10 median rel L2, ${fmt(10 ** lo)} … ${fmt(10 ** hi)}`, (P.l + P.r) / 2, P.h - 9);
}
// ---------- end hidden states ----------

// ---------- token explorer ----------
const xr = () => ({ a: +$("#runA").value || 0, b: +$("#runB").value });
function setupExplorer() {
  const rs = allRunIdx();
  const opts = rs.map(r => `<option value="${r}">${esc(runName(r))}</option>`).join("");
  $("#runA").innerHTML = opts;
  $("#runB").innerHTML = `<option value="-1">(none)</option>` + opts;
  const refR = hasBase() ? S.baseline : -1;
  const others = rs.filter(r => r !== refR);
  const worst = others.length ? others.reduce((x, y) => MM(y).sequence.is_oob_ratio > MM(x).sequence.is_oob_ratio ? y : x) : rs[0];
  $("#runA").value = String(worst); $("#runB").value = String(worst === refR ? -1 : refR);
  const hasEnt = H.runs.some(r => Object.values(r.modes).some(m => m.has_entropy));
  const hasRouter = H.runs.some(r => Object.values(r.modes).some(m => m.has_router));
  $("#colorBy").innerHTML = `<option value="delta">Δ logprob</option>` + (hasEnt ? `<option value="entropy">trainer entropy</option>` : "") +
    (hasRouter ? `<option value="router">router disagreements</option>` : "");
  explorerTrajOptions();
  for (const id of ["runA", "runB", "colorBy", "clip", "dimPrompt"])
    $("#" + id).onchange = () => { if (id === "runA") explorerTrajOptions(); renderExplorer(); };
  $("#traj").onchange = () => { S.page = 0; S.highlight = -1; renderExplorer(); };
  $("#prev").onclick = () => { S.page = Math.max(0, S.page - 1); renderExplorer(); };
  $("#next").onclick = () => { S.page++; renderExplorer(); };
  $("#posPlot").addEventListener("click", ev => {
    const cv = ev.currentTarget, rect = cv.getBoundingClientRect(), P = cv._P, i = trajIndex();
    if (!P) return;
    const n = off(i + 1) - off(i), pos = Math.round((ev.clientX - rect.left - P.l) / (P.r - P.l) * (n - 1));
    if (pos < 0 || pos >= n) return;
    S.page = Math.floor(pos / PAGE); S.highlight = pos; renderExplorer();
  });
}
function explorerTrajOptions() {
  if (!H) return;
  const a = xr().a, seq = MM(a).sequence.per_sequence, byId = Object.fromEntries(seq.map(s => [s.id, s]));
  const sel = $("#traj"), prev = sel.value, ids = H.dataset.ids;
  const order = ids.map((id, i) => i).sort((x, y) => Math.abs(byId[ids[y]]?.log_ratio ?? 0) - Math.abs(byId[ids[x]]?.log_ratio ?? 0));
  sel.innerHTML = order.map(i => {
    const s = byId[ids[i]], flag = s ? (s.below ? " · ▼ rejected" : s.above ? " · ▲ rejected" : "") : "";
    return `<option value="${i}">${esc(ids[i])} · ${int(off(i + 1) - off(i))} tok · log g ${s ? fmtS(s.log_ratio) : "–"}${flag}</option>`;
  }).join("");
  if (prev !== "") sel.value = prev;
}
const trajIndex = () => +$("#traj").value || 0;
function explorerLegend(colorBy, clip) {
  const el = $("#xLegend");
  $("#clipWrap").style.display = colorBy === "delta" ? "" : "none";
  const g = (a, b) => `<span class="grad" style="background:linear-gradient(90deg, ${a}, ${b})"></span>`;
  const common = `<span><span class="sw" style="background:transparent;outline:1px dashed #d63aa8"></span>undefined Δ${S.dist === "topk" && anyTopK() ? " on an OUTPUT token (prompt / env tokens outside top-k are common and not marked)" : ""}</span>`;
  if (colorBy === "delta")
    el.innerHTML = `<span>Δ = logp<sub>sampler</sub> − logp<sub>trainer</sub>: −${clip}${g(`rgb(${css("--neg")})`, "transparent")}0${g("transparent", `rgb(${css("--pos")})`)}+${clip} nats
      &nbsp;<span class="muted">(red: sampler less likely than trainer; blue: more)</span></span>${common}`;
  else if (colorBy === "entropy")
    el.innerHTML = `<span>trainer entropy H: 0${g("transparent", `rgb(${css("--ent")})`)}≥ 3 nats <span class="muted">(dark = policy uncertain)</span></span>${common}`;
  else el.innerHTML = `<span>MoE layers routed differently: 0${g("transparent", `rgb(${css("--neg")})`)}≥ 4</span>${common}`;
}
function drawPosPlot(i, cs, clip) {
  const cv = $("#posPlot"), [ctx, P] = chartBase(cv, 190, { l: 54, r: 14, t: 10, b: 36 });
  cv._P = P;
  const s0 = off(i), n = off(i + 1) - s0, X = p => P.l + p / Math.max(1, n - 1) * (P.r - P.l);
  const Y = v => P.t + (clip - Math.max(-clip, Math.min(clip, v))) / (2 * clip) * (P.b - 6 - P.t);
  gridY(ctx, P, [-clip, -clip / 2, 0, clip / 2, clip], Y, v => (v > 0 ? "+" : "") + fmt(v, 2));
  gridX(ctx, P, niceTicks(0, n - 1, 8).filter(v => v < n), X, v => int(v), false);
  ctx.fillStyle = css("--accent-soft"); ctx.fillRect(X(S.page * PAGE), P.t, Math.max(2, X(Math.min(n - 1, (S.page + 1) * PAGE)) - X(S.page * PAGE)), P.b - P.t);
  for (const span of H.dataset.turn_spans[i] || []) {
    ctx.strokeStyle = css("--grid"); ctx.beginPath(); ctx.moveTo(X(span[0]) + .5, P.t); ctx.lineTo(X(span[0]) + .5, P.b); ctx.stroke();
  }
  ctx.fillStyle = css("--accent");
  for (let p = 0; p < n;) {
    if (!A.loss_mask[s0 + p]) { p++; continue; }
    let q = p; while (q < n && A.loss_mask[s0 + q]) q++;
    ctx.fillRect(X(p), P.b - 3, Math.max(1, X(q) - X(p)), 3); p = q;
  }
  cs.forEach(r => {
    const s = lpS(r), t = lpT(r);
    for (let p = 1; p < n; p++) {
      const d = s[s0 + p] - t[s0 + p];
      if (!Number.isFinite(d)) { if (!A.loss_mask[s0 + p] && isTop(modeOf(r))) continue; ctx.globalAlpha = 1; ctx.fillStyle = "#d63aa8"; ctx.fillRect(X(p) - 1, P.t, 2, 5); continue; }
      ctx.globalAlpha = A.loss_mask[s0 + p] ? 0.75 : 0.15; ctx.fillStyle = runColor(r);
      ctx.fillRect(X(p) - 0.75, Y(d) - 0.75, 1.6, 1.6);
    }
    ctx.globalAlpha = 1;
  });
  if (S.highlight >= 0) { ctx.strokeStyle = css("--accent"); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X(S.highlight), P.t); ctx.lineTo(X(S.highlight), P.b); ctx.stroke(); ctx.lineWidth = 1; }
  axisLabels(ctx, P, "token position (shaded: current page · blue bar: OUTPUT tokens · grey lines: turns)", "Δ (nats)");
}
function laneHTML(r, i, from, to, o) {
  const s = lpS(r), t = lpT(r), ro = routerArr(r), en = entT(r), s0 = off(i), parts = [];
  const neg = `rgba(var(--neg),`, pos = `rgba(var(--pos),`, ent = `rgba(var(--ent),`;
  for (let p = from; p < to; p++) {
    const g = s0 + p, d = p === 0 ? NaN : s[g] - t[g];
    let a = 0, base = neg;
    if (o.colorBy === "delta") { if (Number.isFinite(d)) { a = Math.min(1, Math.abs(d) / o.clip) * 0.85; base = d >= 0 ? pos : neg; } }
    else if (o.colorBy === "entropy") { if (en && Number.isFinite(en[g])) { a = Math.min(1, en[g] / 3) * 0.85; base = ent; } }
    else if (ro && ro[g]) a = Math.min(1, ro[g] / 4) * 0.85;
    let cls = "";
    if (p > 0 && !Number.isFinite(d) && (o.markAll || A.loss_mask[g])) cls += " nf";
    if (p === S.highlight) cls += " hl";
    if (o.dim && !A.loss_mask[g]) cls += " ctx";
    parts.push(`<span data-g="${g}" data-p="${p}"${cls ? ` class="${cls.trim()}"` : ""}${a > 0.02 ? ` style="background:${base}${a.toFixed(3)})"` : ""}>${visible(tok(A.token_ids[g]))}</span>`);
  }
  return parts.join("");
}
function renderExplorer() {
  if (S.tab !== "explorer") { dirty.add("explorer"); return; }
  const i = trajIndex(), n = off(i + 1) - off(i), pages = Math.ceil(n / PAGE);
  S.page = Math.max(0, Math.min(S.page, pages - 1));
  const { a, b } = xr(), cs = b >= 0 && b !== a ? [a, b] : [a];
  const clip = +$("#clip").value || 0.5, colorBy = $("#colorBy").value, dim = $("#dimPrompt").checked;
  explorerLegend(colorBy, clip);
  drawPosPlot(i, cs, clip);
  const from = S.page * PAGE, to = Math.min(n, from + PAGE);
  $("#pageInfo").textContent = `tokens ${int(from)}–${int(to - 1)} of ${int(n)} · page ${S.page + 1} / ${pages}`;
  $("#prev").disabled = S.page === 0; $("#next").disabled = S.page >= pages - 1;
  const id = H.dataset.ids[i];
  const lanes = $("#lanes");
  lanes.className = cs.length > 1 ? "lanes two" : "lanes";
  lanes.innerHTML = cs.map((r, k) => {
    const p = MM(r).sequence.per_sequence.find(x => x.id === id), out = p && (p.below || p.above);
    return `<div><div class="lane-title"><span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${runColor(r)}"></span>${esc(runName(r))}
      <span class="chip">${distWord(r)}</span>${p ? `<span class="chip ${out ? "bad" : "good"}">log g ${fmtS(p.log_ratio)} · ${out ? "rejected" : "kept"}</span>` : ""}</div>
      <div class="tokens" data-lane="${k}">${laneHTML(r, i, from, to, { clip, colorBy, dim, markAll: !isTop(modeOf(r)) })}</div></div>`;
  }).join("");
  const els = lanes.querySelectorAll(".tokens");
  let syncing = false;
  els.forEach(el => {
    el.onscroll = () => { if (syncing) return; syncing = true; els.forEach(o => { if (o !== el) o.scrollTop = el.scrollTop; }); requestAnimationFrame(() => { syncing = false; }); };
    el.onmousemove = ev => tokenTip(ev, cs);
    el.onmouseleave = hideTip;
  });
  const hl = lanes.querySelector("span.hl");
  if (hl) { const box = hl.closest(".tokens"); box.scrollTop = hl.offsetTop - box.offsetTop - box.clientHeight / 2; els.forEach(o => { o.scrollTop = box.scrollTop; }); }
}
RENDER.explorer = renderExplorer;
function tokenTip(ev, cs) {
  const t = ev.target.closest("span[data-g]");
  if (!t) return hideTip();
  const g = +t.dataset.g, p = +t.dataset.p;
  let h = `<div><b class="mono">${visible(tok(A.token_ids[g]))}</b> <span class="muted">id ${A.token_ids[g]} · position ${p} · ${A.loss_mask[g] ? "OUTPUT" : "prompt / env"}</span></div>
    <table><tr><th class="l">run</th><th>logp sampler</th><th>logp trainer</th><th>Δ</th><th>ratio π<sub>t</sub>/π<sub>s</sub></th><th>H<sub>trainer</sub></th><th>router</th></tr>`;
  for (const r of cs) {
    const s = lpS(r)[g], tr = lpT(r)[g], d = s - tr, ro = routerArr(r), en = entT(r);
    h += `<tr><td class="l" style="color:${runColor(r)}">${esc(runName(r))}</td><td>${lpFmt(s)}</td><td>${lpFmt(tr)}</td>
      <td class="${Math.abs(d) > 0.1 ? "bad-t" : ""}">${Number.isFinite(d) ? fmtS(d) : "undef."}</td><td>${Number.isFinite(d) ? Math.exp(-d).toFixed(4) : "–"}</td>
      <td>${en ? fmt(en[g]) : "–"}</td><td>${ro ? `${ro[g]} layer${ro[g] === 1 ? "" : "s"}` : "–"}</td></tr>`;
  }
  showTip(ev, h + `</table>`);
}
const lpFmt = v => v === -Infinity ? "outside top-k" : fmt(v);
function openTraj(r, traj, pos) {
  if (traj < 0) return;
  $("#runA").value = String(r);
  const refR = hasBase() ? S.baseline : -1;
  if (+$("#runB").value === r) $("#runB").value = String(r === refR ? -1 : refR);
  explorerTrajOptions();
  $("#traj").value = String(traj);
  S.highlight = pos; S.page = pos >= 0 ? Math.floor(pos / PAGE) : 0;
  dirty.add("explorer");
  showTab("explorer");
  window.scrollTo(0, 0);
}

// ---------- worst tokens ----------
RENDER.worst = () => {
  const r = S.worstRun, mode = modeOf(r), md = H.runs[r].modes[mode], ctxN = H.worst_context;
  const kind = md.worst_output ? S.worstKind : "all", rows = kind === "output" ? md.worst_output : md.worst;
  const topStr = arr => arr.map(([id, lp]) => `${visible(tok(id))} <span class="muted">${fmt(lp, 2)}</span>`).join("\n");
  let h = `<div class="card"><div class="card-head"><div><h2>Worst tokens</h2>
    <p class="desc">The ${rows.length} tokens with the largest |Δ| among ${kind === "output" ? "OUTPUT tokens" : "all scored tokens (OUTPUT and prompt / env)"} for the ${modeLabel(mode)} comparison.
    The context shows the ${ctxN} preceding tokens with the token boxed; the right columns show each side's most likely next tokens. Click a row to open it in the explorer.</p></div>
    ${md.worst_output ? `<div class="seg" id="segWorst"></div>` : ""}<label class="ctl">Run <select id="worstRun">${runIdx().map(x => `<option value="${x}">${esc(runName(x))}</option>`).join("")}</select></label></div>
    <div class="tscroll"><table class="t"><thead><tr><th>#</th><th class="l">Trajectory</th><th>Pos</th><th class="l">Kind</th><th>logp sampler</th><th>logp trainer</th><th>Δ</th>
    <th class="l">Context</th><th class="l">Sampler top-5</th><th class="l">Trainer top-5</th></tr></thead><tbody>`;
  rows.forEach((w, j) => {
    const s0 = off(w.traj), from = Math.max(1, w.pos - ctxN), to = Math.min(off(w.traj + 1) - s0, w.pos + 8);
    let ctx = "";
    for (let p = from; p < to; p++) {
      const s = visible(tok(A.token_ids[s0 + p]));
      ctx += p === w.pos ? `<b style="outline:2px solid var(--accent);border-radius:2px;background:var(--accent-soft)">${s}</b>` : (p > w.pos ? `<span class="muted">${s}</span>` : s);
    }
    const d = w.lp_s === null || w.lp_t === null ? null : w.lp_s - w.lp_t;
    h += `<tr class="click" data-traj="${w.traj}" data-pos="${w.pos}"><td>${j + 1}</td><td class="l mono">${esc(H.dataset.ids[w.traj])}</td>
      <td>${int(w.pos)}</td><td class="l">${A.loss_mask[w.flat] ? `<span class="chip base">OUTPUT</span>` : `<span class="chip">prompt</span>`}</td>
      <td>${fmt(w.lp_s)}</td><td>${fmt(w.lp_t)}</td><td class="${d === null ? "" : d < 0 ? "bad-t" : ""}"><b>${d === null ? "undef." : fmtS(d)}</b></td>
      <td class="wrap ctx">${ctx}</td><td class="wrap tops">${topStr(w.top_s)}</td><td class="wrap tops">${topStr(w.top_t)}</td></tr>`;
  });
  $("#worst").innerHTML = h + `</tbody></table></div></div>`;
  const sel = $("#worstRun"); sel.value = String(r);
  if (md.worst_output) makeSeg($("#segWorst"), "worstKind", [["output", "OUTPUT tokens"], ["all", "All tokens"]]);
  sel.onchange = () => { S.worstRun = +sel.value; dirty.add("worst"); render("worst"); };
  $("#worst").querySelectorAll("tr.click").forEach(tr => tr.onclick = () => openTraj(r, +tr.dataset.traj, +tr.dataset.pos));
};

// ---------- all metrics ----------
const TOKEN_METRICS = [
  ["num_tokens", "Tokens", int, "Positions in this token set."],
  ["num_nonfinite", "Undefined Δ", int, "Tokens whose Δ is NaN or infinite (e.g. outside top-k); excluded from the statistics below."],
  ["num_outside_topk_sampler", "Outside sampler top-k", int, "Trajectory token not among the sampler's top-k (logp = −∞ after renormalization)."],
  ["num_outside_topk_trainer", "Outside trainer top-k", int, "Trajectory token not among the trainer's top-k."],
  ["mean_signed", "Mean Δ (signed)", fmtS, "Mean of logp_sampler − logp_trainer: systematic bias."],
  ["abs_mean", "Mean |Δ|", fmt, "Mean absolute difference (nats)."],
  ["abs_p50", "Median |Δ|", fmt, "50th percentile of |Δ|."],
  ["abs_p99", "p99 |Δ|", fmt, "99th percentile of |Δ|."],
  ["abs_p999", "p99.9 |Δ|", fmt, "99.9th percentile of |Δ|."],
  ["abs_max", "Max |Δ|", fmt, "Largest |Δ|."],
  ["frac_abs_gt_1", "Share |Δ| > 1 nat", pct, "Share of tokens off by more than 1 nat (a factor e in probability)."],
  ["frac_abs_gt_10", "Share |Δ| > 10 nats", pct, "Share of tokens off by more than 10 nats."],
  ["per_token_oob", "Share of tokens outside band", pct, "Share of tokens whose own ratio exp(−Δ) is outside the TIS band."],
  ["top1_flip_rate", "Top-1 flip rate", pct, "Share of positions where the most likely next token differs."],
  ["topk_overlap", "Top-k overlap", pct, "Average share of top-k ids in common."],
  ["entropy_diff_mean", "Mean entropy diff (s − t)", fmtS, "Mean of sampler entropy − trainer entropy (nats), where both are known."],
];
const SEQ_METRICS = [
  ["num_sequences", "Sequences", int, "Trajectories with at least one OUTPUT token."],
  ["is_oob_ratio", "Rejected share (is_oob_ratio)", pct, "Share of sequences with g outside the band."],
  ["num_below", "Rejected below band", int, "g < ratio_min: sampler more likely than trainer."],
  ["num_above", "Rejected above band", int, "g > ratio_max: trainer more likely than sampler."],
  ["median_log_ratio", "Median log g", fmtS, "Median per-sequence log importance ratio."],
];
function metricRows(title, defs, get, rs) {
  let h = `<tr class="grp"><td colspan="${rs.length + 1}">${title}</td></tr>`;
  const known = new Set(defs.map(d => d[0]));
  const objs = rs.map(get), extra = [...new Set(objs.flatMap(o => o ? Object.keys(o) : []))]
    .filter(k => !known.has(k) && objs.some(o => o && typeof o[k] === "number"));
  for (const [k, label, f, tip] of [...defs, ...extra.map(k => [k, k, fmt, ""])]) {
    if (!objs.some(o => o && k in o)) continue;
    h += `<tr><td class="l">${label}${tip ? info(tip) : ""}</td>${objs.map(o => `<td>${o && k in o ? f(o[k]) : "–"}</td>`).join("")}</tr>`;
  }
  return h;
}
function bucketRows(title, key, labelsFn, rs, mode) {
  const ms = rs.map(r => H.runs[r].metrics.modes[mode]), first = ms.find(m => m && m.buckets[key]);
  if (!first) return "";
  const labels = labelsFn(first.buckets[`${key}_edges`] || []);
  let h = `<tr class="grp"><td colspan="${rs.length + 1}">${title}</td></tr>`;
  labels.forEach((lab, i) => {
    for (const [stat, sl, f] of [["count", "tokens", int], ["abs_mean", "mean |Δ|", fmt], ["abs_p99", "p99 |Δ|", fmt], ["signed_mean", "mean Δ", fmtS]])
      h += `<tr><td class="l">${lab} · ${sl}</td>${ms.map(m => { const x = m && m.buckets[key] && m.buckets[key][i]; return `<td>${x ? f(x[stat]) : "–"}</td>`; }).join("")}</tr>`;
  });
  return h;
}
RENDER.metrics = () => {
  const rs = runIdx(), modes = [...new Set(H.runs.flatMap(r => Object.keys(r.metrics.modes)))];
  const sorted = [...modes.filter(m => !isTop(m)), ...modes.filter(isTop)];
  const head = `<thead><tr><th class="l">Metric</th>${rs.map(r => `<th>${esc(runName(r))}</th>`).join("")}</tr></thead>`;
  const headL = `<thead><tr><th class="l"></th>${rs.map(r => `<th class="l">${esc(runName(r))}</th>`).join("")}</tr></thead>`;
  const metaRow = (label, f) => `<tr><td class="l">${label}</td>${rs.map(r => `<td class="l">${f(r)}</td>`).join("")}</tr>`;
  let h = `<div class="card"><h2>Run setup</h2><div class="tscroll full"><table class="t">${headL}<tbody>` +
    metaRow("Run directory", r => `<span class="mono">${esc(runName(r))}</span>`) +
    metaRow("Sampler recipe", r => `<span class="mono">${esc(H.runs[r].sampler)}</span>`) +
    metaRow("Trainer recipe", r => `<span class="mono">${esc(H.runs[r].trainer)}</span>`) +
    metaRow("Top-k", r => runK(r) ?? "–") +
    metaRow("TIS band", r => `[${H.runs[r].metrics.band.ratio_min}, ${H.runs[r].metrics.band.ratio_max}]`) +
    metaRow("Control run", r => esc(H.runs[r].metrics.control_run ?? "–")) +
    `</tbody></table></div></div>` + gatesTable();
  const cur = rs.length ? modeOf(rs[0]) : S.base;
  for (const mode of sorted) {
    const get = sec => r => { const m = H.runs[r].metrics.modes[mode]; return m && m[sec]; };
    const pos = () => Array.from({ length: 8 }, (_, i) => `${i * 12.5 | 0}–${(i + 1) * 12.5 | 0}%`);
    const rangeLab = (pre, e) => [`${pre} < ${e[0]}`, ...e.slice(1).map((x, i) => `${e[i]} ≤ ${pre} < ${x}`), `${pre} ≥ ${e[e.length - 1]}`];
    let body = metricRows("OUTPUT tokens", TOKEN_METRICS, get("output"), rs) +
      metricRows("PROMPT / env tokens", TOKEN_METRICS, get("prompt"), rs) +
      metricRows("Sequences (seq-mask-TIS, OUTPUT tokens)", SEQ_METRICS, get("sequence"), rs);
    const lenEdges = (rs.map(get("sequence")).find(Boolean) || {}).length_edges || [];
    body += `<tr class="grp"><td colspan="${rs.length + 1}">Rejected share by OUTPUT length</td></tr>` +
      lengthLabels(lenEdges).map((lab, i) => `<tr><td class="l">${lab} tokens</td>${rs.map(r => { const s = get("sequence")(r), x = s && s.by_length[i];
        return `<td>${x ? `${pct(x.is_oob_ratio)} <span class="muted">(${x.count})</span>` : "–"}</td>`; }).join("")}</tr>`).join("");
    body += bucketRows("By trainer entropy H (OUTPUT tokens)", "entropy", e => rangeLab("H", e), rs, mode) +
      bucketRows("By sampler confidence logp (OUTPUT tokens)", "confidence", e => rangeLab("logp", e), rs, mode) +
      bucketRows("By relative position (OUTPUT tokens)", "position", pos, rs, mode);
    const routers = rs.map(get("router"));
    if (routers.some(Boolean)) {
      body += `<tr class="grp"><td colspan="${rs.length + 1}">Expert routing (per MoE layer: exact / overlap)</td></tr>`;
      body += `<tr><td class="l">Mean exact agreement</td>${routers.map(x => `<td>${x ? pct(x.mean_exact) : "–"}</td>`).join("")}</tr>`;
      const nl = Math.max(...routers.filter(Boolean).map(x => x.per_layer_exact.length));
      for (let l = 0; l < nl; l++)
        body += `<tr><td class="l">Layer ${l}</td>${routers.map(x => `<td>${x ? `${pct(x.per_layer_exact[l])} <span class="muted">/ ${pct(x.per_layer_overlap[l])}</span>` : "–"}</td>`).join("")}</tr>`;
    }
    h += `<details class="mode"${mode === cur ? " open" : ""}><summary>${esc(modeLabel(mode))}${mode === cur ? `<span class="chip base">current view</span>` : ""}</summary>
      <div><div class="tscroll full"><table class="t">${head}<tbody>${body}</tbody></table></div></div></details>`;
  }
  $("#metrics").innerHTML = h;
};

// ---------- glossary ----------
RENDER.glossary = () => {
  const band = BAND(), k = firstK() || "k";
  const items = [
    ["Sampler", "The inference engine that generated the rollouts (here prefill-scored on the recorded trajectories)."],
    ["Trainer", "The RL training model, scoring the same trajectories with teacher forcing. Parity means both assign the same probabilities."],
    ["Δ (delta)", "logp_sampler − logp_trainer for the token that is actually in the trajectory, in nats. 0 = identical. Positive: the sampler finds the token more likely."],
    ["Importance ratio", "π_trainer / π_sampler = exp(−Δ) per token. RL corrects for sampler/trainer mismatch with this ratio."],
    ["Sequence ratio g", "exp(mean of logp_trainer − logp_sampler over a trajectory's OUTPUT tokens). log g is shown in the plots."],
    ["seq-mask-TIS", `Truncated importance sampling with sequence masking: a trajectory is dropped from the loss when g ∉ [${band.ratio_min}, ${band.ratio_max}].`],
    ["Sequences rejected (is_oob_ratio)", "Share of trajectories that seq-mask-TIS drops; split into below (sampler more likely) and above (trainer more likely)."],
    ["OUTPUT tokens", "Tokens the policy generated (loss_mask = 1). They are trained on and define the sequence ratio."],
    ["PROMPT / env tokens", "Prompt, tool output and environment tokens (loss_mask = 0, first token excluded). Not trained on, but they condition the policy, so drift there shows numerics differences in the shared context."],
    [`Top-${k} renormalized`, `Rollouts sample only from each position's ${k} most likely tokens. Both distributions are truncated to their own top-${k} and renormalized; this is what the RL importance ratio sees under top-k sampling.`],
    ["Outside top-k", "The trajectory token is not among that side's top-k at its position, so its renormalized logp is −∞ and Δ is undefined. Excluded from token statistics, counted as 0 in g."],
    ["Full softmax", "The untruncated next-token distributions."],
    ["Mean / median / p99 / p99.9 / max |Δ|", "Statistics of the absolute per-token difference. p99.9 is the worst 1-in-1000 token."],
    ["Share |Δ| > 1 nat", "Tokens whose probability differs by more than a factor e ≈ 2.7."],
    ["Tokens outside band", "Share of tokens whose own ratio exp(−Δ) is outside the TIS band. Much stricter than the sequence test (which averages), so it is usually large."],
    ["Top-1 flip rate", "Share of positions where the sampler's and trainer's most likely next token differ."],
    ["Top-k overlap", "Average share of the stored top-k token ids that both sides have in their top-k."],
    ["Trainer entropy H", "Entropy of the trainer's next-token distribution (nats). High H = the policy is uncertain; mismatches there change what gets sampled."],
    ["Sampler confidence", "The sampler's logp of the trajectory token; p = exp(logp)."],
    ["Expert set agreement", "For MoE layers: share of positions where sampler and trainer route the token to exactly the same experts. Overlap = average share of experts in common."],
    ["Baseline", "The run the colored cues compare against (default: the bf16 sampler). Green ≤ 1.25×, amber ≤ 2×, red > 2× the baseline's value."],
    ["Gates", "Optional pass / fail thresholds given to compare; an x suffix makes the threshold relative to the control run."],
  ];
  $("#glossary").innerHTML = `<div class="card"><h2>Glossary</h2><p class="desc">Every term used in this report.</p>
    <dl class="gloss">${items.map(([t, d]) => `<dt>${esc(t)}</dt><dd>${esc(d)}</dd>`).join("")}</dl></div>`;
};

// ---------- boot ----------
let resizeTimer = 0;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { for (const [id] of TABS) if (id !== "explorer") dirty.add(id); if (S.tab === "explorer") drawPosPlot(trajIndex(), (() => { const { a, b } = xr(); return b >= 0 && b !== a ? [a, b] : [a]; })(), +$("#clip").value || 0.5); else render(S.tab); }, 150);
});
(async () => {
  if (!document.documentElement.dataset.theme)
    document.documentElement.dataset.theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  try {
    [H, A] = await decode();
  } catch (e) {
    $("#loading").textContent = `Could not load the report data: ${e.message}`;
    throw e;
  }
  $("#loading").remove();
  const n = A.loss_mask.length;
  PROMPT_MASK = new Uint8Array(n);
  for (let i = 0; i < n; i++) PROMPT_MASK[i] = A.loss_mask[i] ? 0 : 1;
  for (let t = 0; t < H.dataset.ids.length; t++) PROMPT_MASK[off(t)] = 0;
  let nOut = 0; for (let i = 0; i < n; i++) nOut += A.loss_mask[i];
  $("#sub").textContent = `${H.runs.length} run${H.runs.length === 1 ? "" : "s"} · ${H.dataset.ids.length} trajectories · ${int(n)} tokens (${int(nOut)} OUTPUT) · tokenizer ${H.dataset.tokenizer} · dataset ${H.dataset.sha256.slice(0, 12)}`;
  setupControls();
  setupExplorer();
  for (const [id] of TABS) dirty.add(id);
  renderNote();
  setupNav();
})();

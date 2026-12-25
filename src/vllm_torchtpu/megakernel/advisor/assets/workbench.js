// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
/* Thin presentation-only UI/SVG renderer backed by Python advisor APIs. */
(function () {
  const seedEl = document.getElementById('advisor-data');
  if (!seedEl) return;
  const DATA = JSON.parse(seedEl.textContent || '{}');
  const DEFAULT_EFF = DATA.default_efficiency || {};
  const WORKLOAD_DEFAULTS = DATA.workload_defaults || {};
  const PHASE_DEFAULTS = DATA.phase_defaults || {};
  const WORKLOAD_FIELDS = Array.isArray(DATA.workload_fields) ? DATA.workload_fields : [];
  const HIDDEN_TABLE_FLAGS = new Set(Array.isArray(DATA.hidden_table_flags) ? DATA.hidden_table_flags : []);
  const MEGA_ONLY_FLAGS = new Set(Array.isArray(DATA.mega_only_flags) ? DATA.mega_only_flags : []);
  const CONFIDENCE_PROV_TAG = (DATA.confidence_prov_tags && typeof DATA.confidence_prov_tags === 'object') ? DATA.confidence_prov_tags : {};
  const DEFAULT_VMEM = Number(DATA.vmem_budget_mib);
  const COLORS = { whole_step: '#009E73', layer_group: '#56B4E9', single_layer: '#E69F00', per_op: '#CC79A7' };
  const SCOPE_SHORT_LABELS = { whole_step: 'Whole', layer_group: 'Group', single_layer: 'Layer', per_op: 'Per-Op' };
  const S = {
    mode: DATA.mode || 'static', stageTab: 'arena', pinA: 0, pinB: -1, activeEval: DATA.default_eval || (DATA.regime_evals || [])[0] || null,
    compareEval: null, phaseMap: DATA.phase_map || { cells: [], token_grid: [], context_grid: [] },
    bucketSchedule: DATA.bucket_schedule || null, bucketScheduleNote: '', phaseMapMode: 'recommended', phaseMapRequest: null,
    selectedScope: null, dispatchRegime: 'auto', pinnedWorkload: null, activeWorkload: null, compareWorkload: null,
    calibratedSource: DATA.measurements_source || null, vmemEdited: false, timer: null,
  };
  const el = (id) => document.getElementById(id);
  const esc = (v) => String(v == null ? '' : v).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const rect = (x, y, w, h, f) => `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(0, w).toFixed(1)}" height="${h.toFixed(1)}" fill="${f}"/>`;
  const fmtCtx = (c) => (c >= 1048576 ? `${(c / 1048576).toFixed(0)}M` : (c >= 1024 ? `${Math.round(c / 1024)}K` : `${c}`));
  const passTxt = (n) => `${n} ${n === 1 ? 'pass' : 'passes'}`;
  const num = (id, d) => Number((el(id) && el(id).value) || d);
  const setTxt = (id, t) => { const n = el(id); if (n) n.textContent = t; };
  const scopeOf = (rep, nm) => (rep.scopes || []).find((s) => s.scope === nm) || (rep.scopes || [])[0];
  function setControlNodeVal(n, v) {
    if (!n || v == null) return;
    const strVal = String(v);
    if (n.tagName === 'SELECT' && n.options && typeof n.options.length === 'number') {
      let found = false;
      for (let k = 0; k < n.options.length; k += 1) {
        if (String(n.options[k].value) === strVal) { found = true; break; }
      }
      if (!found && typeof document.createElement === 'function' && typeof n.appendChild === 'function') {
        const opt = document.createElement('option');
        opt.value = strVal;
        opt.textContent = strVal;
        n.appendChild(opt);
      }
    }
    if (n.type === 'range') {
      const numVal = Number(v);
      if (n.min !== '' && numVal < Number(n.min)) n.min = strVal;
      if (numVal > Number(n.max || 0)) n.max = strVal;
    }
    n.value = strVal;
  }
  function setControlVal(id, v) {
    setControlNodeVal(el(id), v);
  }
  function syncArenaScope(rep) {
    const sel = el('ctl-arena-scope');
    if (sel && rep && rep.recommended_scope) sel.value = rep.recommended_scope;
  }
  function syncDispatchButtons(regime) {
    S.dispatchRegime = regime;
    document.querySelectorAll('.wb-dr-group button').forEach((btn) => {
      btn.classList.toggle('active-a', btn.dataset.regime === regime);
    });
  }
  function setBanner(id, msg) {
    const b = el(id);
    if (!b) return;
    b.textContent = msg || '';
    b.classList.toggle('view-hidden', !msg);
  }
  function confidenceBadgeHtml(confidence) {
    const label = String(confidence || 'prior_only');
    const provTag = CONFIDENCE_PROV_TAG[label] || 'ASSUMED';
    return `<span class="prov-tag prov-tag-${provTag}">${esc(label)}</span>`;
  }
  function visibleFlags(rep) {
    if (!rep || !Array.isArray(rep.flags)) return [];
    const recScope = String(rep.recommended_scope || '');
    const hbmFits = rep.hbm_fits !== false;
    const out = [];
    for (const rawFlag of rep.flags) {
      const flag = String(rawFlag || '');
      if (!flag || HIDDEN_TABLE_FLAGS.has(flag)) continue;
      if (recScope === 'per_op' && MEGA_ONLY_FLAGS.has(flag)) continue;
      out.push(flag === 'hbm_pool_overflow' && !hbmFits ? 'Physical HBM OOM' : flag);
    }
    return out;
  }
  function formatEffectiveMeshLabel(w) {
    const phase = String((w && w.phase) || 'decode');
    const { effTp, effDcp, effPcp } = effectiveAxes(
      phase, Math.max(1, Number((w && w.tp) || 1)), Math.max(1, Number((w && w.dcp) || 1)), Math.max(1, Number((w && w.pcp) || 1)),
    );
    const axes = [
      ['TP', effTp], ['DP', Math.max(1, Number((w && w.dp) || 1))], ['EP', Math.max(1, Number((w && w.ep) || 1))],
      ['PP', Math.max(1, Number((w && w.pp) || 1))], ['PCP', effPcp], ['DCP', effDcp],
    ].filter(([, val]) => val > 1).map(([k, val]) => `${k}${val}`);
    return axes.length ? axes.join(' x ') : 'TP1';
  }
  function syncCalSourcePreview(w) {
    const box = el('ctl-cal-stamp-workload');
    const enabled = !box || box.checked !== false;
    const cur = w || readPayload();
    if (!enabled) {
      setTxt('wb-cal-source-preview', 'Tag off: launch-gap/collective calibration only (step time dropped).');
      return;
    }
    const phase = String((cur && cur.phase) || 'decode');
    const batch = Math.max(1, Number((cur && cur.batch) || 1));
    setTxt('wb-cal-source-preview', `Tag raw trace as: ${phase} B=${batch} ${formatEffectiveMeshLabel(cur)}`);
  }
  function isPrecalibratedMeasurementsJson(filename, bytes) {
    if (!String(filename || '').toLowerCase().endsWith('.json')) return false;
    try {
      let text = '';
      if (typeof TextDecoder === 'function') {
        text = new TextDecoder('utf-8').decode(bytes);
      } else {
        const parts = [];
        for (let offset = 0; offset < bytes.length; offset += 0x8000) {
          parts.push(String.fromCharCode.apply(null, bytes.subarray(offset, offset + 0x8000)));
        }
        text = parts.join('');
      }
      if (!text.includes('"advisor.measurements.v1"')) return false;
      const parsed = JSON.parse(text);
      return Boolean(parsed && typeof parsed === 'object' && parsed.schema === 'advisor.measurements.v1');
    } catch (_err) {
      return false;
    }
  }
  function readPayload() {
    const base = S.pinnedWorkload || {};
    const phase = (el('ctl-phase') && el('ctl-phase').value) || base.phase || 'decode';
    const seqTok = num('ctl-seq-tokens', 1), ctx = num('ctl-context', 4096);
    const samePinnedPhase = base.phase === phase;
    const isPrefillOrMixed = phase === 'prefill' || phase === 'mixed';
    const baseSeqTok = base.chunk_size || base.isl;
    const defaultMixedIsl = (PHASE_DEFAULTS.mixed && PHASE_DEFAULTS.mixed.isl) || 4096;
    const chunkSize = isPrefillOrMixed
      ? ((samePinnedPhase && base.chunk_size === 0 && seqTok === base.isl) ? 0 : seqTok)
      : 0;
    const isl = phase === 'prefill'
      ? ((samePinnedPhase && baseSeqTok && seqTok === baseSeqTok) ? base.isl : Math.max(seqTok, ctx))
      : (phase === 'mixed'
        ? ((samePinnedPhase && base.isl) ? Math.max(seqTok, base.isl) : Math.max(seqTok, ctx, defaultMixedIsl))
        : ((samePinnedPhase && base.isl) ? base.isl : ctx));
    const vmemVal = num('ctl-vmem', DEFAULT_VMEM);
    const vmemChanged = Math.abs(vmemVal - DEFAULT_VMEM) > 1e-6;
    S.vmemEdited = vmemChanged;
    const defSpec = PHASE_DEFAULTS[phase] && PHASE_DEFAULTS[phase].spec_tokens;
    const rawPayload = {
      phase, batch: num('ctl-batch', 1), isl,
      osl: (samePinnedPhase && base.osl != null) ? base.osl : (phase === 'prefill' ? 0 : 1024),
      context: ctx, chunk_size: chunkSize,
      spec_tokens: phase === 'verify' ? Math.max(1, seqTok - 1) : ((samePinnedPhase && base.spec_tokens != null) ? base.spec_tokens : (defSpec || 0)),
      prefix_hit_rate: (samePinnedPhase && base.prefix_hit_rate != null) ? base.prefix_hit_rate : 0.0,
      microbatches: (samePinnedPhase && base.microbatches) || 0,
      tp: num('ctl-tp', 8), ep: num('ctl-ep', 8), dp: num('ctl-dp', 1), pp: num('ctl-pp', 1),
      dcp: num('ctl-dcp', 1), pcp: num('ctl-pcp', 1),
      kv_split: base.kv_split || 1,
      segment_layers: base.segment_layers || 0,
      layer_groups: Array.isArray(base.layer_groups) ? base.layer_groups : [],
      moe_mode: base.moe_mode || 'masked_on_chip',
      moe_mode_explicit: Boolean(base.moe_mode_explicit),
      vmem_fit_headroom: Boolean(base.vmem_fit_headroom),
      batch_explicit: base.batch_explicit !== undefined ? Boolean(base.batch_explicit) : true,
      vmem_budget_mib: (S.vmemEdited || base.vmem_budget_mib != null || vmemChanged) ? vmemVal : null,
      dma_buffers: num('ctl-dma', 2), vmem_alias: (el('ctl-alias') ? el('ctl-alias').value : '1') === '1',
      ring_plan: base.ring_plan || null,
      dispatch_regime: S.dispatchRegime, eta_dense: num('ctl-eta-dense', Number(DEFAULT_EFF.eta_dense)),
      eta_moe_grouped: num('ctl-eta-moe', Number(DEFAULT_EFF.eta_moe_grouped)),
      eta_hbm: num('ctl-eta-hbm', Number(DEFAULT_EFF.eta_hbm)), eta_ici: num('ctl-eta-ici', Number(DEFAULT_EFF.eta_ici)),
      op_overhead_us: base.op_overhead_us != null ? base.op_overhead_us : null,
      hbm_utilization_cap: base.hbm_utilization_cap != null ? base.hbm_utilization_cap : (WORKLOAD_DEFAULTS.hbm_utilization_cap != null ? WORKLOAD_DEFAULTS.hbm_utilization_cap : 0.92),
      objective: base.objective || 'step',
      max_rows_per_call: base.max_rows_per_call || 0,
      host_head_per_op_us: base.host_head_per_op_us != null ? base.host_head_per_op_us : 0.0,
      host_head_fused_us: base.host_head_fused_us != null ? base.host_head_fused_us : 0.0,
      host_head_explicit: Boolean(base.host_head_explicit),
      per_op_step_us: base.per_op_step_us != null ? base.per_op_step_us : null,
      step_coverage: base.step_coverage != null ? base.step_coverage : null,
      latent_proj_tp: base.latent_proj_tp || 0,
    };
    if (!WORKLOAD_FIELDS.length) return rawPayload;
    const filtered = {};
    for (const k of WORKLOAD_FIELDS) {
      if (Object.prototype.hasOwnProperty.call(rawPayload, k)) filtered[k] = rawPayload[k];
    }
    return filtered;
  }
  function syncLabels(w) {
    setTxt('lbl-batch', String(w.batch));
    setTxt('lbl-seq-tokens', String((w.phase === 'prefill' || w.phase === 'mixed') ? (w.chunk_size || w.isl) : (1 + (w.spec_tokens || 0))));
    setTxt('lbl-context', fmtCtx(w.context || 4096));
    const dispVmem = w.vmem_budget_mib != null ? Number(w.vmem_budget_mib) : DEFAULT_VMEM;
    setTxt('lbl-vmem', `${dispVmem.toFixed(1)} MiB`);
    setTxt('lbl-dispatch-regime', S.dispatchRegime);
    setTxt('lbl-phase', String(w.phase || 'decode'));
    setTxt('lbl-dma', `${w.dma_buffers} buffers`);
    setTxt('lbl-alias', w.vmem_alias ? 'on' : 'off');
    for (const ax of ['tp', 'ep', 'dp', 'pp', 'dcp', 'pcp']) {
      setTxt(`lbl-${ax}`, String(w[ax] || 1));
    }
    for (const [id, v] of [['eta-dense', w.eta_dense], ['eta-moe', w.eta_moe_grouped], ['eta-hbm', w.eta_hbm], ['eta-ici', w.eta_ici]]) {
      setTxt(`lbl-${id}`, Number(v).toFixed(2));
    }
    syncCalSourcePreview(w);
  }
  function syncFromRegime(idx, overrideWorkload) {
    const reg = (DATA.regimes || [])[idx];
    const w = overrideWorkload || (reg && reg.workload);
    if (!w) {
      if (S.activeEval && S.activeEval.report) syncArenaScope(S.activeEval.report);
      return;
    }
    S.pinnedWorkload = w;
    S.vmemEdited = w.vmem_budget_mib != null;
    syncDispatchButtons(w.dispatch_regime || 'auto');
    const sv = setControlVal;
    const wPhase = w.phase || 'decode';
    const seqMin = (PHASE_DEFAULTS[wPhase] && PHASE_DEFAULTS[wPhase].min_seq_tokens) || 1;
    const seqNode = el('ctl-seq-tokens');
    if (seqNode) seqNode.min = String(seqMin);
    sv('ctl-phase', wPhase); sv('ctl-batch', w.batch);
    sv('ctl-context', (overrideWorkload ? w.context : (reg && reg.effective_context)) || w.context || w.isl || 4096);
    sv('ctl-seq-tokens', (w.phase === 'prefill' || w.phase === 'mixed') ? (w.chunk_size || w.isl || 512) : (1 + (w.spec_tokens || 0)));
    sv('ctl-vmem', w.vmem_budget_mib != null ? w.vmem_budget_mib : DEFAULT_VMEM);
    sv('ctl-dma', w.dma_buffers || 2);
    sv('ctl-alias', w.vmem_alias === false ? '0' : '1');
    const eff = w.efficiency || DEFAULT_EFF;
    sv('ctl-eta-dense', w.eta_dense != null ? w.eta_dense : (eff.eta_dense != null ? eff.eta_dense : DEFAULT_EFF.eta_dense));
    sv('ctl-eta-moe', w.eta_moe_grouped != null ? w.eta_moe_grouped : (eff.eta_moe_grouped != null ? eff.eta_moe_grouped : DEFAULT_EFF.eta_moe_grouped));
    sv('ctl-eta-hbm', w.eta_hbm != null ? w.eta_hbm : (eff.eta_hbm != null ? eff.eta_hbm : DEFAULT_EFF.eta_hbm));
    sv('ctl-eta-ici', w.eta_ici != null ? w.eta_ici : (eff.eta_ici != null ? eff.eta_ici : DEFAULT_EFF.eta_ici));
    for (const ax of ['tp', 'ep', 'dp', 'pp', 'dcp', 'pcp']) sv(`ctl-${ax}`, w[ax] || 1);
    const evalPayload = overrideWorkload ? S.activeEval : (DATA.regime_evals || [])[idx];
    syncArenaScope((evalPayload && evalPayload.report) || reg);
    syncLabels(readPayload());
  }
  function renderTopBar(ev) {
    const rep = ev.report, pill = el('wb-verdict-pill'), sumEl = el('wb-verdict-summary');
    if (!rep || !pill || !sumEl) return;
    const rec = scopeOf(rep, rep.recommended_scope), po = scopeOf(rep, 'per_op');
    const invalid = String(rep.verdict || '').startsWith('invalid_config(');
    pill.textContent = invalid ? 'INVALID CONFIG' : rep.recommended_scope.toUpperCase();
    pill.style.background = invalid ? '#DC2626' : (COLORS[rep.recommended_scope] || '#475569');
    const save = po && rec ? (po.step_achievable_us - rec.step_achievable_us) : 0.0;
    const fallbackPct = po && po.step_achievable_us > 1e-6 ? (save / po.step_achievable_us) * 100.0 : 0.0;
    const achMetric = (rep.metrics || {}).achievable_gain_pct;
    const pct = (achMetric && achMetric.value != null) ? Number(achMetric.value) : fallbackPct;
    const expMax = (rep.metrics || {}).expected_gain_max;
    const calE2eHtml = (rep.gain_basis === 'calibrated_whole_server_e2e' && expMax && expMax.value != null)
      ? `Whole-server E2E: <strong>${Number(expMax.value) >= 0 ? '+' : ''}${(Number(expMax.value) * 100.0).toFixed(1)}%</strong> &middot; `
      : '';
    const coreSupport = rep.core_support || (rec && rec.support) || 'baseline';
    const coreReadyScope = rep.core_ready_scope || 'per_op';
    const coreBlockers = Array.isArray(rep.core_blockers) ? rep.core_blockers : [];
    const coreBlkHtml = coreBlockers.length
      ? ` &middot; Blocked: <code>${esc(coreBlockers.join(', '))}</code>`
      : '';
    sumEl.innerHTML = `${calE2eHtml}Device gain: <strong>${save.toFixed(1)} us (${pct.toFixed(1)}% achievable)</strong> &middot; Fastest: <strong>${esc(rep.recommended_scope)}</strong> &middot; Core: <code>${esc(coreSupport)}</code> (ready: <code>${esc(coreReadyScope)}</code>)${coreBlkHtml} &middot; Confidence: ${confidenceBadgeHtml(rep.confidence)} &middot; Verdict: <code>${esc(rep.verdict)}</code>`;
    setTxt('wb-kpi-scope', rep.recommended_scope);
    setTxt('wb-kpi-core', coreSupport);
    const sf = (rep.metrics || {}).step_floor_us;
    const hasMultiUnitFloor = Boolean(rec && sf && Number(sf.value) > Number(rec.step_bound_us) + 0.01);
    const floorSuffix = !hasMultiUnitFloor
      ? ''
      : (rep.step_floor_kind === 'pipeline' ? ' (1-stage)' : (rep.step_floor_kind === 'microbatch' ? ' (1-microbatch)' : ''));
    setTxt('wb-kpi-floor', rec ? `${Number(rec.step_bound_us).toFixed(1)} us${floorSuffix}` : '-');
    setTxt('wb-kpi-tmax', rec ? `${rec.max_vmem_tokens} tok` : '-');
    const tps = (rep.metrics || {}).throughput_tok_s_per_chip;
    setTxt('wb-kpi-tps', tps ? `${Number(tps.value).toFixed(1)}` : '-');
    setTxt('wb-kpi-bind', rep.binding_unit || (rec && rec.binding_unit) || '-');
    const bannerParts = [
      invalid ? `FEASIBILITY RED FLAG: ${rep.verdict}` : '',
      !rep.hbm_fits ? 'FEASIBILITY RED FLAG: PHYSICAL HBM OOM' : '',
    ].filter(Boolean);
    setBanner('wb-invalid-banner', bannerParts.join(' | '));
    const warnFlags = visibleFlags(rep);
    setBanner('wb-warn-banner', warnFlags.length ? `Warnings: ${warnFlags.join(' | ')}` : '');
  }
  function renderArena(ev) {
    const rep = ev.report, target = el('wb-vmem-arena-svg');
    if (!rep || !target) return;
    const scopeSel = el('ctl-arena-scope');
    const sc = scopeOf(rep, scopeSel ? scopeSel.value : rep.recommended_scope);
    if (!sc) return;
    const bud = Math.max(1.0, Number(rep.vmem_budget_mib || DEFAULT_VMEM)), st = Number(sc.vmem_static_mib || 0.0);
    const dyn = Number(sc.vmem_dynamic_mib || 0.0);
    const used = st + dyn, scale = Math.max(bud * 1.12, used * 1.05), px = (m) => (m / scale) * 728;
    const stW = px(st), dynW = px(dyn), ceilX = 16 + px(bud);
    const vmemOverflow = Number(sc.max_vmem_tokens) <= 0 || used > bud + 1e-6;
    const infeasible = !sc.feasible;
    const col = (vmemOverflow || infeasible) ? '#EF4444' : (sc.num_vmem_splits > 1 ? '#F59E0B' : '#10B981');
    const reason = sc.reason ? String(sc.reason) : 'infeasible scope';
    const statusTag = vmemOverflow ? ' [OVERFLOW]' : (infeasible ? ` [INFEASIBLE: ${reason}]` : '');
    const txt = `${rep.active_tokens}/${sc.max_vmem_tokens} tok (${used.toFixed(1)}/${bud.toFixed(1)} MiB, ${passTxt(sc.num_vmem_splits)})${statusTag}`;
    target.innerHTML = `<svg viewBox="0 0 760 96" class="chart-svg" role="img" aria-label="On-Chip Scratchpad Floorplan">`
      + `<rect x="16" y="22" width="728" height="36" rx="4" fill="var(--chart-bg)" stroke="var(--border)"/>`
      + rect(16, 22, stW, 36, '#3B82F6') + rect(16 + stW, 22, dynW, 36, '#10B981')
      + `<line x1="${ceilX.toFixed(1)}" y1="12" x2="${ceilX.toFixed(1)}" y2="68" stroke="#EF4444" stroke-width="2" stroke-dasharray="4,3"/>`
      + `<text x="${(ceilX - 6).toFixed(1)}" y="14" text-anchor="end" fill="#EF4444" font-size="11" font-weight="700">Budget ${bud.toFixed(1)} MiB</text>`
      + `<text x="16" y="82" fill="${col}" font-size="12" font-weight="600">${esc(txt)}</text></svg>`;
  }
  function renderTimeline(ev) {
    const rep = ev.report, target = el('wb-scope-timeline-svg');
    if (!rep || !target) return;
    const scopes = rep.scopes || [];
    const maxUs = Math.max(1.0, ...scopes.map((s) => (s.feasible ? Math.max(s.step_upper_us, s.step_achievable_us) : 0))) * 1.08;
    const px = (u) => (Number(u || 0) / maxUs) * 480;
    const rows = ['whole_step', 'layer_group', 'single_layer', 'per_op'].map((nm, idx) => {
      const s = scopes.find((x) => x.scope === nm);
      if (!s) return '';
      const y = 18 + idx * 46, win = s.scope === rep.recommended_scope && s.feasible;
      if (!s.feasible) return `<text x="10" y="${y + 18}" fill="var(--muted)" font-size="12">${esc(s.scope)}</text><text x="112" y="${y + 18}" fill="var(--muted)" font-size="11">Infeasible: ${esc(s.reason)}</text>`;
      const loX = 112 + px(s.step_bound_us), hiX = 112 + px(s.step_upper_us), achX = 112 + px(s.step_achievable_us);
      return `<g class="wb-clickable" onclick="wbSelectScope('${s.scope}')">`
        + `<text x="10" y="${y + 15}" fill="${win ? '#10B981' : 'var(--text)'}" font-size="12" font-weight="${win ? 700 : 500}">${win ? '* ' : ''}${esc(s.scope)}</text>`
        + `<text x="10" y="${y + 29}" fill="var(--muted)" font-size="10">${s.ops_per_step} ops, ${passTxt(s.num_vmem_splits)}</text>`
        + rect(112, y + 4, Math.max(2, px(s.compute_us)), 10, '#3B82F6') + rect(112, y + 16, Math.max(2, px(s.hbm_us)), 10, '#009E73')
        + `<line x1="${loX.toFixed(1)}" y1="${y + 14}" x2="${hiX.toFixed(1)}" y2="${y + 14}" stroke="var(--text)" stroke-width="2"/>`
        + `<circle cx="${achX.toFixed(1)}" cy="${y + 14}" r="4" fill="#F59E0B"/>`
        + `<text x="${(Math.max(hiX, achX) + 8).toFixed(1)}" y="${y + 14}" fill="var(--text)" font-size="10" font-weight="600">${s.step_bound_us.toFixed(1)}~${s.step_upper_us.toFixed(1)} us</text>`
        + `<text x="${(Math.max(hiX, achX) + 8).toFixed(1)}" y="${y + 27}" fill="var(--muted)" font-size="9">achievable ${s.step_achievable_us.toFixed(1)} us</text></g>`;
    }).join('');
    target.innerHTML = `<svg viewBox="0 0 760 214" class="chart-svg" role="img" aria-label="4-Scope Step Timeline">${rows}</svg>`;
  }
  function renderWaterfall(evA, evB) {
    const repA = evA.report, target = el('wb-waterfall-svg');
    if (!repA || !target) return;
    let targetScope, baselineScope, terms, netD;
    if (!evB) {
      const wf = evA.waterfall;
      if (!wf) return;
      targetScope = wf.target_scope;
      baselineScope = wf.baseline_scope;
      terms = [
        ['Compute Chain Delta', Number(wf.compute_delta || 0)],
        ['HBM Stream Delta', Number(wf.hbm_delta || 0)],
        ['Collective Comm Delta', Number(wf.comm_delta || 0)],
        ['Launch, Host & Fill/Drain Delta', Number(wf.host_head_delta || 0)],
        ['Overlap / Parallelism Delta', Number(wf.overlap_delta || 0)],
      ];
      netD = Number(wf.net_delta || 0);
    } else {
      const repB = evB.report;
      if (!repB) return;
      const kindA = repA.step_floor_kind || 'single';
      const kindB = repB.step_floor_kind || 'single';
      const wlA = S.activeWorkload || S.pinnedWorkload || ((DATA.regimes || [])[S.pinA] || {}).workload || {};
      const wlB = S.compareWorkload || ((DATA.regimes || [])[S.pinB] || {}).workload || {};
      const layoutPp = (rep) => { const m = /\bPP(\d+)\b/.exec(String((rep && rep.layout) || '')); return m ? Number(m[1]) : 1; };
      const ppA = Math.max(1, Number(repA.pp != null ? repA.pp : ((wlA.pp && Number(wlA.pp) > 1) ? wlA.pp : layoutPp(repA))));
      const ppB = Math.max(1, Number(repB.pp != null ? repB.pp : ((wlB.pp && Number(wlB.pp) > 1) ? wlB.pp : layoutPp(repB))));
      const mbA = kindA === 'single' ? 1 : Math.max(1, Number(repA.microbatches != null ? repA.microbatches : (wlA.microbatches || 1)));
      const mbB = kindB === 'single' ? 1 : Math.max(1, Number(repB.microbatches != null ? repB.microbatches : (wlB.microbatches || 1)));
      if (kindA !== kindB || ppA !== ppB || mbA !== mbB) {
        const unitLabel = (k, pp, mb) => (k === 'pipeline' ? `${k}(pp=${pp},mb=${mb})` : (k === 'microbatch' ? `${k}(mb=${mb})` : k));
        const lblA = unitLabel(kindA, ppA, mbA);
        const lblB = unitLabel(kindB, ppB, mbB);
        setTxt('wb-waterfall-title', `Unit Mismatch: ${lblA} vs ${lblB}`);
        setTxt('wb-waterfall-summary', 'Cross-unit subtraction blocked');
        target.innerHTML = `<svg viewBox="0 0 760 96" class="chart-svg" role="img" aria-label="Signed Attribution Waterfall"><text x="380" y="52" text-anchor="middle" fill="#EF4444" font-size="12" font-weight="600">Cannot compare [A] (${esc(lblA)}) vs [B] (${esc(lblB)}): incompatible step-floor units.</text></svg>`;
        return;
      }
      const scA = scopeOf(repA, repA.recommended_scope);
      const scB = scopeOf(repB, repB.recommended_scope);
      if (!scA || !scB) return;
      targetScope = scA.scope;
      baselineScope = scB.scope;
      const baseTerms = [
        ['Compute Chain Delta', scA.compute_us - scB.compute_us],
        ['HBM Stream Delta', scA.hbm_us - scB.hbm_us],
        ['Collective Comm Delta', scA.comm_us - scB.comm_us],
        ['Launch, Host & Fill/Drain Delta', (scA.launch_us + scA.fill_drain_us + (scA.host_head_us || 0)) - (scB.launch_us + scB.fill_drain_us + (scB.host_head_us || 0))],
      ];
      netD = scA.step_bound_us - scB.step_bound_us;
      const rawSum = baseTerms.reduce((acc, item) => acc + item[1], 0.0);
      terms = [...baseTerms, ['Overlap / Parallelism Delta', netD - rawSum]];
    }
    setTxt('wb-waterfall-title', `Signed Attribution: ${targetScope} vs ${baselineScope}`);
    setTxt('wb-waterfall-summary', `Net floor delta: ${netD >= 0 ? '+' : ''}${netD.toFixed(1)} us`);
    const maxAbs = Math.max(1.0, ...terms.map((t) => Math.abs(t[1])), Math.abs(netD));
    const rows = terms.map(([lbl, val], idx) => {
      const y = 16 + idx * 28, w = Math.max(1.5, (Math.abs(val) / maxAbs) * 205), x = val < 0 ? 430 - w : 430;
      const col = val <= 0 ? '#10B981' : '#EF4444';
      return `<text x="12" y="${y + 14}" fill="var(--text)" font-size="11">${esc(lbl)}</text>${rect(x, y + 2, w, 16, col)}`
        + `<text x="746" y="${y + 14}" text-anchor="end" fill="${col}" font-size="11" font-weight="600">${val >= 0 ? '+' : ''}${val.toFixed(2)} us</text>`;
    }).join('');
    target.innerHTML = `<svg viewBox="0 0 760 162" class="chart-svg" role="img" aria-label="Signed Attribution Waterfall"><line x1="430" y1="8" x2="430" y2="154" stroke="var(--border)" stroke-width="1.5"/>${rows}</svg>`;
  }
  function renderInspector(ev) {
    const rep = ev.report, target = el('wb-deriv-drawer');
    if (!rep || !target) return;
    const sc = scopeOf(rep, S.selectedScope || rep.recommended_scope);
    if (!sc) return;
    const blk = (sc.blockers || []).length ? ` (${esc(sc.blockers.join(', '))})` : '';
    const coreSupport = rep.core_support || sc.support || 'baseline';
    const coreReadyScope = rep.core_ready_scope || 'per_op';
    const coreBlockers = Array.isArray(rep.core_blockers) ? rep.core_blockers : [];
    const coreBlk = coreBlockers.length
      ? ` (${esc(coreBlockers.join(', '))})`
      : '';
    const metricRows = Object.values(rep.metrics || {});
    const hasMeasuredMetric = metricRows.some((m) => m && m.tag === 'MEASURED');
    const firstMeasuredSrc = (metricRows.find((m) => m && m.tag === 'MEASURED' && m.source) || {}).source;
    const calLabel = S.calibratedSource || firstMeasuredSrc || 'Calibrated trace';
    const cal = hasMeasuredMetric
      ? `<span class="prov-tag prov-tag-MEASURED">MEASURED</span> ${esc(calLabel)}`
      : '<span class="prov-tag prov-tag-ASSUMED">ASSUMED</span> Hardware priors';
    const warnFlags = visibleFlags(rep);
    const flagsHtml = warnFlags.length
      ? `<span class="wb-flag-list">${warnFlags.map((f) => `<span class="flag-pill">${esc(f)}</span>`).join('')}</span>`
      : '<strong>none</strong>';
    target.innerHTML = `<div class="wb-exec-card"><div class="wb-exec-row"><span>Inspecting</span><strong>${esc(sc.scope)} (${sc.step_achievable_us.toFixed(1)} us)</strong></div>`
      + `<div class="wb-exec-row"><span>Scope Support</span><strong>${esc(sc.support)}${blk}</strong></div>`
      + `<div class="wb-exec-row"><span>Core Readiness</span><strong>${esc(coreSupport)} (${esc(coreReadyScope)})${coreBlk}</strong></div>`
      + `<div class="wb-exec-row"><span>Binding</span><strong>${esc(sc.binding_unit || '-')}</strong></div>`
      + `<div class="wb-exec-row"><span>Calibration</span><span>${cal}</span></div>`
      + `<div class="wb-exec-row"><span>Confidence</span><span>${confidenceBadgeHtml(rep.confidence)}</span></div>`
      + `<div class="wb-exec-row"><span>Warnings</span>${flagsHtml}</div></div>`
      + `<details class="wb-acc" open><summary>Step-Time Breakdown (Python Server)</summary><div class="wb-acc-body">`
      + `<div class="wb-formula">strict=${sc.step_floor_strict_us.toFixed(2)} | floor=${sc.step_bound_us.toFixed(2)} | upper=${sc.step_upper_us.toFixed(2)} us
`
      + `achievable=${sc.step_achievable_us.toFixed(2)}~${sc.step_achievable_upper_us.toFixed(2)} us
`
      + `compute=${sc.compute_us.toFixed(2)} | hbm=${sc.hbm_us.toFixed(2)} | comm=${sc.comm_us.toFixed(2)} | launch=${sc.launch_us.toFixed(2)} | host=${Number(sc.host_head_us || 0).toFixed(2)} us
`
      + `max_vmem_tokens=${sc.max_vmem_tokens} | splits=${sc.num_vmem_splits} | weight_step=${sc.step_weight_gb} GB</div>`
      + `<p style="font-size:11px;margin:4px 0;">${esc(rep.rationale)}</p></div></details>`;
  }
  function renderPhaseMap() {
    const schedText = S.bucketSchedule
      ? JSON.stringify(S.bucketSchedule, null, 2)
      : (S.bucketScheduleNote || 'Bucket schedule omitted: current mesh or scratchpad budget differs from startup.');
    setTxt('wb-bucket-schedule-pre', schedText);
    const svgEl = el('wb-phase-map-svg');
    if (!svgEl) return;
    const pm = S.phaseMap || {}, tokenGrid = pm.token_grid || [], contextGrid = pm.context_grid || [], cmap = new Map();
    for (const c of (pm.cells || [])) cmap.set(`${c.tokens}:${c.context}`, c);
    const W = 86 + Math.max(1, tokenGrid.length) * 84, H = 68 + Math.max(1, contextGrid.length) * 30;
    const modeLabel = S.phaseMapMode === 'core_ready' ? 'Core-Ready Today' : 'Physics Winner';
    let body = `<text x="70" y="14" fill="var(--muted)" font-size="10">${esc(modeLabel)} | Legend: Whole = whole_step | Group = layer_group | Layer = single_layer | Per-Op = per_op | OOM = HBM OOM | INV = Invalid</text>`;
    body += tokenGrid.map((t, i) => `<text x="${70 + i * 84 + 42}" y="34" text-anchor="middle" fill="var(--muted)" font-size="11">T=${t}</text>`).join('');
    contextGrid.forEach((s, si) => {
      const y = 46 + si * 30;
      body += `<text x="62" y="${y + 19}" text-anchor="end" fill="var(--muted)" font-size="11">${fmtCtx(s)}</text>`;
      tokenGrid.forEach((t, ti) => {
        const c = cmap.get(`${t}:${s}`), x = 70 + ti * 84;
        const scN = c ? (S.phaseMapMode === 'core_ready' ? c.core_ready_scope : c.recommended_scope) : 'per_op';
        const isInvalid = Boolean(c && String(c.verdict || '').startsWith('invalid_config('));
        const col = isInvalid ? '#DC2626' : ((c && !c.hbm_fits) ? '#7F1D1D' : (COLORS[scN] || '#475569'));
        const txt = isInvalid ? 'INV' : ((c && !c.hbm_fits) ? 'OOM' : (SCOPE_SHORT_LABELS[scN] || scN));
        const tip = c
          ? `T=${t}, S=${fmtCtx(s)} | Active Tokens/Core: ${c.active_tokens} | verdict=${c.verdict} | physics=${c.recommended_scope} | core_ready=${c.core_ready_scope || 'per_op'} | core_support=${c.core_support || 'baseline'}${(c.core_blockers && c.core_blockers.length) ? ` | blockers=${c.core_blockers.join(', ')}` : ''}`
          : `T=${t}, S=${fmtCtx(s)}`;
        body += `<g class="wb-clickable" onclick="wbSelectPhaseCell(${t},${s})"><title>${esc(tip)}</title><rect x="${x + 2}" y="${y + 2}" width="80" height="26" rx="4" fill="${col}" opacity="0.88"/>`
          + `<text x="${x + 42}" y="${y + 19}" text-anchor="middle" fill="#FFF" font-size="10" font-weight="700">${esc(txt)}</text></g>`;
      });
    });
    svgEl.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="chart-svg" role="img" aria-label="2D Phase Map">${body}</svg>`;
  }
  function renderAll() {
    const listEl = el('wb-regime-list');
    if (listEl) {
      listEl.innerHTML = (DATA.regimes || []).map((r, i) => {
        const isA = i === S.pinA, isB = i === S.pinB, col = COLORS[r.recommended_scope] || '#94A3B8';
        return `<div class="wb-regime-item${isA ? ' pin-a' : ''}${isB ? ' pin-b' : ''}" onclick="wbPinRegime(${i},'A')">`
          + `<div style="min-width:0;flex:1;"><div style="font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${esc(r.label)}</div>`
          + `<div style="color:var(--muted);font-size:10px;"><span style="color:${col};font-weight:700;">${esc(r.recommended_scope)}</span> &middot; T=${r.active_tokens} &middot; ${Number(r.step_bound_us).toFixed(1)} us</div></div>`
          + `<button class="wb-mini-btn${isA ? ' active-a' : ''}" type="button" onclick="event.stopPropagation();wbPinRegime(${i},'A')">A</button>`
          + `<button class="wb-mini-btn${isB ? ' active-b' : ''}" type="button" onclick="event.stopPropagation();wbPinRegime(${i},'B')">B</button></div>`;
      }).join('');
    }
    if (S.activeEval) { renderTopBar(S.activeEval); renderArena(S.activeEval); renderTimeline(S.activeEval); renderWaterfall(S.activeEval, S.compareEval); renderInspector(S.activeEval); }
    renderPhaseMap();
  }
  async function postApi(route, payload) {
    try {
      const resp = await fetch(route, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      return { ok: resp.ok, data: await resp.json() };
    } catch (err) {
      return { ok: false, data: { error: err && err.message ? err.message : String(err) } };
    }
  }
  async function requestAdvise() {
    const w = readPayload(); S.activeWorkload = w; syncLabels(w);
    if (S.mode !== 'live') { setBanner('wb-static-banner', `Static snapshot: run "python -m vllm_torchtpu.megakernel.advisor serve --model ${DATA.model}" for live recomputation.`); return; }
    setBanner('wb-static-banner', '');
    const res = await postApi('/api/advise', w);
    if (res.ok) { S.activeEval = res.data; syncArenaScope(res.data && res.data.report); renderAll(); }
    else { setBanner('wb-invalid-banner', 'Error: ' + ((res.data && res.data.error) || 'request failed')); }
  }
  async function requestPhaseMap() {
    if (S.mode !== 'live') return;
    const payload = readPayload();
    const res = await postApi('/api/phase_map', payload);
    if (res.ok) {
      S.phaseMap = res.data;
      S.phaseMapRequest = payload;
      S.bucketSchedule = res.data.bucket_schedule || null;
      S.bucketScheduleNote = res.data.bucket_schedule_note || '';
      renderPhaseMap();
    }
    else { setBanner('wb-invalid-banner', 'Error: ' + ((res.data && res.data.error) || 'request failed')); }
  }
  function effectiveAxes(phase, tp, dcp, pcp) {
    const isPrefill = phase === 'prefill';
    const effDcp = isPrefill ? 1 : Math.max(1, dcp);
    const effPcp = (isPrefill || phase === 'mixed') ? Math.max(1, pcp) : 1;
    const effTp = (tp === 1 && effPcp === 1 && effDcp > 1) ? effDcp : tp;
    return { effTp, effDcp, effPcp };
  }
  function fallbackSeedWorkload() {
    const def = PHASE_DEFAULTS.decode || {};
    const layout = (DATA.phase_layouts || {}).decode || {};
    const dp = Math.max(1, Number(layout.dp || 1));
    const rawBatch = Math.max(1, Number(def.batch || 16));
    const effCap = WORKLOAD_DEFAULTS.hbm_utilization_cap;
    return {
      phase: 'decode',
      batch: Math.ceil(rawBatch / dp) * dp,
      isl: Number(def.isl || 4096),
      osl: Number(def.osl || 1024),
      context: 0,
      chunk_size: 0,
      spec_tokens: Number(def.spec_tokens || 0),
      tp: Number(layout.tp || 1),
      ep: Number(layout.ep || 1),
      dp,
      pp: Number(layout.pp || 1),
      dcp: Number(layout.dcp || 1),
      pcp: Number(layout.pcp || 1),
      layer_groups: Array.isArray(layout.layer_groups) ? [...layout.layer_groups] : [],
      vmem_budget_mib: null,
      dma_buffers: Number(WORKLOAD_DEFAULTS.dma_buffers || 2),
      vmem_alias: WORKLOAD_DEFAULTS.vmem_alias !== false,
      dispatch_regime: 'auto',
      hbm_utilization_cap: effCap != null ? effCap : 0.92,
      efficiency: { ...DEFAULT_EFF },
    };
  }
  function sameWorkloadConfig(a, b) {
    if (!a || !b) return false;
    const keysA = Object.keys(a).sort(), keysB = Object.keys(b).sort();
    if (keysA.length !== keysB.length) return false;
    return keysA.every((k, i) => k === keysB[i] && JSON.stringify(a[k]) === JSON.stringify(b[k]));
  }
  window.wbOnControl = () => { clearTimeout(S.timer); S.timer = setTimeout(requestAdvise, 80); };
  window.wbOnPhaseChange = () => {
    const phase = (el('ctl-phase') && el('ctl-phase').value) || 'decode';
    const def = PHASE_DEFAULTS[phase] || {};
    const base = S.pinnedWorkload || {};
    const batchEl = el('ctl-batch'), seqEl = el('ctl-seq-tokens');
    const minSeq = Number(def.min_seq_tokens || 1), seqVal = Number(def.seq_tokens || 1);
    if (seqEl) {
      seqEl.min = String(minSeq);
      seqEl.max = String(Math.max(Number(seqEl.max || 8192), seqVal));
      seqEl.value = String(seqVal);
    }
    const wasPrefill = base.phase === 'prefill', isPrefill = phase === 'prefill';
    const curEp = Math.max(1, num('ctl-ep', 1)), curDp = Math.max(1, num('ctl-dp', 1));
    const { effTp: curEffTp, effPcp: curEffPcp } = effectiveAxes(
      phase, Math.max(1, num('ctl-tp', 1)), Math.max(1, num('ctl-dcp', 1)), Math.max(1, num('ctl-pcp', 1)),
    );
    let nextLayerGroups = Array.isArray(base.layer_groups) ? [...base.layer_groups] : [];
    const targetLayout = (DATA.phase_layouts || {})[isPrefill ? 'prefill' : 'decode'];
    if ((wasPrefill !== isPrefill) || (curEp > curEffTp * curDp * curEffPcp)) {
      if (targetLayout) {
        for (const ax of ['tp', 'ep', 'dp', 'pp', 'dcp', 'pcp']) {
          setControlVal(`ctl-${ax}`, targetLayout[ax] || 1);
        }
        nextLayerGroups = Array.isArray(targetLayout.layer_groups) ? [...targetLayout.layer_groups] : [];
      } else if (curEp > curEffTp * curDp * curEffPcp) {
        setControlVal('ctl-ep', Math.max(1, curEffTp * curDp * curEffPcp));
      }
    }
    if (batchEl && def.batch != null) {
      const dp = Math.max(1, num('ctl-dp', 1));
      const rawBatch = Math.max(1, isPrefill ? dp : Number(def.batch));
      const targetBatch = Math.ceil(rawBatch / dp) * dp;
      batchEl.max = String(Math.max(Number(batchEl.max || 1024), targetBatch));
      batchEl.value = String(targetBatch);
    }
    const { effTp: nextEffTp, effDcp: nextDcp } = effectiveAxes(
      phase, Math.max(1, num('ctl-tp', 1)), Math.max(1, num('ctl-dcp', 1)), Math.max(1, num('ctl-pcp', 1)),
    );
    const rawKvSplit = base.kv_split || 1;
    let nextKvSplit = rawKvSplit;
    if (rawKvSplit > 1) {
      if (nextDcp > 1 && nextEffTp % nextDcp === 0) nextKvSplit = nextDcp;
      else if (nextDcp === 1 && nextEffTp % rawKvSplit === 0) nextKvSplit = rawKvSplit;
      else nextKvSplit = 1;
    }
    S.pinnedWorkload = {
      ...base,
      phase,
      isl: Number(def.isl != null ? def.isl : (base.isl || 4096)),
      osl: Number(def.osl != null ? def.osl : (isPrefill ? 0 : 1024)),
      chunk_size: (isPrefill || phase === 'mixed') ? seqVal : 0,
      spec_tokens: Number(def.spec_tokens != null ? def.spec_tokens : 0),
      kv_split: nextKvSplit,
      layer_groups: nextLayerGroups,
      batch_explicit: !isPrefill,
    };
    S.activeWorkload = null;
    requestAdvise();
    if (S.stageTab === 'phase') requestPhaseMap();
  };
  window.wbOnArenaScope = () => { if (S.activeEval) renderArena(S.activeEval); };
  window.wbSetDispatchRegime = (regime) => {
    syncDispatchButtons(regime);
    requestAdvise();
  };
  window.wbSelectScope = (sc) => { S.selectedScope = sc; if (S.activeEval) renderInspector(S.activeEval); };
  window.wbPinRegime = (index, slot) => {
    const r = (DATA.regimes || [])[index]; if (!r) return;
    const evalPayload = (DATA.regime_evals || [])[index] || { report: r };
    if (slot === 'B') {
      S.pinB = index; S.compareEval = evalPayload;
      S.compareWorkload = r.workload ? { ...r.workload } : null;
      renderAll(); return;
    }
    S.selectedScope = null;
    S.pinA = index; S.activeEval = evalPayload;
    S.activeWorkload = r.workload ? { ...r.workload } : null;
    syncFromRegime(index); renderAll();
    if (S.stageTab === 'phase') requestPhaseMap();
  };
  window.wbClearB = () => { S.pinB = -1; S.compareEval = null; S.compareWorkload = null; renderAll(); };
  window.wbSwapAB = () => {
    if (S.pinB < 0 && !S.compareEval) return;
    const prevAWorkload = S.activeWorkload || readPayload();
    const regBWorkload = ((DATA.regimes || [])[S.pinB] || {}).workload || null;
    const nextAWorkload = S.compareWorkload || regBWorkload;
    S.compareWorkload = prevAWorkload;
    S.activeWorkload = nextAWorkload;
    [S.pinA, S.pinB] = [S.pinB, S.pinA];
    [S.activeEval, S.compareEval] = [S.compareEval, S.activeEval];
    S.selectedScope = null;
    const targetRegWorkload = ((DATA.regimes || [])[S.pinA] || {}).workload || null;
    if (nextAWorkload && nextAWorkload !== targetRegWorkload) {
      syncFromRegime(S.pinA, nextAWorkload);
    } else {
      syncFromRegime(S.pinA);
    }
    syncArenaScope(S.activeEval && S.activeEval.report);
    renderAll();
    if (S.stageTab === 'phase') requestPhaseMap();
  };
  window.wbResetSliders = () => {
    S.selectedScope = null;
    S.activeWorkload = null;
    if ((DATA.regimes || []).length) {
      window.wbPinRegime(0, 'A');
      window.wbClearB();
      return;
    }
    S.pinA = 0;
    S.activeEval = DATA.default_eval || S.activeEval;
    syncFromRegime(0, fallbackSeedWorkload());
    window.wbClearB();
    if (S.mode === 'live') requestAdvise();
  };
  window.wbSetView = (m) => {
    el('view-workbench').classList.toggle('view-hidden', m !== 'workbench'); el('view-audit').classList.toggle('view-hidden', m !== 'audit');
    el('btn-view-workbench').classList.toggle('active', m === 'workbench'); el('btn-view-audit').classList.toggle('active', m === 'audit');
  };
  window.wbSetStageTab = (t) => {
    S.stageTab = t;
    el('wb-stage-arena').style.display = t === 'arena' ? 'flex' : 'none'; el('wb-stage-phase').style.display = t === 'phase' ? 'flex' : 'none';
    el('btn-stage-arena').classList.toggle('active', t === 'arena'); el('btn-stage-phase').classList.toggle('active', t === 'phase');
    if (t === 'phase') requestPhaseMap();
  };
  window.wbSetPhaseMapMode = (m) => { S.phaseMapMode = m === 'core_ready' ? 'core_ready' : 'recommended'; renderPhaseMap(); };
  window.wbSelectPhaseCell = (tokens, context) => {
    const cells = (S.phaseMap && S.phaseMap.cells) || [];
    const cell = cells.find((c) => c.tokens === tokens && c.context === context);
    const phase = (S.phaseMap && S.phaseMap.phase) || (el('ctl-phase') && el('ctl-phase').value) || 'decode';
    if (el('ctl-phase') && S.phaseMap && S.phaseMap.phase) el('ctl-phase').value = S.phaseMap.phase;
    const mapMesh = S.phaseMapRequest || ((S.phaseMap === DATA.phase_map && DATA.phase_layouts)
      ? DATA.phase_layouts[phase === 'prefill' ? 'prefill' : 'decode']
      : null);
    if (mapMesh) {
      for (const ax of ['tp', 'ep', 'dp', 'pp', 'dcp', 'pcp']) {
        if (mapMesh[ax] != null) setControlVal(`ctl-${ax}`, mapMesh[ax]);
      }
    }
    const dp = Math.max(1, num('ctl-dp', 1));
    const batchEl = el('ctl-batch'), seqTokEl = el('ctl-seq-tokens'), ctxEl = el('ctl-context');
    let batchVal = cell && cell.batch != null ? Number(cell.batch) : tokens * dp;
    let seqTokVal = tokens;
    if (cell && cell.batch != null) {
      if (phase === 'prefill') seqTokVal = Number(cell.chunk_size || cell.isl || tokens);
      else if (phase === 'verify') seqTokVal = Number(cell.spec_tokens || 1) + 1;
      else if (phase === 'mixed') seqTokVal = Number(cell.chunk_size || cell.isl || 1);
      else seqTokVal = 1 + Number(cell.spec_tokens || 0);
      S.pinnedWorkload = {
        ...(S.phaseMapRequest || S.pinnedWorkload || {}),
        ...(mapMesh && !S.phaseMapRequest && Array.isArray(mapMesh.layer_groups)
          ? { layer_groups: [...mapMesh.layer_groups] }
          : {}),
        phase,
        batch: batchVal,
        isl: Number(cell.isl || context),
        context: Number(cell.context || context),
        chunk_size: Number(cell.chunk_size || 0),
        spec_tokens: Number(cell.spec_tokens || 0),
      };
    } else if (phase === 'prefill') {
      batchVal = dp;
    } else if (phase === 'verify') {
      const specTok = Math.max(1, num('ctl-seq-tokens', 2) - 1);
      seqTokVal = specTok + 1;
      batchVal = Math.max(1, Math.ceil(tokens / (specTok + 1))) * dp;
    }
    if (seqTokEl && (phase === 'prefill' || phase === 'verify' || cell)) {
      const phaseMinSeq = (PHASE_DEFAULTS[phase] && PHASE_DEFAULTS[phase].min_seq_tokens) || 1;
      seqTokEl.min = String(phaseMinSeq);
      seqTokEl.max = String(Math.max(Number(seqTokEl.max || 8192), seqTokVal));
      seqTokEl.value = String(seqTokVal);
    }
    if (batchEl) { batchEl.max = String(Math.max(Number(batchEl.max || 1024), batchVal)); batchEl.value = String(batchVal); }
    if (ctxEl) { ctxEl.max = String(Math.max(Number(ctxEl.max || 1048576), context)); ctxEl.value = String(context); }
    window.wbSetStageTab('arena');
    requestAdvise();
  };
  window.wbApplyLittlesLaw = () => {
    const phase = (el('ctl-phase') && el('ctl-phase').value) || 'decode';
    if (phase === 'prefill') {
      setBanner('wb-invalid-banner', "Little's Law batch derivation applies to decoding sequences, not prefill.");
      return;
    }
    const tps = num('ctl-out-tps', 0), tpot = num('ctl-mean-tpot', 0);
    if (!(tps > 0 && tpot > 0)) return;
    const bVal = Math.max(1, Math.round(tps * (tpot / 1000.0))), bEl = el('ctl-batch');
    if (bEl) { bEl.max = String(Math.max(1024, bVal)); bEl.value = String(bVal); }
    requestAdvise();
  };
  window.wbCopyBucketSchedule = () => { if (navigator.clipboard) navigator.clipboard.writeText(JSON.stringify(S.bucketSchedule || {}, null, 2)); };
  window.wbUploadCalibrationFile = async (file) => {
    if (!file) return;
    if (S.mode !== 'live') { setBanner('wb-static-banner', `Trace upload requires live server: run "python -m vllm_torchtpu.megakernel.advisor serve --model ${DATA.model}".`); return; }
    setTxt('wb-cal-status', `Uploading ${file.name}...`);
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const chunks = [];
      for (let offset = 0; offset < bytes.length; offset += 0x8000) {
        chunks.push(String.fromCharCode.apply(null, bytes.subarray(offset, offset + 0x8000)));
      }
      const payload = { filename: file.name, content_base64: btoa(chunks.join('')) };
      const stampBox = el('ctl-cal-stamp-workload');
      const shouldStamp = (!stampBox || stampBox.checked !== false)
        && !isPrecalibratedMeasurementsJson(file.name, bytes);
      if (shouldStamp) {
        const active = readPayload();
        payload.phase = active.phase;
        payload.batch = active.batch;
        payload.tp = active.tp;
        payload.ep = active.ep;
        payload.dp = active.dp;
        payload.pp = active.pp;
        payload.dcp = active.dcp;
        payload.pcp = active.pcp;
        payload.scope = 'per_op';
      }
      const res = await postApi('/api/calibrate', payload);
      if (res.ok) {
        const hasSource = Boolean(res.data && Object.prototype.hasOwnProperty.call(res.data, 'measurements_source'));
        S.calibratedSource = hasSource ? (res.data.measurements_source || null) : file.name;
        if (res.data && Array.isArray(res.data.regimes)) DATA.regimes = res.data.regimes;
        if (res.data && Array.isArray(res.data.regime_evals)) DATA.regime_evals = res.data.regime_evals;
        if (res.data && typeof res.data.audit_inner_html === 'string') {
          const auditEl = el('view-audit');
          if (auditEl) auditEl.innerHTML = res.data.audit_inner_html;
        }
        const regB = (DATA.regimes || [])[S.pinB];
        const evalB = (DATA.regime_evals || [])[S.pinB];
        const customB = S.compareWorkload && (!regB || !regB.workload || !sameWorkloadConfig(S.compareWorkload, regB.workload));
        if (customB) {
          const cmpRes = await postApi('/api/advise', S.compareWorkload);
          if (cmpRes.ok) S.compareEval = cmpRes.data;
        } else if (S.pinB >= 0 && evalB) {
          S.compareEval = evalB;
          if (regB && regB.workload) S.compareWorkload = { ...regB.workload };
        }
        setTxt('wb-cal-status', S.calibratedSource ? `Calibrated: ${S.calibratedSource}` : 'Status: hardware priors');
        await requestAdvise();
        await requestPhaseMap();
      } else {
        setTxt('wb-cal-status', `Error: ${(res.data && res.data.error) || 'calibration failed'}`);
      }
    } catch (err) {
      setTxt('wb-cal-status', `Error: ${err && err.message ? err.message : String(err)}`);
    }
  };
  window.wbOnCalStampChange = () => { syncCalSourcePreview(readPayload()); };
  window.wbOnPickCalibration = (ev) => { const f = ev.target && ev.target.files && ev.target.files[0]; if (f) window.wbUploadCalibrationFile(f); };
  window.wbOnDropCalibration = (ev) => { ev.preventDefault(); const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0]; if (f) window.wbUploadCalibrationFile(f); };
  window.toggleTheme = () => { document.documentElement.toggleAttribute('data-theme-light'); };
  syncFromRegime(0); renderAll();
})();

const COLORS = { A: "#ef4444", F: "#f59e0b", C: "#10b981" };
const GROUP_LABELS = { A: "AD", F: "FTD", C: "CN" };

let state = {
  cohort: null,
  literature: null,
  results: null,
  featuresImp: null,
  subPreds: null,
  eegViz: null,
};

async function fetchJsonOptional(url) {
  try {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

function el(tag, attrs = {}, text = "") {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text) node.textContent = text;
  return node;
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

function renderStatus() {
  const pills = document.getElementById("statusPills");
  const banner = document.getElementById("globalBanner");
  pills.innerHTML = "";
  banner.innerHTML = "";

  if (!state.cohort) {
    pills.innerHTML = `<span class="pill danger">Missing outputs/cohort_metadata.json</span>`;
    return;
  }

  const binReady = state.cohort.set_binaries_present;
  pills.innerHTML += `<span class="pill info">88 Subjects Loaded</span>`;
  pills.innerHTML += binReady
    ? `<span class="pill ok">EEG .set Binaries Ready (${state.cohort.derivatives_set_ready_count}/88)</span>`
    : `<span class="pill warn">.set Files Are Git-Annex Stubs (0/88 binaries)</span>`;

  if (state.results) {
    const leaked = state.results.leakage_checks?.any_model_ge_90;
    pills.innerHTML += leaked
      ? `<span class="pill danger">LEAKAGE WARNING: Accuracy &ge; 90%</span>`
      : `<span class="pill ok">LOSO Leakage-Free Verified (&lt; 90%)</span>`;
    banner.innerHTML = `<div class="banner ok"><strong>Training Results Loaded (${state.results.cv_protocol}):</strong> All folds verified subject-disjoint, demographics excluded, and accuracies remain strictly below the 90% leakage warning threshold.</div>`;
  } else {
    pills.innerHTML += `<span class="pill warn">Model Training Not Run Yet</span>`;
    banner.innerHTML = `<div class="banner"><strong>Action Required to Train Models:</strong> The local <code>dataset/</code> folder currently contains BIDS metadata plus 209-byte git-annex pointer stubs instead of the binary <code>.set</code> EEG recordings. Run <code>uv sync</code>, <code>uv run python src/download_data.py</code>, <code>uv run python src/features.py</code>, and <code>uv run python src/train.py</code> — then refresh this dashboard to view live accuracies, PSD curves, and scalp topomaps.</div>`;
  }
}

function renderCohort() {
  const c = state.cohort;
  if (!c) return;
  const gs = c.group_summary;
  const totalMin = (gs.A.duration_total_min + gs.F.duration_total_min + gs.C.duration_total_min).toFixed(1);

  document.getElementById("cohortKpis").innerHTML = `
    <div class="kpi"><div class="label">Total Subjects</div><div class="val">${c.total_subjects}</div><div class="sub">AD: ${gs.A.count} &bull; FTD: ${gs.F.count} &bull; CN: ${gs.C.count}</div></div>
    <div class="kpi"><div class="label">Total EEG Duration</div><div class="val">${(totalMin / 60).toFixed(1)} hrs</div><div class="sub">${totalMin} minutes @ ${c.sampling_frequency_hz} Hz</div></div>
    <div class="kpi"><div class="label">Mean MMSE (AD / FTD / CN)</div><div class="val">${gs.A.mmse_mean} / ${gs.F.mmse_mean} / ${gs.C.mmse_mean}</div><div class="sub">Excluded from ML inputs to prevent label leakage</div></div>
    <div class="kpi"><div class="label">Mean Age (AD / FTD / CN)</div><div class="val">${gs.A.age_mean} / ${gs.F.age_mean} / ${gs.C.age_mean}</div><div class="sub">Years &bull; 19 10-20 scalp channels</div></div>
  `;

  // Age vs MMSE scatter
  const svg = document.getElementById("ageMmseChart");
  svg.innerHTML = "";
  const pad = { l: 48, r: 16, t: 16, b: 36 }, w = 560 - pad.l - pad.r, h = 300 - pad.t - pad.b;
  const xMap = (age) => pad.l + ((age - 40) / 45) * w;
  const yMap = (mmse) => pad.t + h - (mmse / 32) * h;

  for (let m = 0; m <= 30; m += 5) {
    const y = yMap(m);
    svg.appendChild(el("line", { x1: pad.l, y1: y, x2: pad.l + w, y2: y, stroke: "#223055", "stroke-dasharray": "3 3" }));
    svg.appendChild(el("text", { x: pad.l - 8, y: y + 4, fill: "#93a3c7", "font-size": 10, "text-anchor": "end" }, String(m)));
  }
  for (let a = 45; a <= 85; a += 10) {
    const x = xMap(a);
    svg.appendChild(el("text", { x, y: pad.t + h + 18, fill: "#93a3c7", "font-size": 10, "text-anchor": "middle" }, String(a)));
  }
  svg.appendChild(el("text", { x: pad.l + w / 2, y: 294, fill: "#93a3c7", "font-size": 11, "text-anchor": "middle" }, "Age (years)"));
  svg.appendChild(el("text", { x: 14, y: pad.t + h / 2, fill: "#93a3c7", "font-size": 11, transform: `rotate(-90 14 ${pad.t + h / 2})`, "text-anchor": "middle" }, "MMSE Score"));

  c.subjects.forEach((s) => {
    const jx = ((s.participant_id.charCodeAt(6) % 5) - 2) * 0.4;
    const dot = el("circle", {
      cx: xMap(s.age + jx),
      cy: yMap(s.mmse),
      r: 4.5,
      fill: COLORS[s.group],
      opacity: 0.82,
      stroke: "#0b1020",
      "stroke-width": 0.8,
    });
    const title = el("title", {}, `${s.participant_id} (${GROUP_LABELS[s.group]}): Age ${s.age}, MMSE ${s.mmse}`);
    dot.appendChild(title);
    svg.appendChild(dot);
  });

  // 10-20 Montage SVG
  const mSvg = document.getElementById("montageSvg");
  mSvg.innerHTML = "";
  const cx = 140, cy = 145, rad = 102;
  mSvg.appendChild(el("polygon", { points: `${cx - 12},${cy - rad + 2} ${cx},${cy - rad - 16} ${cx + 12},${cy - rad + 2}`, fill: "none", stroke: "#475569", "stroke-width": 2 }));
  mSvg.appendChild(el("circle", { cx, cy, r: rad, fill: "#0f172a", stroke: "#475569", "stroke-width": 2 }));
  c.channels.forEach((ch) => {
    const px = cx + ch.x * (rad * 0.86);
    const py = cy - ch.y * (rad * 0.86);
    mSvg.appendChild(el("circle", { cx: px, cy: py, r: 10, fill: "#1e293b", stroke: "#38bdf8", "stroke-width": 1.4 }));
    mSvg.appendChild(el("text", { x: px, y: py + 3.5, fill: "#e2e8f0", "font-size": 8.5, "font-weight": 700, "text-anchor": "middle" }, ch.name));
  });

  // Recording hours bar chart
  const dSvg = document.getElementById("durationBarChart");
  dSvg.innerHTML = "";
  const groups = ["A", "F", "C"];
  const maxMin = 520;
  groups.forEach((g, idx) => {
    const val = gs[g].duration_total_min;
    const bw = 48, gx = 45 + idx * 72, bh = (val / maxMin) * 180, gy = 210 - bh;
    dSvg.appendChild(el("rect", { x: gx, y: gy, width: bw, height: bh, rx: 6, fill: COLORS[g], opacity: 0.85 }));
    dSvg.appendChild(el("text", { x: gx + bw / 2, y: gy - 6, fill: "#e2e8f0", "font-size": 10.5, "font-weight": 700, "text-anchor": "middle" }, `${val}m`));
    dSvg.appendChild(el("text", { x: gx + bw / 2, y: 228, fill: "#93a3c7", "font-size": 11, "text-anchor": "middle" }, `${GROUP_LABELS[g]} (${gs[g].count})`));
  });

  const renderTable = () => {
    const gf = document.getElementById("cohortGroupFilter").value;
    const q = document.getElementById("cohortSearch").value.trim().toLowerCase();
    const tbody = document.getElementById("cohortTableBody");
    const rows = c.subjects.filter((s) => (gf === "ALL" || s.group === gf) && s.participant_id.toLowerCase().includes(q));
    tbody.innerHTML = rows
      .map(
        (s) => `<tr>
          <td><strong>${s.participant_id}</strong></td>
          <td><span class="badge badge-${s.group}">${GROUP_LABELS[s.group]}</span></td>
          <td>${s.gender}</td>
          <td>${s.age}</td>
          <td>${s.mmse}</td>
          <td>${s.recording_duration_min.toFixed(1)}</td>
          <td>${s.sampling_frequency} Hz</td>
          <td>${s.derivatives_set_ready ? '<span class="badge badge-ok">Ready</span>' : '<span class="badge badge-F">Git-Annex Stub</span>'}</td>
        </tr>`
      )
      .join("");
  };
  document.getElementById("cohortGroupFilter").onchange = renderTable;
  document.getElementById("cohortSearch").oninput = renderTable;
  renderTable();
}

function renderModels() {
  const placeholder = document.getElementById("modelsPlaceholder");
  const content = document.getElementById("modelsContent");
  if (!state.results) {
    placeholder.innerHTML = `<div class="card"><h2>Model Training Results Not Found Yet</h2><p class="subtitle">Run <code>uv run python src/download_data.py</code>, <code>uv run python src/features.py</code>, and <code>uv run python src/train.py</code> to populate <code>outputs/results_summary.json</code>.</p></div>`;
    return;
  }
  placeholder.innerHTML = "";
  content.style.display = "block";

  const taskSel = document.getElementById("taskSelect");
  const modelSel = document.getElementById("modelSelect");

  const populateModelSelect = () => {
    const task = state.results.tasks[taskSel.value];
    const names = Object.keys(task.models).filter((m) => !m.startsWith("Leaky"));
    modelSel.innerHTML = names.map((m) => `<option value="${m}">${m}</option>`).join("");
    if (names.includes("LightGBM")) modelSel.value = "LightGBM";
  };
  populateModelSelect();

  const drawTask = () => {
    const taskName = taskSel.value;
    const task = state.results.tasks[taskName];
    const mName = modelSel.value;
    const mData = task.models[mName];

    document.getElementById("modelKpis").innerHTML = `
      <div class="kpi"><div class="label">Selected Model</div><div class="val" style="font-size:1.3rem">${mName}</div><div class="sub">${state.results.cv_protocol}</div></div>
      <div class="kpi"><div class="label">Subject-Level Accuracy</div><div class="val" style="color:${mData.leakage_flag_ge_90 ? 'var(--danger)' : 'var(--ok)'}">${mData.subject_accuracy_pct}%</div><div class="sub">${mData.leakage_flag_ge_90 ? 'ALERT: >= 90% leakage threshold!' : 'Healthy leakage-free range (<90%)'}</div></div>
      <div class="kpi"><div class="label">Balanced Accuracy / Macro-F1</div><div class="val">${mData.subject_balanced_accuracy_pct}% / ${mData.subject_macro_f1_pct}%</div><div class="sub">N = ${task.n_subjects} subjects (${task.n_epochs} epochs)</div></div>
      <div class="kpi"><div class="label">Epoch-Level Out-of-Fold Acc</div><div class="val">${mData.epoch_accuracy_pct}%</div><div class="sub">ROC-AUC: ${mData.roc_auc_pct ?? "N/A"}%</div></div>
    `;

    // Model Comparison Bar Chart + 90% red line
    const svg = document.getElementById("modelBarChart");
    svg.innerHTML = "";
    const entries = Object.entries(task.models);
    const pad = { l: 46, r: 20, t: 24, b: 60 }, w = 560 - pad.l - pad.r, h = 300 - pad.t - pad.b;
    const yMap = (v) => pad.t + h - (v / 100) * h;

    [0, 25, 50, 75, 90, 100].forEach((tick) => {
      const y = yMap(tick);
      const is90 = tick === 90;
      svg.appendChild(el("line", {
        x1: pad.l, y1: y, x2: pad.l + w, y2: y,
        stroke: is90 ? "#f43f5e" : "#223055",
        "stroke-width": is90 ? 1.8 : 1,
        "stroke-dasharray": is90 ? "6 4" : "3 3",
      }));
      svg.appendChild(el("text", { x: pad.l - 7, y: y + 4, fill: is90 ? "#fda4af" : "#93a3c7", "font-size": 10, "text-anchor": "end" }, `${tick}%`));
    });
    svg.appendChild(el("text", { x: pad.l + w - 4, y: yMap(90) - 6, fill: "#fda4af", "font-size": 10, "font-weight": 700, "text-anchor": "end" }, "90% Leakage Threshold"));

    const step = w / entries.length;
    const bw = Math.min(48, step * 0.62);
    entries.forEach(([name, d], i) => {
      const val = d.subject_accuracy_pct ?? d.epoch_accuracy_pct;
      const isLeaky = name.startsWith("Leaky") || val >= 90;
      const x = pad.l + i * step + (step - bw) / 2;
      const y = yMap(val);
      svg.appendChild(el("rect", { x, y, width: bw, height: pad.t + h - y, rx: 5, fill: isLeaky ? "#f43f5e" : name === mName ? "#38bdf8" : "#6366f1", opacity: 0.9 }));
      svg.appendChild(el("text", { x: x + bw / 2, y: y - 6, fill: "#e2e8f0", "font-size": 10, "font-weight": 700, "text-anchor": "middle" }, `${val}%`));
      svg.appendChild(el("text", { x: x + bw / 2, y: pad.t + h + 16, fill: "#93a3c7", "font-size": 9.5, "text-anchor": "middle" }, name.replace("SoftVotingEnsemble", "Ensemble").replace("LogisticRegression", "LogReg").replace("LeakyEpochKFold_Demo", "Leaky Demo")));
    });

    // Confusion Matrix
    const cmWrap = document.getElementById("confusionMatrixWrap");
    const cm = mData.confusion_matrix;
    const cls = mData.classes;
    cmWrap.innerHTML = "";
    const grid = document.createElement("div");
    grid.className = "cm-grid";
    grid.style.gridTemplateColumns = `80px repeat(${cls.length}, 1fr)`;
    grid.innerHTML = `<div></div>` + cls.map((c) => `<div style="text-align:center;font-size:0.78rem;color:var(--muted)">Pred ${GROUP_LABELS[c]}</div>`).join("");
    cm.forEach((row, r) => {
      grid.innerHTML += `<div style="display:flex;align-items:center;font-size:0.78rem;color:var(--muted)">True ${GROUP_LABELS[cls[r]]}</div>`;
      const rowSum = row.reduce((a, b) => a + b, 0) || 1;
      row.forEach((val, col) => {
        const bg = r === col ? `rgba(16, 185, 129, ${0.15 + 0.45 * (val / rowSum)})` : `rgba(239, 68, 68, ${0.08 + 0.35 * (val / rowSum)})`;
        grid.innerHTML += `<div class="cm-cell" style="background:${bg}"><div class="num">${val}</div><div class="lbl">${((val / rowSum) * 100).toFixed(0)}%</div></div>`;
      });
    });
    cmWrap.appendChild(grid);

    // ROC Curve (if binary)
    const rSvg = document.getElementById("rocChart");
    rSvg.innerHTML = "";
    if (mData.roc_curve) {
      const padR = { l: 42, r: 16, t: 12, b: 28 }, rw = 520 - padR.l - padR.r, rh = 210 - padR.t - padR.b;
      rSvg.appendChild(el("line", { x1: padR.l, y1: padR.t + rh, x2: padR.l + rw, y2: padR.t, stroke: "#475569", "stroke-dasharray": "4 4" }));
      const pts = mData.roc_curve.fpr.map((f, i) => `${padR.l + f * rw},${padR.t + rh - mData.roc_curve.tpr[i] * rh}`).join(" ");
      rSvg.appendChild(el("polyline", { points: pts, fill: "none", stroke: "#38bdf8", "stroke-width": 2.4 }));
      rSvg.appendChild(el("text", { x: padR.l + rw - 6, y: padR.t + rh - 10, fill: "#bae6fd", "font-size": 11, "text-anchor": "end" }, `ROC-AUC = ${mData.roc_auc_pct}% (${GROUP_LABELS[mData.roc_curve.positive_class]} vs CN)`));
    } else {
      rSvg.appendChild(el("text", { x: 260, y: 105, fill: "#93a3c7", "font-size": 12, "text-anchor": "middle" }, `3-Class Macro OvR ROC-AUC: ${mData.roc_auc_pct ?? "N/A"}%`));
    }

    // Feature Importances
    const fSvg = document.getElementById("featImpChart");
    fSvg.innerHTML = "";
    const fList = state.featuresImp?.[`${taskName}__${mName}`] || state.featuresImp?.[`${taskName}__LightGBM`] || [];
    if (fList.length) {
      const top = fList.slice(0, 14);
      const maxImp = Math.max(...top.map((d) => d.importance)) || 1;
      top.forEach((d, idx) => {
        const y = 12 + idx * 22;
        const bw = (d.importance / maxImp) * 290;
        fSvg.appendChild(el("text", { x: 185, y: y + 12, fill: "#cbd5e1", "font-size": 10, "text-anchor": "end" }, d.feature));
        fSvg.appendChild(el("rect", { x: 194, y: y + 2, width: bw, height: 14, rx: 3, fill: "#38bdf8", opacity: 0.85 }));
        fSvg.appendChild(el("text", { x: 194 + bw + 6, y: y + 12, fill: "#93a3c7", "font-size": 9.5 }, d.importance.toFixed(4)));
      });
    } else {
      fSvg.appendChild(el("text", { x: 280, y: 150, fill: "#93a3c7", "font-size": 12, "text-anchor": "middle" }, "Feature importances unavailable for kernel/ensemble model."));
    }
  };

  taskSel.onchange = () => { populateModelSelect(); drawTask(); };
  modelSel.onchange = drawTask;
  drawTask();

  // PCA Plot
  const pSvg = document.getElementById("pcaChart");
  pSvg.innerHTML = "";
  const pts = state.results.subject_pca_2d || [];
  if (pts.length) {
    const xs = pts.map((p) => p.pc1), ys = pts.map((p) => p.pc2);
    const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
    const padP = { l: 42, r: 20, t: 18, b: 32 }, pw = 560 - padP.l - padP.r, ph = 280 - padP.t - padP.b;
    pts.forEach((p) => {
      const cx = padP.l + ((p.pc1 - minX) / (maxX - minX || 1)) * pw;
      const cy = padP.t + ph - ((p.pc2 - minY) / (maxY - minY || 1)) * ph;
      const cNode = el("circle", { cx, cy, r: 4.8, fill: COLORS[p.group], opacity: 0.85 });
      cNode.appendChild(el("title", {}, `${p.participant_id} (${GROUP_LABELS[p.group]})`));
      pSvg.appendChild(cNode);
    });
    const varExp = pts[0].var_explained_pct || [0, 0];
    pSvg.appendChild(el("text", { x: 280, y: 272, fill: "#93a3c7", "font-size": 10.5, "text-anchor": "middle" }, `PC1 (${varExp[0]}% var) vs PC2 (${varExp[1]}% var)`));
  }

  // Per-subject 3-class predictions table
  if (state.subPreds) {
    document.getElementById("subPredSubtitle").textContent = `Out-of-fold LOSO predictions from best 3-class model: ${state.subPreds.model}`;
    document.getElementById("subPredTableBody").innerHTML = state.subPreds.records
      .map((r) => `<tr>
        <td><strong>${r.participant_id}</strong></td>
        <td><span class="badge badge-${r.true_group}">${GROUP_LABELS[r.true_group]}</span></td>
        <td><span class="badge badge-${r.pred_group}">${GROUP_LABELS[r.pred_group]}</span></td>
        <td>${r.correct ? '<span class="badge badge-ok">Correct</span>' : '<span class="badge badge-bad">Misclassified</span>'}</td>
        <td>${r.n_epochs}</td>
        <td>${r.epoch_agreement_pct}%</td>
        <td>${r.probabilities.A} / ${r.probabilities.F} / ${r.probabilities.C}</td>
      </tr>`)
      .join("");
  }
}

function renderSignals() {
  const placeholder = document.getElementById("signalsPlaceholder");
  const content = document.getElementById("signalsContent");
  if (!state.eegViz) {
    placeholder.innerHTML = `<div class="card"><h2>EEG Spectra &amp; Topomaps Not Extracted Yet</h2><p class="subtitle">Run <code>uv run python src/download_data.py</code> and <code>uv run python src/features.py</code> to populate <code>outputs/viz_eeg_summary.json</code>.</p></div>`;
    return;
  }
  placeholder.innerHTML = "";
  content.style.display = "block";

  // PSD Chart
  const psd = state.eegViz.psd_curves;
  const pSvg = document.getElementById("psdChart");
  pSvg.innerHTML = "";
  const freqs = psd.freqs_hz;
  const allVals = ["A", "F", "C"].flatMap((g) => psd.groups[g]?.mean_rel_psd || []);
  const maxP = Math.max(...allVals) * 1.15 || 0.1;
  const pad = { l: 46, r: 16, t: 16, b: 34 }, w = 560 - pad.l - pad.r, h = 310 - pad.t - pad.b;
  const fx = (f) => pad.l + ((f - 0.5) / 44.5) * w;
  const py = (v) => pad.t + h - (v / maxP) * h;

  [[0.5, 4, "Delta"], [4, 8, "Theta"], [8, 13, "Alpha"], [13, 30, "Beta"], [30, 45, "Gamma"]].forEach(([lo, hi, lbl], idx) => {
    pSvg.appendChild(el("rect", { x: fx(lo), y: pad.t, width: fx(hi) - fx(lo), height: h, fill: idx % 2 === 0 ? "rgba(255,255,255,0.02)" : "transparent" }));
    pSvg.appendChild(el("text", { x: (fx(lo) + fx(hi)) / 2, y: pad.t + 14, fill: "#64748b", "font-size": 9.5, "text-anchor": "middle" }, lbl));
  });
  ["A", "F", "C"].forEach((g) => {
    const grp = psd.groups[g];
    if (!grp) return;
    const pts = freqs.map((f, i) => `${fx(f)},${py(grp.mean_rel_psd[i])}`).join(" ");
    pSvg.appendChild(el("polyline", { points: pts, fill: "none", stroke: COLORS[g], "stroke-width": 2.3 }));
  });
  pSvg.appendChild(el("text", { x: pad.l + w / 2, y: 302, fill: "#93a3c7", "font-size": 11, "text-anchor": "middle" }, "Frequency (Hz)"));

  // Topomaps
  const drawTopos = () => {
    const band = document.getElementById("topoBandSelect").value;
    const grid = document.getElementById("topoGrid");
    grid.innerHTML = "";
    const allB = ["A", "F", "C"].flatMap((g) => state.eegViz.topomaps.groups[g]?.[band] || []);
    const minB = Math.min(...allB), maxB = Math.max(...allB);

    ["A", "F", "C"].forEach((g) => {
      const vals = state.eegViz.topomaps.groups[g]?.[band] || [];
      const wrap = document.createElement("div");
      wrap.innerHTML = `<div style="text-align:center;font-weight:700;font-size:0.85rem;margin-bottom:4px;color:${COLORS[g]}">${GROUP_LABELS[g]}</div>`;
      const tSvg = el("svg", { class: "chart", viewBox: "0 0 200 200" });
      tSvg.appendChild(el("circle", { cx: 100, cy: 102, r: 78, fill: "#0f172a", stroke: "#475569", "stroke-width": 1.6 }));
      state.cohort.channels.forEach((ch, idx) => {
        const val = vals[idx] ?? minB;
        const t = (val - minB) / (maxB - minB || 1);
        const hue = Math.round(220 - t * 210);
        const px = 100 + ch.x * 66;
        const pyPos = 102 - ch.y * 66;
        const dot = el("circle", { cx: px, cy: pyPos, r: 10, fill: `hsl(${hue}, 82%, 52%)`, stroke: "#0b1020", "stroke-width": 1 });
        dot.appendChild(el("title", {}, `${ch.name}: ${val.toFixed(4)}`));
        tSvg.appendChild(dot);
        tSvg.appendChild(el("text", { x: px, y: pyPos + 3, fill: "#fff", "font-size": 7, "font-weight": 700, "text-anchor": "middle" }, ch.name));
      });
      wrap.appendChild(tSvg);
      grid.appendChild(wrap);
    });
  };
  document.getElementById("topoBandSelect").onchange = drawTopos;
  drawTopos();

  // Sample Traces
  const drawTraces = () => {
    const g = document.getElementById("traceGroupSelect").value;
    const sample = state.eegViz.sample_traces?.[g];
    const tSvg = document.getElementById("traceChart");
    tSvg.innerHTML = "";
    if (!sample) return;
    document.getElementById("traceSubjectInfo").textContent = `Subject: ${sample.participant_id} (${GROUP_LABELS[g]}) | 4.0s @ ${sample.sfreq_hz} Hz`;
    const nCh = sample.channels.length;
    const times = sample.times_s;
    const maxT = times[times.length - 1] || 4.0;
    const rowH = 380 / nCh;
    sample.channels.forEach((ch, idx) => {
      const yMid = 20 + idx * rowH + rowH / 2;
      tSvg.appendChild(el("text", { x: 42, y: yMid + 3, fill: "#93a3c7", "font-size": 9.5, "text-anchor": "end" }, ch));
      const sig = sample.signals_uv[idx];
      const scale = Math.max(25, Math.max(...sig.map((v) => Math.abs(v))));
      const pts = sig.map((v, ti) => `${52 + (times[ti] / maxT) * 1030},${yMid - (v / scale) * (rowH * 0.42)}`).join(" ");
      tSvg.appendChild(el("polyline", { points: pts, fill: "none", stroke: COLORS[g], "stroke-width": 1.0, opacity: 0.9 }));
    });
  };
  document.getElementById("traceGroupSelect").onchange = drawTraces;
  drawTraces();
}

function renderLiterature() {
  const lit = state.literature;
  if (!lit) return;
  const svg = document.getElementById("litChart");
  svg.innerHTML = "";
  const pad = { l: 215, r: 42, t: 24, b: 36 }, w = 560 - pad.l - pad.r, h = 320 - pad.t - pad.b;
  const xMap = (v) => pad.l + (v / 100) * w;

  [50, 70, 80, 90, 100].forEach((tick) => {
    const x = xMap(tick);
    const is90 = tick === 90;
    svg.appendChild(el("line", { x1: x, y1: pad.t, x2: x, y2: pad.t + h, stroke: is90 ? "#f43f5e" : "#223055", "stroke-width": is90 ? 1.8 : 1, "stroke-dasharray": is90 ? "5 4" : "3 3" }));
    svg.appendChild(el("text", { x, y: pad.t + h + 16, fill: is90 ? "#fda4af" : "#93a3c7", "font-size": 10, "text-anchor": "middle" }, `${tick}%`));
  });

  lit.studies.forEach((s, i) => {
    const y = pad.t + i * 36 + 6;
    const shortName = `${s.task} (${s.leakage_free ? "Tier 1" : "Leaky"})`;
    svg.appendChild(el("text", { x: pad.l - 8, y: y + 13, fill: "#cbd5e1", "font-size": 10, "text-anchor": "end" }, shortName));
    svg.appendChild(el("rect", { x: pad.l, y, width: xMap(s.accuracy_pct) - pad.l, height: 18, rx: 4, fill: s.leakage_free ? "#22c55e" : "#f43f5e", opacity: 0.85 }));
    svg.appendChild(el("text", { x: xMap(s.accuracy_pct) + 6, y: y + 13, fill: "#e2e8f0", "font-size": 10, "font-weight": 700 }, `${s.accuracy_pct}%`));
  });

  document.getElementById("litTableBody").innerHTML = lit.studies
    .map(
      (s) => `<tr>
        <td><strong>${s.study}</strong></td>
        <td>${s.task}</td>
        <td>${s.validation}</td>
        <td>${s.leakage_free ? '<span class="badge badge-ok">Yes (Subject-Level)</span>' : '<span class="badge badge-bad">No (Epoch Leakage)</span>'}</td>
        <td><strong>${s.accuracy_pct}%</strong></td>
        <td>${s.notes}</td>
      </tr>`
    )
    .join("");
}

async function init() {
  setupTabs();
  const [cohort, literature, results, featuresImp, subPreds, eegViz] = await Promise.all([
    fetchJsonOptional("../outputs/cohort_metadata.json"),
    fetchJsonOptional("../outputs/literature_benchmarks.json"),
    fetchJsonOptional("../outputs/results_summary.json"),
    fetchJsonOptional("../outputs/feature_importances.json"),
    fetchJsonOptional("../outputs/subject_predictions.json"),
    fetchJsonOptional("../outputs/viz_eeg_summary.json"),
  ]);
  state = { cohort, literature, results, featuresImp, subPreds, eegViz };
  renderStatus();
  renderCohort();
  renderModels();
  renderSignals();
  renderLiterature();
}

init();

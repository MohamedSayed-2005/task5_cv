"use strict";
const $ = (s) => document.querySelector(s);
const MAX_SIDE = 1280;                       // uploads are scaled down to this before being sent
let last = null, lastFile = null;                             // {rgba, canvasSource, faces} of the current photo

/* ---------- setup progress (first run) ---------- */
async function pollStatus() {
  let s;
  try { s = await (await fetch("/api/status")).json(); } catch { setTimeout(pollStatus, 1500); return; }
  $("#setup-msg").textContent = s.message;
  const bar = $(".bar");
  bar.classList.toggle("indeterminate", s.progress == null && !s.error && !s.ready);
  $("#setup-bar").style.width = s.progress == null ? "" : Math.round(s.progress * 100) + "%";
  if (s.error) { $("#setup-msg").classList.add("error"); $("#setup-msg").textContent = "Setup failed: " + s.error;
    $("#setup-note").textContent = "See the console where app.py is running for details, fix it, and restart."; return; }
  if (s.ready) { $("#setup").hidden = true; $("#work").hidden = false; await loadModel(); return; }
  setTimeout(pollStatus, 700);
}

async function loadModel() {
  const m = await (await fetch("/api/model")).json();
  const thr = $("#thr");
  thr.max = Math.ceil(m.threshold_max); thr.value = m.threshold; $("#thr-out").textContent = (+m.threshold).toFixed(1);
  const pct = (v) => (100 * v).toFixed(1) + "%";
  const facts = [[m.people, "people"], [m.faces, "faces saved"], [`${m.train} / ${m.val} / ${m.test}`, "train / val / test"],
    [m.k, "eigenfaces kept"], [pct(m.accuracy), "test accuracy (rank-1)"], [m.auc.toFixed(3), "ROC AUC"], [pct(m.eer), "equal error rate"]];
  if (m.no_face) facts.push([m.no_face, "photos with no face found"]);
  $("#facts").replaceChildren(...facts.map(([v, l]) => { const d = document.createElement("div");
    d.innerHTML = "<b></b><span></span>"; d.firstChild.textContent = v; d.lastChild.textContent = l; return d; }));
  drawReport(m); drawROC(m); drawCumulative(m);
  $("#mean").src = m.mean_face;
  $("#eigen").replaceChildren(...m.eigenfaces.map((u) => { const i = document.createElement("img"); i.src = u; i.alt = "Eigenface"; return i; }));
}

/* ---------- one pipeline: photo -> detect -> square -> recognize ---------- */
async function toRgba(file) {
  const bmp = await createImageBitmap(file);                       // honours the EXIF orientation
  const k = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const w = Math.max(1, Math.round(bmp.width * k)), h = Math.max(1, Math.round(bmp.height * k));
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0, w, h);
  return { width: w, height: h, data: ctx.getImageData(0, 0, w, h).data, source: c };
}

async function run(file) {
  if (!file || !file.type.startsWith("image/")) return;
  lastFile = file;
  $("#summary").textContent = "Analyzing...";
  try {
    const img = await toRgba(file);
    last = { img, faces: [] };
    draw();                                                         // show the photo right away
    const q = new URLSearchParams({ threshold: $("#thr").value });
    const res = await fetch("/api/analyze?" + q, { method: "POST", body: img.data,
      headers: { "Content-Type": "application/octet-stream", "X-Width": img.width, "X-Height": img.height } });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || data.message || "Request failed");
    last.faces = data.faces; draw(); renderResults();
    const n = data.faces.length;
    $("#summary").textContent = n ? `${n} face${n > 1 ? "s" : ""} found.` : "No face found in this photo.";
  } catch (e) { $("#summary").textContent = e.message; $("#summary").classList.add("error"); return; }
  $("#summary").classList.remove("error");
}

function draw() {
  const { img, faces } = last, c = $("#canvas");
  c.width = img.width; c.height = img.height; c.hidden = false; $("#empty").hidden = true;
  const ctx = c.getContext("2d"); ctx.drawImage(img.source, 0, 0);
  const lw = Math.max(3, img.width / 220), fs = Math.max(14, img.width / 40);
  ctx.lineWidth = lw; ctx.font = `600 ${fs}px system-ui, sans-serif`; ctx.textBaseline = "bottom";
  faces.forEach((f, i) => {
    const col = f.known ? "#0fb5b0" : "#e8a317";
    ctx.strokeStyle = col; ctx.strokeRect(f.x, f.y, f.size, f.size);               // the square around the face
    const text = `${i + 1}. ${f.known ? f.label : "Unknown"}`, tw = ctx.measureText(text).width + 12;
    const ty = f.y - lw < fs + 6 ? Math.max(0, f.y) + fs + 8 : f.y - lw;          // label inside the box if no room above
    ctx.fillStyle = col; const tx = Math.max(0, f.x);                                                    // keep it inside the photo
    ctx.fillRect(tx, ty - fs - 6, tw, fs + 8);
    ctx.fillStyle = "#06222a"; ctx.fillText(text, tx + 5, ty - 2);
  });
}

function renderResults() {
  const box = $("#results");
  if (!last.faces.length) { box.replaceChildren(); return; }
  box.replaceChildren(...last.faces.map((f, i) => {
    const d = document.createElement("div"); d.className = "face" + (f.known ? "" : " unknown");
    const img = document.createElement("img"); img.src = f.crop; img.alt = `Detected face ${i + 1}`;
    const body = document.createElement("div");
    const h = document.createElement("h3"); h.textContent = f.known ? `${i + 1}. ${f.label}` : `${i + 1}. Unknown person`;
    const p = document.createElement("p"); p.className = "muted";
    p.textContent = `distance ${f.distance.toFixed(1)} (threshold ${(+$("#thr").value).toFixed(1)}), detector confidence ${(100 * f.score).toFixed(0)}%`;
    const row = document.createElement("div"); row.className = "row";
    f.matches.forEach((m) => { const fig = document.createElement("figure"), im = document.createElement("img");
      im.src = m.uri; im.alt = m.label; const cap = document.createElement("figcaption"); cap.textContent = `${m.label} ${m.distance.toFixed(1)}`;
      fig.append(im, cap); row.append(fig); });
    body.append(h, p, row); d.append(img, body); return d;
  }));
}

/* ---------- wiring ---------- */
$("#file").addEventListener("change", (e) => run(e.target.files[0]));
$("#thr").addEventListener("input", () => { $("#thr-out").textContent = (+$("#thr").value).toFixed(1); });
$("#thr").addEventListener("change", () => { /* re-run on the same photo with the new threshold */
  if (lastFile) run(lastFile); });
addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("drag"); });
addEventListener("dragleave", () => document.body.classList.remove("drag"));
addEventListener("drop", (e) => { e.preventDefault(); document.body.classList.remove("drag");
  if (!$("#work").hidden) run(e.dataTransfer.files[0]); });
pollStatus();

/* ---------- cumulative variance kept by the first k eigenfaces ---------- */
function drawCumulative(m) {
  const cv = m.cumulative, n = cv.length, c = $("#cum"), ctx = c.getContext("2d");
  const L = 56, R = 16, T = 16, B = 44, W = c.width - L - R, H = c.height - T - B;
  const X = (k) => L + (k - 1) / Math.max(1, n - 1) * W, Y = (v) => T + (1 - v) * H;
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.font = "13px system-ui, sans-serif"; ctx.fillStyle = "#5a6a7a"; ctx.strokeStyle = "#e1e7ec"; ctx.lineWidth = 1;
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (let v = 0; v <= 1.0001; v += 0.2) { ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(L + W, Y(v)); ctx.stroke(); ctx.fillText(Math.round(v * 100) + "%", L - 8, Y(v)); }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  const step = Math.pow(10, Math.floor(Math.log10(n))) * (n / Math.pow(10, Math.floor(Math.log10(n))) >= 5 ? 1 : 0.5);
  for (let k = 0; k <= n; k += step) { const kk = Math.max(1, k); ctx.fillText(kk, X(kk), T + H + 8); }
  ctx.fillText("number of eigenfaces kept (k)", L + W / 2, T + H + 26);
  ctx.beginPath(); cv.forEach((v, i) => i ? ctx.lineTo(X(i + 1), Y(v)) : ctx.moveTo(X(1), Y(v)));
  ctx.strokeStyle = "#0b8f8c"; ctx.lineWidth = 3; ctx.stroke();
  const k = m.k, t = m.variance_target;                              // target line + the k the model actually uses
  ctx.setLineDash([6, 5]); ctx.strokeStyle = "#e8a317"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(L, Y(t)); ctx.lineTo(X(k), Y(t)); ctx.lineTo(X(k), T + H); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#e8a317"; ctx.beginPath(); ctx.arc(X(k), Y(cv[k - 1]), 5, 0, 7); ctx.fill();
  ctx.fillStyle = "#14202e"; ctx.textAlign = k > n * 0.6 ? "right" : "left"; ctx.textBaseline = "bottom";
  ctx.fillText(`k = ${k}: ${(100 * cv[k - 1]).toFixed(1)}% of the variance`, X(k) + (k > n * 0.6 ? -10 : 10), Y(cv[k - 1]) - 8);
  $("#cum-cap").textContent = `Cumulative share of the training faces' variance explained by the first k eigenfaces. The model keeps the smallest k that reaches ${(100 * t).toFixed(0)}% (here ${k} of ${n} possible).`;
}

/* ---------- performance report + ROC curve ---------- */
function drawReport(m) {
  const pct = (v) => (100 * v).toFixed(1) + "%", o = m.operating;
  const rows = [
    ["Rank-1 accuracy", "the closest training face belongs to the right person", pct(m.accuracy)],
    ["ROC AUC", "1.0 is perfect, 0.5 is guessing", m.auc.toFixed(3)],
    ["Equal error rate (EER)", "where false accepts = false rejects (lower is better)", pct(m.eer)],
    ["Threshold used", "chosen on the validation images", (+o.threshold).toFixed(2)],
    ["True positive rate at that threshold", "right person accepted", pct(o.tpr)],
    ["False positive rate at that threshold", "wrong person accepted", pct(o.fpr)],
    ["Test comparisons", `${m.test} test faces: ${m.n_genuine} right-person and ${m.n_impostor} wrong-person pairs`, `${m.n_genuine + m.n_impostor}`],
  ];
  $("#report").replaceChildren(...rows.map(([a, b, v]) => { const tr = document.createElement("tr");
    const td1 = document.createElement("td"), td2 = document.createElement("td"), s = document.createElement("small");
    td1.textContent = a; s.textContent = b; td1.append(s); td2.textContent = v; tr.append(td1, td2); return tr; }));
}

function drawROC(m) {
  const c = $("#roc"), ctx = c.getContext("2d"), L = 52, R = 16, T = 16, B = 48, W = c.width - L - R, H = c.height - T - B;
  const X = (v) => L + v * W, Y = (v) => T + (1 - v) * H;
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.font = "13px system-ui, sans-serif"; ctx.fillStyle = "#5a6a7a"; ctx.strokeStyle = "#e1e7ec"; ctx.lineWidth = 1;
  for (let v = 0; v <= 1.0001; v += 0.2) {
    ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(L + W, Y(v)); ctx.moveTo(X(v), T); ctx.lineTo(X(v), T + H); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(v.toFixed(1), L - 8, Y(v));
    ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(v.toFixed(1), X(v), T + H + 8);
  }
  ctx.fillText("false positive rate", L + W / 2, T + H + 28);
  ctx.save(); ctx.translate(14, T + H / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("true positive rate", 0, 0); ctx.restore();
  ctx.setLineDash([5, 5]); ctx.strokeStyle = "#9aa7b4"; ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(1), Y(1)); ctx.stroke(); ctx.setLineDash([]);
  ctx.beginPath(); m.roc_fpr.forEach((f, i) => i ? ctx.lineTo(X(f), Y(m.roc_tpr[i])) : ctx.moveTo(X(f), Y(m.roc_tpr[i])));
  ctx.strokeStyle = "#0b8f8c"; ctx.lineWidth = 3; ctx.stroke();
  const dot = (f, t, col) => { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(X(f), Y(t), 5.5, 0, 7); ctx.fill(); };
  dot(m.eer, 1 - m.eer, "#14202e");                                  // EER point
  dot(m.operating.fpr, m.operating.tpr, "#e8a317");                  // the threshold the app uses
  ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillStyle = "#14202e";
  ctx.fillText(`AUC = ${m.auc.toFixed(3)}`, X(0.52), Y(0.3));
  ctx.fillStyle = "#e8a317"; ctx.fillText("● threshold in use", X(0.52), Y(0.2));
  ctx.fillStyle = "#14202e"; ctx.fillText("● equal error rate", X(0.52), Y(0.12));
}
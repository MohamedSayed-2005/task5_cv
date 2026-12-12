"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const MAX_SIDE = 640;               // uploads are scaled down to this before being sent
const state = { dataset: null, trained: false };

/* ───────────── status + API helpers ───────────── */
function setStatus(msg, isError = false) {
  const el = $("#status");
  el.textContent = msg;
  el.classList.toggle("error", isError);
}

async function api(url, opts = {}) {
  let res;
  try { res = await fetch(url, opts); }
  catch { throw new Error("Can't reach the server. Is app.py running?"); }
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON error page */ }
  if (res.status === 404 || res.status === 405 || res.status === 501) {
    if (!data || !data.error) throw new Error(`The server has no ${opts.method || "GET"} ${url} yet. Add it to app.py.`);
  }
  if (!res.ok) throw new Error((data && (data.error || data.message)) || `Request failed (${res.status}).`);
  return data;
}

const postJSON = (url, body) => api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

function postImage(url, img, params = {}) {
  const q = new URLSearchParams(params).toString();
  return api(url + (q ? "?" + q : ""), {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream", "X-Width": img.width, "X-Height": img.height },
    body: img.data,
  });
}

/* ───────────── images -> raw RGBA ───────────── */
function rgbaFromBitmap(bmp) {
  const k = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const w = Math.max(1, Math.round(bmp.width * k)), h = Math.max(1, Math.round(bmp.height * k));
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0, w, h);
  const px = ctx.getImageData(0, 0, w, h);
  return { width: w, height: h, data: px.data, canvas: c };
}

async function rgbaFromFile(file) {
  const bmp = await createImageBitmap(file);
  return rgbaFromBitmap(bmp);
}

function rgbaFromUri(uri) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(rgbaFromBitmap(im));
    im.onerror = () => reject(new Error("Could not read that image."));
    im.src = uri;
  });
}

/* ───────────── tabs ───────────── */
function showTab(name) {
  $$(".tabs button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  $$(".pane").forEach(p => { p.hidden = p.id !== "tab-" + name; });
}
$$(".tabs button").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));
$$(".tabs button").forEach(b => b.addEventListener("keydown", e => {
  const tabs = $$(".tabs button"), i = tabs.indexOf(b);
  const j = e.key === "ArrowDown" || e.key === "ArrowRight" ? i + 1 : e.key === "ArrowUp" || e.key === "ArrowLeft" ? i - 1 : null;
  if (j !== null) { e.preventDefault(); const t = tabs[(j + tabs.length) % tabs.length]; t.focus(); t.click(); }
}));

/* ───────────── small builders ───────────── */
function facts(el, items) {
  el.replaceChildren(...items.map(([value, label]) => {
    const d = document.createElement("div");
    d.innerHTML = `<b></b><span></span>`;
    d.firstChild.textContent = value; d.lastChild.textContent = label;
    return d;
  }));
}
function figure(uri, caption, cls = "") {
  const f = document.createElement("figure");
  if (cls) f.className = cls;
  const im = document.createElement("img");
  im.src = uri; im.alt = caption; im.className = "px";
  const c = document.createElement("figcaption");
  c.textContent = caption;
  f.append(im, c);
  return f;
}
function badge(id, mock) { $(id).hidden = !mock; }
function need(cond, msg) { if (!cond) throw new Error(msg); }
async function guard(btn, fn) {
  if (btn) btn.disabled = true;
  try { await fn(); }
  catch (e) { setStatus(e.message, true); }
  finally { if (btn) btn.disabled = false; }
}

/* ───────────── dataset ───────────── */
function settings() {
  const f = $("#dataset-form");
  return { height: +f.height.value, width: +f.width.value, equalize: f.equalize.checked };
}

function renderDataset(s) {
  state.dataset = s;
  facts($("#dataset-facts"), [
    [s.n_people, "people"], [s.n_images, "images"], [`${s.height} × ${s.width}`, "pixels per image"],
    [s.dim.toLocaleString(), "values per face vector"], [s.n_train, "training images"], [s.n_val, "validation images"], [s.n_test, "test images"],
  ]);
  $("#dataset-facts").hidden = false;
  const banner = $("#dataset-banner");
  banner.hidden = !s.synthetic;
  banner.className = "note";
  banner.textContent = s.synthetic
    ? "These are generated demo faces, only for trying the app. Download ORL from face-rec.org/databases and load it for your real results."
    : "";
  const grid = $("#people");
  grid.replaceChildren(...s.people.map(p => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "person";
    const im = document.createElement("img");
    im.src = p.thumb; im.alt = `First image of ${p.name}`; im.className = "px";
    const sp = document.createElement("span");
    sp.textContent = p.name;
    const sm = document.createElement("small");
    sm.textContent = ` ${p.count} images`;
    sp.append(sm);
    b.append(im, sp);
    b.addEventListener("click", () => openPerson(p));
    return b;
  }));
  setStatus(`${s.n_people} people, ${s.n_train} train / ${s.n_val} validation / ${s.n_test} test.`);
}

async function openPerson(p) {
  try {
    const d = await api(`/api/dataset/person/${p.id}`);
    $("#person-title").textContent = `${d.name}: teal = training, blue = validation, amber = test`;
    $("#person-images").replaceChildren(...d.images.map(i => figure(i.uri, `${i.file} (${i.split})`, i.split)));
    $("#person-dialog").showModal();
  } catch (e) { setStatus(e.message, true); }
}

$("#dataset-form").addEventListener("submit", e => {
  e.preventDefault();
  const f = e.target;
  guard($("button[type=submit]", f), async () => {
    setStatus("Loading and preprocessing images…");
    const s = await postJSON("/api/dataset/load", {
      root: f.root.value, height: +f.height.value, width: +f.width.value, n_train: +f.n_train.value, n_val: +f.n_val.value,
      seed: +f.seed.value, equalize: f.equalize.checked, demo: f.demo.checked,
    });
    state.trained = false;
    renderDataset(s);
  });
});

/* ───────────── preprocessing ───────────── */
function drawHistogram(canvas, counts, color) {
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const max = Math.max(...counts, 1), bw = W / counts.length;
  ctx.fillStyle = color;
  counts.forEach((c, i) => { const h = (c / max) * (H - 18); ctx.fillRect(i * bw, H - 18 - h, Math.max(bw - 0.3, 1), h); });
  ctx.fillStyle = "#566678"; ctx.font = "12px sans-serif";
  ctx.fillText("0", 2, H - 4); ctx.fillText("255", W - 24, H - 4);
  ctx.fillText("dark", W / 4, H - 4); ctx.fillText("bright", (3 * W) / 4 - 20, H - 4);
}

async function runPreprocess(img) {
  setStatus("Preprocessing…");
  const s = settings();
  const r = await postImage("/api/preprocess", img, { h: s.height, w: s.width, equalize: s.equalize });
  const film = $("#pre-out");
  const original = document.createElement("canvas");
  original.width = img.width; original.height = img.height;
  original.getContext("2d").drawImage(img.canvas, 0, 0);
  const nodes = [];
  const push = (node) => { if (nodes.length) { const a = document.createElement("span"); a.className = "arrow"; a.textContent = "›"; a.setAttribute("aria-hidden", "true"); nodes.push(a); } nodes.push(node); };
  const fig = (el, name, dims) => {
    const f = document.createElement("figure");
    const cap = document.createElement("figcaption");
    cap.textContent = name;
    const sm = document.createElement("small"); sm.textContent = dims; cap.append(sm);
    f.append(el, cap); return f;
  };
  const showH = 220;
  original.style.height = showH + "px"; original.style.width = "auto";
  original.style.border = "1px solid #33465a";
  push(fig(original, "Original", `${img.width} × ${img.height}`));
  const labels = { grayscale: "Grayscale", cropped: "Cropped to face shape", resized: "Resized", equalized: "Equalized" };
  r.stages.forEach(st => {
    const im = document.createElement("img");
    im.src = st.uri; im.alt = labels[st.name];
    im.style.height = showH + "px"; im.style.width = "auto"; im.className = "px";
    push(fig(im, labels[st.name], `${st.width} × ${st.height}`));
  });
  film.replaceChildren(...nodes); film.hidden = false;
  $("#pre-hist").hidden = false;
  drawHistogram($("#hist-before"), r.hist_before, "#566678");
  drawHistogram($("#hist-after"), r.hist_after, "#0b8f8c");
  const v = r.vector;
  $("#pre-vec").textContent = `Face vector: ${v.length.toLocaleString()} values between ${v.min.toFixed(2)} and ${v.max.toFixed(2)}, mean ${v.mean.toFixed(3)}, standard deviation ${v.std.toFixed(3)}.`;
  setStatus("Preprocessing done.");
}

$("#pre-file").addEventListener("change", e => {
  const f = e.target.files[0]; if (!f) return;
  guard(null, async () => runPreprocess(await rgbaFromFile(f)));
});
$("#pre-random").addEventListener("click", e => guard(e.currentTarget, async () => {
  need(state.dataset, "Load a dataset first.");
  const p = state.dataset.people[Math.floor(Math.random() * state.dataset.people.length)];
  const d = await api(`/api/dataset/person/${p.id}`);
  const pick = d.images[Math.floor(Math.random() * d.images.length)];
  await runPreprocess(await rgbaFromUri(pick.uri));
}));

/* ───────────── detect / recognize ───────────── */
function drawBoxes(canvas, img, faces, labelFn) {
  canvas.width = img.width; canvas.height = img.height; canvas.hidden = false;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img.canvas, 0, 0);
  const lw = Math.max(2, Math.round(img.width / 200));
  ctx.lineWidth = lw; ctx.font = `600 ${Math.max(13, Math.round(img.width / 38))}px sans-serif`; ctx.textBaseline = "top";
  faces.forEach((f, i) => {
    const label = labelFn(f, i);
    ctx.strokeStyle = f.known === false ? "#b3261e" : "#e8a317";
    ctx.strokeRect(f.x, f.y, f.w, f.h);
    const tw = ctx.measureText(label).width + 10, th = parseInt(ctx.font, 10) + 8;
    ctx.fillStyle = ctx.strokeStyle; ctx.fillRect(f.x - lw / 2, Math.max(0, f.y - th), tw, th);
    ctx.fillStyle = "#14202e"; ctx.fillText(label, f.x + 4, Math.max(0, f.y - th) + 4);
  });
}

$("#det-file").addEventListener("change", e => {
  const file = e.target.files[0]; if (!file) return;
  guard(null, async () => {
    setStatus("Detecting faces…");
    const img = await rgbaFromFile(file);
    const r = await postImage("/api/detect", img);
    badge("#det-badge", r.mock);
    drawBoxes($("#det-canvas"), img, r.faces, (f, i) => `Face ${i + 1}  ${f.score != null ? Math.round(f.score * 100) + "%" : ""}`);
    $("#det-msg").textContent = r.faces.length ? `Found ${r.faces.length} face${r.faces.length > 1 ? "s" : ""}.` : "No faces found. Try a larger or better-lit face.";
    setStatus("Detection done.");
  });
});

$("#rec-thr").addEventListener("input", e => { $("#rec-thr-out").textContent = (+e.target.value).toFixed(1); });

$("#rec-file").addEventListener("change", e => {
  const file = e.target.files[0]; if (!file) return;
  guard(null, async () => {
    need(state.dataset, "Load a dataset first.");
    setStatus("Recognizing…");
    const img = await rgbaFromFile(file);
    const thr = +$("#rec-thr").value;
    const r = await postImage("/api/recognize", img, { threshold: thr, mode: $("#rec-mode").value });
    badge("#rec-badge", r.mock);
    r.faces.forEach(f => { f.known = f.known !== undefined ? f.known : f.distance <= thr; });
    drawBoxes($("#rec-canvas"), img, r.faces, f => f.known ? f.label : "unknown");
    const out = $("#rec-out");
    out.replaceChildren(...r.faces.map((f, i) => {
      const card = document.createElement("div");
      card.className = "match-card" + (f.known ? "" : " unknown");
      const h = document.createElement("h3");
      h.textContent = f.known ? `Face ${i + 1}: ${f.label}` : `Face ${i + 1}: unknown person`;
      const p = document.createElement("p"); p.className = "muted";
      p.textContent = `Distance to the closest training face: ${f.distance.toFixed(2)} (threshold ${thr.toFixed(1)}).`;
      const row = document.createElement("div"); row.className = "match-row";
      (f.matches || []).forEach((m, k) => row.append(figure(m.uri, `${m.label}, ${m.distance.toFixed(2)}`, k === 0 ? "best" : "")));
      card.append(h, p, row);
      return card;
    }));
    if (!r.faces.length) out.textContent = 'No face found in this photo. If it is already a cropped face, set the image type to "Already a cropped face".';
    setStatus(r.faces.length ? "Recognition done." : "No face found.");
  });
});

/* ───────────── performance ───────────── */
$("#ev-var").addEventListener("input", e => { $("#ev-var-out").textContent = e.target.value + "%"; });

function drawChart(canvas, { xs, ys, xLabel, yLabel, diagonal = false, mark = null }) {
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
  const m = { l: 48, r: 14, t: 12, b: 38 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
  ctx.clearRect(0, 0, W, H);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const X = v => m.l + ((v - x0) / (x1 - x0 || 1)) * pw, Y = v => m.t + (1 - v) * ph;
  ctx.strokeStyle = "#c5cfd8"; ctx.fillStyle = "#566678"; ctx.font = "12px sans-serif"; ctx.lineWidth = 1;
  for (let t = 0; t <= 1.0001; t += 0.25) {
    ctx.beginPath(); ctx.moveTo(m.l, Y(t)); ctx.lineTo(W - m.r, Y(t)); ctx.stroke();
    ctx.fillText(t.toFixed(2), 8, Y(t) + 4);
  }
  if (diagonal) { ctx.setLineDash([5, 5]); ctx.beginPath(); ctx.moveTo(X(x0), Y(0)); ctx.lineTo(X(x1), Y(1)); ctx.stroke(); ctx.setLineDash([]); }
  ctx.strokeStyle = "#0b8f8c"; ctx.lineWidth = 2.5; ctx.beginPath();
  xs.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]))));
  ctx.stroke();
  if (mark) { ctx.fillStyle = "#e8a317"; ctx.beginPath(); ctx.arc(X(mark.x), Y(mark.y), 5, 0, 7); ctx.fill(); }
  ctx.fillStyle = "#14202e"; ctx.fillText(xLabel, m.l + pw / 2 - 40, H - 8);
  ctx.save(); ctx.translate(14, m.t + ph / 2 + 40); ctx.rotate(-Math.PI / 2); ctx.fillText(yLabel, 0, 0); ctx.restore();
  ctx.fillStyle = "#566678";
  [x0, (x0 + x1) / 2, x1].forEach(v => ctx.fillText(Number.isInteger(v) ? v : v.toFixed(2), X(v) - 8, H - 22));
}

function drawConfusion(canvas, m) {
  const ctx = canvas.getContext("2d"), n = m.length, W = canvas.width, cell = W / n;
  const max = Math.max(1, ...m.flat());
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, W, W);
  m.forEach((row, i) => row.forEach((v, k) => {
    if (!v) return;
    const a = 0.15 + 0.85 * v / max;
    ctx.fillStyle = i === k ? `rgba(11,143,140,${a})` : `rgba(179,38,30,${a})`;
    ctx.fillRect(k * cell, i * cell, Math.ceil(cell), Math.ceil(cell));
  }));
}

$("#ev-sys").addEventListener("click", e => guard(e.currentTarget, async () => {
  need(state.trained, "Train the eigenfaces first.");
  setStatus("Testing the whole system on generated scenes (about half a minute)…");
  const r = await postJSON("/api/evaluate_system", { scenes: 25 });
  const pct = v => (v * 100).toFixed(1) + "%";
  facts($("#ev-sys-facts"), [[pct(r.recall), `faces found (${r.detected} of ${r.n_faces})`], [pct(r.precision), "detections that were real faces"],
    [r.false_alarms_per_empty_scene.toFixed(2), "false alarms per face-free scene"], [pct(r.id_accuracy_of_detected), "of found faces named correctly"],
    [pct(r.end_to_end_accuracy), "of all faces found and named"], [pct(r.id_accuracy_with_true_boxes), "naming accuracy with perfect boxes"]]);
  $("#ev-sys-out").hidden = false;
  setStatus("System test done.");
}));

$("#ev-train").addEventListener("click", e => guard(e.currentTarget, async () => {
  need(state.dataset, "Load a dataset first.");
  setStatus("Training eigenfaces…");
  const r = await postJSON("/api/train", { variance: +$("#ev-var").value / 100 });
  badge("#ev-badge", r.mock);
  state.trained = true;
  if (r.threshold) {                                    // distances live on the model's own scale
    const t = $("#rec-thr");
    t.min = 0; t.max = Math.ceil(r.threshold.max); t.step = 0.1; t.value = r.threshold.default.toFixed(1);
    $("#rec-thr-out").textContent = (+t.value).toFixed(1);
  }
  facts($("#ev-train-facts"), [[r.k, "eigenfaces kept"], [r.train_size, "training images"], [(r.variance_ratio[r.k - 1] * 100).toFixed(1) + "%", "variance kept"]]);
  $("#ev-mean").src = r.mean_face;
  $("#ev-eigen").replaceChildren(...r.eigenfaces.map((u, i) => { const im = document.createElement("img"); im.src = u; im.alt = `Eigenface ${i + 1}`; im.className = "px"; return im; }));
  $("#ev-train-out").hidden = false;
  const ks = r.variance_ratio.map((_, i) => i + 1);
  drawChart($("#ev-var-chart"), { xs: ks, ys: r.variance_ratio, xLabel: "Number of eigenfaces (k)", yLabel: "Cumulative variance", mark: { x: r.k, y: r.variance_ratio[r.k - 1] } });
  setStatus(`Trained with ${r.k} eigenfaces.`);
}));

$("#ev-run").addEventListener("click", e => guard(e.currentTarget, async () => {
  need(state.dataset, "Load a dataset first.");
  setStatus("Evaluating on the test split…");
  const r = await api("/api/evaluate");
  badge("#ev-badge", r.mock);
  const items = [[(r.accuracy * 100).toFixed(1) + "%", "recognition accuracy (rank 1)"], [r.auc.toFixed(3), "area under ROC curve"],
    [(r.eer * 100).toFixed(1) + "%", "equal error rate"]];
  if (r.operating) items.push([(r.operating.tpr * 100).toFixed(1) + "%", "genuine accepted at the validation threshold"],
    [(r.operating.fpr * 100).toFixed(1) + "%", "impostors accepted at that threshold"]);
  items.push([r.n_genuine, "genuine comparisons"], [r.n_impostor, "impostor comparisons"]);
  facts($("#ev-run-facts"), items);
  if (r.confusion) drawConfusion($("#ev-conf"), r.confusion);
  $("#ev-run-out").hidden = false;
  drawChart($("#ev-roc"), { xs: r.fpr, ys: r.tpr, xLabel: "False positive rate", yLabel: "True positive rate", diagonal: true });
  setStatus("Evaluation done.");
}));

/* ───────────── on load: pick up a dataset the server already holds ───────────── */
api("/api/dataset/summary").then(s => { if (s.loaded) renderDataset(s); }).catch(() => {});

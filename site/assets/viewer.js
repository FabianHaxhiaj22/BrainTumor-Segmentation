// Case viewer: draws precomputed slices from sprite sheets. No inference, no network calls
// beyond loading the static images and cases/cases.json.
"use strict";

const SCALE = 3; // canvas pixels per voxel
const REGION_NAMES = { WT: "WT whole tumor", TC: "TC tumor core", ET: "ET enhancing tumor" };

const els = {
  canvas: document.getElementById("canvas"),
  status: document.getElementById("status"),
  caseSelect: document.getElementById("case"),
  caseTitle: document.getElementById("case-title"),
  modality: document.getElementById("modality"),
  slice: document.getElementById("slice"),
  sliceNumber: document.getElementById("slice-number"),
  showPred: document.getElementById("show-pred"),
  showGt: document.getElementById("show-gt"),
  opacity: document.getElementById("opacity"),
  metrics: document.querySelector("#metrics tbody"),
};
const ctx = els.canvas.getContext("2d");
const images = new Map(); // url -> Promise<HTMLImageElement>
const state = { meta: null, entry: null, modality: "FLAIR", slice: 0 };
let drawToken = 0;

function load(url) {
  if (!images.has(url)) {
    images.set(url, new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error(`Could not load ${url}`));
      img.src = url;
    }));
  }
  return images.get(url);
}

// Not "data/": .gitignore keeps every data/ folder out of git (imaging data).
const fileUrl = (path) => `cases/${path}`;

function tileRect(entry, index) {
  const { width, height } = entry.tile;
  const row = Math.floor(index / entry.columns);
  const col = index % entry.columns;
  return [col * width, row * height, width, height];
}

async function draw() {
  const token = ++drawToken;
  const entry = state.entry;
  if (!entry) return;
  const files = entry.files;
  let base, pred, gt;
  try {
    [base, pred, gt] = await Promise.all([
      load(fileUrl(files[state.modality])), load(fileUrl(files.pred)), load(fileUrl(files.gt)),
    ]);
  } catch (err) {
    els.status.textContent = err.message;
    return;
  }
  if (token !== drawToken) return; // a newer draw started while images loaded

  const [sx, sy, w, h] = tileRect(entry, state.slice);
  const W = w * SCALE;
  const H = h * SCALE;
  if (els.canvas.width !== W || els.canvas.height !== H) {
    els.canvas.width = W;
    els.canvas.height = H;
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, W, H);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(base, sx, sy, w, h, 0, 0, W, H);
  ctx.imageSmoothingEnabled = false; // keep region borders crisp
  if (els.showPred.checked) {
    ctx.globalAlpha = Number(els.opacity.value) / 100;
    ctx.drawImage(pred, sx, sy, w, h, 0, 0, W, H);
    ctx.globalAlpha = 1;
  }
  if (els.showGt.checked) ctx.drawImage(gt, sx, sy, w, h, 0, 0, W, H);

  els.status.textContent = "";
  const shown = [els.showPred.checked && "prediction", els.showGt.checked && "expert reference"]
    .filter(Boolean).join(" and ") || "no overlay";
  els.canvas.setAttribute(
    "aria-label",
    `${entry.id}, ${state.modality}, axial slice ${state.slice + 1} of ${entry.slices}, showing ${shown}`,
  );
}

function setSlice(index) {
  const entry = state.entry;
  state.slice = Math.max(0, Math.min(entry.slices - 1, index));
  els.slice.value = String(state.slice);
  els.sliceNumber.textContent = `${state.slice + 1} / ${entry.slices}`;
  draw();
}

function showMetrics(entry) {
  const m = entry.metrics;
  els.metrics.replaceChildren();
  for (const region of state.meta.regions) {
    const key = region.toLowerCase();
    const row = document.createElement("tr");
    const cells = [
      `<span class="swatch ${key}"></span>${region}`,
      m[`dice_${key}`].toFixed(3),
      m[`gt_ml_${key}`].toFixed(2),
      m[`pred_ml_${key}`].toFixed(2),
    ];
    cells.forEach((html, i) => {
      const td = document.createElement("td");
      td.innerHTML = html;
      if (i > 0) td.className = "num";
      if (i === 0) td.title = REGION_NAMES[region] || region;
      row.append(td);
    });
    els.metrics.append(row);
  }
  const mean = document.createElement("tr");
  mean.innerHTML = `<td>Mean</td><td class="num">${m.dice_mean.toFixed(3)}</td><td></td><td></td>`;
  els.metrics.append(mean);
}

function selectCase(id) {
  const entry = state.meta.cases.find((c) => c.id === id) || state.meta.cases[0];
  state.entry = entry;
  els.caseSelect.value = entry.id;
  els.caseTitle.textContent = entry.title;
  els.slice.max = String(entry.slices - 1);
  els.status.textContent = "Loading…";
  showMetrics(entry);
  if (location.hash.slice(1) !== entry.id) history.replaceState(null, "", `#${entry.id}`);
  setSlice(entry.start);
  // Warm the cache with the other sequences of this case.
  for (const channel of state.meta.channels) load(fileUrl(entry.files[channel])).catch(() => {});
}

function buildControls(meta) {
  for (const entry of meta.cases) {
    const option = document.createElement("option");
    option.value = entry.id;
    option.textContent = `${entry.id} (mean Dice ${entry.metrics.dice_mean.toFixed(2)})`;
    els.caseSelect.append(option);
  }
  for (const channel of meta.channels) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "modality";
    input.value = channel;
    input.checked = channel === state.modality;
    input.addEventListener("change", () => { state.modality = channel; draw(); });
    label.append(input, channel);
    els.modality.append(label);
  }
  els.caseSelect.addEventListener("change", () => selectCase(els.caseSelect.value));
  els.slice.addEventListener("input", () => setSlice(Number(els.slice.value)));
  for (const el of [els.showPred, els.showGt]) el.addEventListener("change", draw);
  els.opacity.addEventListener("input", draw);
  els.canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    setSlice(state.slice + (event.deltaY > 0 ? -1 : 1));
  }, { passive: false });
  window.addEventListener("hashchange", () => selectCase(location.hash.slice(1)));
}

async function init() {
  try {
    const response = await fetch("cases/cases.json");
    if (!response.ok) throw new Error(`cases/cases.json: HTTP ${response.status}`);
    state.meta = await response.json();
  } catch (err) {
    els.status.textContent = `Could not load the cases (${err.message}).`;
    return;
  }
  buildControls(state.meta);
  selectCase(location.hash.slice(1));
}

init();

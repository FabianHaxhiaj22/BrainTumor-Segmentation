// Case viewer: draws precomputed slices from sprite sheets. No inference, no network calls
// beyond loading the static images and cases/cases.json.
import { drawSlice, fileUrl, loadImage, loadLayers, loadMeta } from "./sprites.js";

const SCALE = 4; // canvas pixels per voxel
const REGION_NAMES = { WT: "Whole tumor", TC: "Tumor core", ET: "Enhancing tumor" };

const $ = (id) => document.getElementById(id);
const els = {
  canvas: $("canvas"),
  stage: $("stage"),
  status: $("status"),
  cases: $("cases"),
  modality: $("modality"),
  slice: $("slice"),
  sliceNumber: $("slice-number"),
  prev: $("slice-prev"),
  next: $("slice-next"),
  showPred: $("show-pred"),
  showGt: $("show-gt"),
  opacity: $("opacity"),
  opacityValue: $("opacity-value"),
  metrics: document.querySelector("#metrics tbody"),
  hudCase: $("hud-case"),
  hudSlice: $("hud-slice"),
};
const state = { meta: null, entry: null, modality: "FLAIR", slice: 0 };
let drawToken = 0;

// Paint the filled part of a range track (WebKit has no ::range-progress).
const fill = (el) => el.style.setProperty("--fill", `${(100 * (el.value - el.min)) / (el.max - el.min || 1)}%`);

async function draw() {
  const token = ++drawToken;
  const { entry, modality } = state;
  if (!entry) return;
  let layers;
  try {
    layers = await loadLayers(entry, modality);
  } catch (err) {
    els.status.textContent = err.message;
    els.status.hidden = false;
    return;
  }
  if (token !== drawToken) return; // a newer draw started while images loaded

  const opacity = els.showPred.checked ? Number(els.opacity.value) / 100 : 0;
  drawSlice(els.canvas, entry, layers, state.slice, { scale: SCALE, opacity, outline: els.showGt.checked });
  els.status.hidden = true;

  const shown = [els.showPred.checked && "prediction", els.showGt.checked && "expert reference"]
    .filter(Boolean).join(" and ") || "no overlay";
  els.canvas.setAttribute(
    "aria-label",
    `${entry.id}, ${modality}, axial slice ${state.slice + 1} of ${entry.slices}, showing ${shown}`,
  );
  els.hudCase.textContent = `${entry.id} · ${modality}`;
  els.hudSlice.textContent = `Slice ${state.slice + 1} / ${entry.slices}`;
}

function setSlice(index) {
  const { entry } = state;
  if (!entry) return;
  state.slice = Math.max(0, Math.min(entry.slices - 1, index));
  els.slice.value = String(state.slice);
  fill(els.slice);
  els.slice.setAttribute("aria-valuetext", `Slice ${state.slice + 1} of ${entry.slices}`);
  els.sliceNumber.textContent = `${state.slice + 1} / ${entry.slices}`;
  draw();
}

function showMetrics(entry) {
  const m = entry.metrics;
  const rows = state.meta.regions.map((region) => {
    const key = region.toLowerCase();
    const dice = m[`dice_${key}`];
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <th scope="row"><span class="swatch ${key}" aria-hidden="true"></span>${region}
        <span class="sr-only">(${REGION_NAMES[region]})</span></th>
      <td class="num">${dice.toFixed(3)}</td>
      <td class="num">${m[`gt_ml_${key}`].toFixed(2)}</td>
      <td class="num">${m[`pred_ml_${key}`].toFixed(2)}</td>`;
    return tr;
  });
  const mean = document.createElement("tr");
  mean.className = "mean";
  mean.innerHTML = `<th scope="row">Mean</th><td class="num">${m.dice_mean.toFixed(3)}</td><td></td><td></td>`;
  els.metrics.replaceChildren(...rows, mean);
}

function selectCase(id) {
  const entry = state.meta.cases.find((c) => c.id === id) || state.meta.cases[0];
  state.entry = entry;
  const radio = els.cases.querySelector(`input[value="${entry.id}"]`);
  if (radio) radio.checked = true;
  els.slice.max = String(entry.slices - 1);
  els.status.textContent = "Loading…";
  els.status.hidden = false;
  showMetrics(entry);
  if (location.hash.slice(1) !== entry.id) history.replaceState(null, "", `#${entry.id}`);
  setSlice(entry.start);
  // Warm the cache with the other sequences of this case.
  for (const channel of state.meta.channels) loadImage(fileUrl(entry.files[channel])).catch(() => {});
}

function radio(name, value, checked, onChange) {
  const input = document.createElement("input");
  input.type = "radio";
  input.name = name;
  input.value = value;
  input.checked = checked;
  input.addEventListener("change", onChange);
  return input;
}

function buildControls(meta) {
  for (const entry of meta.cases) {
    const label = document.createElement("label");
    label.className = "case-option";
    const head = document.createElement("span");
    head.className = "case-head";
    head.innerHTML = `<span class="case-id">${entry.id}</span>
      <span class="pill">Dice ${entry.metrics.dice_mean.toFixed(2)}</span>`;
    const desc = document.createElement("span");
    desc.className = "case-desc";
    desc.textContent = entry.title;
    label.append(radio("case", entry.id, false, () => selectCase(entry.id)), head, desc);
    els.cases.append(label);
  }
  for (const channel of meta.channels) {
    const label = document.createElement("label");
    label.append(radio("modality", channel, channel === state.modality, () => {
      state.modality = channel;
      draw();
    }), channel);
    els.modality.append(label);
  }
  els.slice.addEventListener("input", () => setSlice(Number(els.slice.value)));
  els.prev.addEventListener("click", () => setSlice(state.slice - 1));
  els.next.addEventListener("click", () => setSlice(state.slice + 1));
  for (const el of [els.showPred, els.showGt]) el.addEventListener("change", draw);
  els.opacity.addEventListener("input", () => {
    els.opacityValue.textContent = `${els.opacity.value}%`;
    fill(els.opacity);
    draw();
  });
  els.stage.addEventListener("wheel", (event) => {
    event.preventDefault();
    setSlice(state.slice + (event.deltaY > 0 ? -1 : 1));
  }, { passive: false });
  const steps = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 10, PageDown: -10 };
  els.stage.addEventListener("keydown", (event) => {
    if (event.key in steps) setSlice(state.slice + steps[event.key]);
    else if (event.key === "Home") setSlice(0);
    else if (event.key === "End") setSlice(state.entry.slices - 1);
    else return;
    event.preventDefault();
  });
  window.addEventListener("hashchange", () => selectCase(location.hash.slice(1)));
}

async function init() {
  try {
    state.meta = await loadMeta();
  } catch (err) {
    els.status.textContent = `Could not load the cases (${err.message}).`;
    return;
  }
  buildControls(state.meta);
  fill(els.opacity);
  selectCase(location.hash.slice(1));
}

init();

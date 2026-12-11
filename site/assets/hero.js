// Landing-page preview: plays the axial slices around the tumor of one held-out test case,
// drawn from the same precomputed sprite sheets as the viewer. Starts paused when the reader
// prefers reduced motion; always has a pause button; stops while scrolled out of view.
import { drawSlice, loadLayers, loadMeta } from "./sprites.js";

const CASE = "BRATS_131";
const RANGE = 22; // slices either side of the case's start slice
const FRAME_MS = 110;

const root = document.getElementById("preview");
const canvas = document.getElementById("preview-canvas");
const fallback = document.getElementById("preview-fallback");
const toggle = document.getElementById("preview-toggle");
const sliceLabel = document.getElementById("preview-slice");

async function init() {
  let entry, layers;
  try {
    const meta = await loadMeta();
    entry = meta.cases.find((c) => c.id === CASE) || meta.cases[0];
    layers = await loadLayers(entry, "FLAIR");
  } catch {
    return; // keep the static image
  }
  const lo = Math.max(0, entry.start - RANGE);
  const hi = Math.min(entry.slices - 1, entry.start + RANGE);
  let slice = entry.start;
  let step = 1;
  let timer = null;
  let visible = true;
  let playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const render = () => {
    drawSlice(canvas, entry, layers, slice, { scale: 3, opacity: 0.5, outline: true });
    sliceLabel.textContent = `Slice ${slice + 1} / ${entry.slices}`;
  };
  const tick = () => {
    if (slice + step > hi || slice + step < lo) step = -step;
    slice += step;
    render();
  };
  const sync = () => {
    const run = playing && visible && !document.hidden;
    if (run && !timer) timer = setInterval(tick, FRAME_MS);
    if (!run && timer) {
      clearInterval(timer);
      timer = null;
    }
    toggle.setAttribute("aria-pressed", String(!playing));
    toggle.setAttribute("aria-label", playing ? "Pause the slice animation" : "Play the slice animation");
    toggle.dataset.state = playing ? "playing" : "paused";
  };

  render();
  canvas.hidden = false;
  fallback.hidden = true;
  toggle.hidden = false;
  toggle.addEventListener("click", () => {
    playing = !playing;
    sync();
  });
  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
    sync();
  }).observe(root);
  document.addEventListener("visibilitychange", sync);
  sync();
}

init();

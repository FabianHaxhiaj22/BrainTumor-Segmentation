// Shared by the landing-page preview and the case viewer: load cases/cases.json and draw one
// precomputed axial slice from the sprite sheets. Nothing is computed here; there is no inference
// and no network call beyond the static files of this site.

// Not "data/": .gitignore keeps every data/ folder out of git (imaging data).
export const fileUrl = (path) => `cases/${path}`;

const images = new Map(); // url -> Promise<HTMLImageElement>

export function loadImage(url) {
  if (!images.has(url)) {
    images.set(url, new Promise((resolve, reject) => {
      const img = new Image();
      img.decoding = "async";
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error(`Could not load ${url}`));
      img.src = url;
    }));
  }
  return images.get(url);
}

export async function loadMeta() {
  const response = await fetch("cases/cases.json");
  if (!response.ok) throw new Error(`cases/cases.json: HTTP ${response.status}`);
  return response.json();
}

/** Load the base sequence and both overlay sheets of one case. */
export function loadLayers(entry, modality) {
  const { files } = entry;
  return Promise.all([
    loadImage(fileUrl(files[modality])), loadImage(fileUrl(files.pred)), loadImage(fileUrl(files.gt)),
  ]).then(([base, pred, gt]) => ({ base, pred, gt }));
}

function tileRect(entry, index) {
  const { width, height } = entry.tile;
  const row = Math.floor(index / entry.columns);
  const col = index % entry.columns;
  return [col * width, row * height, width, height];
}

/**
 * Draw slice `index` of `entry` into `canvas` at `scale` canvas pixels per voxel.
 * `opacity` is the alpha of the filled prediction (0 hides it); `outline` draws the reference.
 */
export function drawSlice(canvas, entry, layers, index, { scale = 4, opacity = 0.45, outline = true } = {}) {
  const ctx = canvas.getContext("2d");
  const [sx, sy, w, h] = tileRect(entry, index);
  const W = w * scale;
  const H = h * scale;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, W, H);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(layers.base, sx, sy, w, h, 0, 0, W, H);
  ctx.imageSmoothingEnabled = false; // keep region borders crisp
  if (opacity > 0) {
    ctx.globalAlpha = opacity;
    ctx.drawImage(layers.pred, sx, sy, w, h, 0, 0, W, H);
    ctx.globalAlpha = 1;
  }
  if (outline) ctx.drawImage(layers.gt, sx, sy, w, h, 0, 0, W, H);
}

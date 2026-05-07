/**
 * ViT Patch Embedding Visualizer — Frontend Logic
 * Three.js 3D scatter plot + image upload + patch hover interactions
 */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const API_BASE = "http://localhost:8000";

const IMAGE_COLORS = [
  "#7c6af7", "#4fc3f7", "#f472b6", "#34d399",
  "#fb923c", "#f87171", "#facc15", "#a78bfa",
];

// ── State ────────────────────────────────────────────────────────────────────
let state = {
  images: [],              // [{file, dataUrl, name, preprocessedB64}, ...]
  selectedImageIdx: 0,
  currentMethod: "pca",
  points3d: [],
  patchColors: [],
  patchImagesB64: [],
  imageIndices: [],
  patchesPerImage: [],
  gridSize: 14,
  hoveredIndex: -1,
};

// ── DOM refs ─────────────────────────────────────────────────────────────────
const uploadZone    = document.getElementById("upload-zone");
const fileInput     = document.getElementById("file-input");
const browseBtn     = document.getElementById("browse-btn");
const imageCanvas   = document.getElementById("image-canvas");
const gridOverlay   = document.getElementById("grid-overlay");
const imageContainer= document.getElementById("image-container");
const imageList     = document.getElementById("image-list");
const imageLegend   = document.getElementById("image-legend");
const patchTooltip  = document.getElementById("patch-tooltip");
const tooltipImg    = document.getElementById("tooltip-img");
const tooltipLabel  = document.getElementById("tooltip-label");
const runBtn        = document.getElementById("run-btn");
const infoCards     = document.getElementById("info-cards");
const infoTime      = document.getElementById("info-time");
const infoMethod    = document.getElementById("info-method");
const infoImages    = document.getElementById("info-images");
const infoPatches   = document.getElementById("info-patches");
const statusBadge   = document.getElementById("status-badge");
const emptyState    = document.getElementById("empty-state");
const loadingOverlay= document.getElementById("loading-overlay");
const loadingText   = document.getElementById("loading-text");
const hoverCard     = document.getElementById("hover-card");
const hoverImg      = document.getElementById("hover-img");
const hoverLabel    = document.getElementById("hover-label");
const hoverPos      = document.getElementById("hover-pos");
const axesLegend    = document.getElementById("axes-legend");
const rightSub      = document.getElementById("right-sub");
const methodBtns    = document.querySelectorAll(".method-btn");

// ── Three.js scene ───────────────────────────────────────────────────────────
const threeCanvas = document.getElementById("three-canvas");
const renderer = new THREE.WebGLRenderer({ canvas: threeCanvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x111218, 1);

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(55, 1, 0.01, 100);
camera.position.set(0, 0, 3);

const controls = new OrbitControls(camera, threeCanvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 0.5;
controls.maxDistance = 10;

// Ambient + directional light (for sphere shading)
scene.add(new THREE.AmbientLight(0xffffff, 0.6));
const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
dirLight.position.set(3, 5, 5);
scene.add(dirLight);

// Axis helper (small, bottom-left feel)
const axesHelper = new THREE.AxesHelper(0.4);
scene.add(axesHelper);

// Points group
let pointsGroup = null;
let sphereMeshes = [];

// ── Resize handler ───────────────────────────────────────────────────────────
function resizeRenderer() {
  const wrapper = threeCanvas.parentElement;
  const w = wrapper.clientWidth;
  const h = wrapper.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
const resizeObs = new ResizeObserver(resizeRenderer);
resizeObs.observe(threeCanvas.parentElement);
resizeRenderer();

// ── Animation loop ───────────────────────────────────────────────────────────
function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}
animate();

// ── Upload interactions ───────────────────────────────────────────────────────
browseBtn.addEventListener("click", (e) => { e.stopPropagation(); fileInput.click(); });
uploadZone.addEventListener("click", () => fileInput.click());

uploadZone.addEventListener("dragover", (e) => { e.preventDefault(); uploadZone.classList.add("drag-over"); });
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));
uploadZone.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadZone.classList.remove("drag-over");
  const files = [...e.dataTransfer.files].filter(f => f.type.startsWith("image/"));
  if (files.length) addImages(files);
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length) addImages([...fileInput.files]);
  fileInput.value = "";
});

function addImages(files) {
  files.forEach((file) => {
    const reader = new FileReader();
    reader.onload = (e) => {
      state.images.push({ file, dataUrl: e.target.result, name: file.name, preprocessedB64: null });
      state.selectedImageIdx = state.images.length - 1;
      renderImageList();
      renderImageCanvas();
      imageContainer.classList.remove("hidden");
      runBtn.classList.remove("hidden");
      infoCards.classList.remove("hidden");
      updateInfoCards();
      setStatus("idle");
    };
    reader.readAsDataURL(file);
  });
}

function removeImage(idx) {
  state.images.splice(idx, 1);
  state.points3d = [];
  state.patchImagesB64 = [];
  state.imageIndices = [];
  state.patchesPerImage = [];
  if (pointsGroup) { scene.remove(pointsGroup); pointsGroup = null; sphereMeshes = []; }
  lastHovered = -1;

  if (state.images.length === 0) {
    state.selectedImageIdx = 0;
    imageContainer.classList.add("hidden");
    imageList.classList.add("hidden");
    runBtn.classList.add("hidden");
    infoCards.classList.add("hidden");
    emptyState.classList.remove("hidden");
    axesLegend.classList.add("hidden");
    imageLegend.classList.add("hidden");
    rightSub.textContent = "Upload an image to begin";
  } else {
    state.selectedImageIdx = Math.min(state.selectedImageIdx, state.images.length - 1);
    emptyState.classList.remove("hidden");
    axesLegend.classList.add("hidden");
    imageLegend.classList.add("hidden");
    renderImageCanvas();
    renderImageList();
    updateInfoCards();
  }
}

function selectImage(idx) {
  state.selectedImageIdx = idx;
  renderImageList();
  renderImageCanvas();
}

function updateInfoCards() {
  if (infoImages) infoImages.textContent = state.images.length;
  if (infoPatches) {
    const total = state.patchesPerImage.length
      ? state.patchesPerImage.reduce((a, b) => a + b, 0)
      : state.images.length * 196;
    infoPatches.textContent = total;
  }
}

// ── Draw image on canvas ──────────────────────────────────────────────────────
function renderImageCanvas() {
  const imgData = state.images[state.selectedImageIdx];
  if (!imgData) return;
  const src = imgData.preprocessedB64
    ? "data:image/png;base64," + imgData.preprocessedB64
    : imgData.dataUrl;
  const img = new Image();
  img.onload = () => {
    const panelW = imageContainer.clientWidth || 340;
    const aspect = imgData.preprocessedB64 ? 1 : img.naturalHeight / img.naturalWidth;
    const w = panelW;
    const h = Math.round(panelW * aspect);

    imageCanvas.width  = w;
    imageCanvas.height = h;
    gridOverlay.width  = w;
    gridOverlay.height = h;

    const ctx = imageCanvas.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);
    if (state.patchImagesB64.length) drawGridLines();
  };
  img.src = src;
}

function renderImageList() {
  if (state.images.length === 0) { imageList.classList.add("hidden"); return; }
  imageList.classList.remove("hidden");
  imageList.innerHTML = "";
  state.images.forEach((imgData, idx) => {
    const color = IMAGE_COLORS[idx % IMAGE_COLORS.length];
    const item = document.createElement("div");
    item.className = "image-thumb-item" + (idx === state.selectedImageIdx ? " selected" : "");
    item.style.setProperty("--img-color", color);
    item.innerHTML = `
      <div class="img-thumb-dot" style="background:${color}"></div>
      <img class="img-thumb-preview" src="${imgData.dataUrl}" alt="" />
      <span class="img-thumb-name">${imgData.name}</span>
      <button class="img-thumb-remove" title="Remove">✕</button>
    `;
    item.addEventListener("click", (e) => {
      if (e.target.classList.contains("img-thumb-remove")) return;
      selectImage(idx);
    });
    item.querySelector(".img-thumb-remove").addEventListener("click", (e) => {
      e.stopPropagation();
      removeImage(idx);
    });
    imageList.appendChild(item);
  });
}

function renderImageLegend() {
  if (!state.images.length) { imageLegend.classList.add("hidden"); return; }
  imageLegend.classList.remove("hidden");
  imageLegend.innerHTML = state.images.map((imgData, i) => {
    const color = IMAGE_COLORS[i % IMAGE_COLORS.length];
    return `<span class="legend-item"><span class="legend-dot" style="background:${color}"></span><span class="legend-name">${imgData.name}</span></span>`;
  }).join("");
}

function drawGridLines(highlightIdx = -1) {
  const W    = gridOverlay.width;
  const H    = gridOverlay.height;
  const grid = state.gridSize || 14;
  const cellW = W / grid;
  const cellH = H / grid;
  const ctx  = gridOverlay.getContext("2d");
  ctx.clearRect(0, 0, W, H);

  // Grid lines
  ctx.strokeStyle = "rgba(255,255,255,0.15)";
  ctx.lineWidth = 0.5;
  for (let i = 0; i <= grid; i++) {
    ctx.beginPath(); ctx.moveTo(i * cellW, 0); ctx.lineTo(i * cellW, H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, i * cellH); ctx.lineTo(W, i * cellH); ctx.stroke();
  }

  if (highlightIdx >= 0) {
    const row = Math.floor(highlightIdx / grid);
    const col = highlightIdx % grid;
    // Dim all other patches
    ctx.fillStyle = "rgba(0,0,0,0.5)";
    ctx.fillRect(0, 0, W, H);
    // Clear highlight patch
    ctx.clearRect(col * cellW + 0.5, row * cellH + 0.5, cellW - 1, cellH - 1);
    // Redraw grid lines
    ctx.strokeStyle = "rgba(255,255,255,0.2)";
    ctx.lineWidth = 0.5;
    for (let i = 0; i <= grid; i++) {
      ctx.beginPath(); ctx.moveTo(i * cellW, 0); ctx.lineTo(i * cellW, H); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i * cellH); ctx.lineTo(W, i * cellH); ctx.stroke();
    }
    // Highlight border
    const hlColor = IMAGE_COLORS[state.selectedImageIdx % IMAGE_COLORS.length];
    ctx.strokeStyle = hlColor;
    ctx.lineWidth = 2;
    ctx.strokeRect(col * cellW + 1, row * cellH + 1, cellW - 2, cellH - 2);
    // Glow
    ctx.shadowColor = hlColor;
    ctx.shadowBlur  = 12;
    ctx.strokeRect(col * cellW + 1, row * cellH + 1, cellW - 2, cellH - 2);
    ctx.shadowBlur  = 0;
  }
}

// ── Grid overlay hover ────────────────────────────────────────────────────────
gridOverlay.addEventListener("mousemove", (e) => {
  if (!state.patchImagesB64.length || !state.patchesPerImage.length) return;
  const nPatches = state.patchesPerImage[state.selectedImageIdx] || 196;
  const offset = state.patchesPerImage.slice(0, state.selectedImageIdx).reduce((a, b) => a + b, 0);
  const rect  = gridOverlay.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const cellW = rect.width  / state.gridSize;
  const cellH = rect.height / state.gridSize;
  const col = Math.floor(x / cellW);
  const row = Math.floor(y / cellH);
  const localIdx = row * state.gridSize + col;
  if (localIdx < 0 || localIdx >= nPatches) return;
  const globalIdx = offset + localIdx;

  highlightPatchInScene(globalIdx);
  drawGridLines(localIdx);

  // Tooltip
  tooltipImg.src = "data:image/png;base64," + state.patchImagesB64[globalIdx];
  tooltipLabel.textContent = `#${localIdx} (r${row},c${col})`;
  patchTooltip.classList.remove("hidden");
  patchTooltip.style.left = Math.min(x + 10, rect.width - 90) + "px";
  patchTooltip.style.top  = Math.max(y - 70, 4) + "px";
});

gridOverlay.addEventListener("mouseleave", () => {
  if (state.patchImagesB64.length) drawGridLines();
  patchTooltip.classList.add("hidden");
  highlightPatchInScene(-1);
});

// ── Method buttons ────────────────────────────────────────────────────────────
methodBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    methodBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.currentMethod = btn.dataset.method;
    infoMethod.textContent = btn.dataset.method.toUpperCase();
    if (state.images.length) runVisualization();
  });
});

// ── Run visualization ─────────────────────────────────────────────────────────
runBtn.addEventListener("click", runVisualization);

async function runVisualization() {
  if (!state.images.length) return;

  runBtn.disabled = true;
  setStatus("loading");
  showLoading(true, "Extracting ViT embeddings…");
  emptyState.classList.add("hidden");
  hoverCard.classList.add("hidden");

  try {
    const images_b64 = state.images.map(img => img.dataUrl.split(",")[1]);

    showLoading(true, state.currentMethod === "tsne"
      ? "Running t-SNE (this may take ~10s)…"
      : state.currentMethod === "umap"
        ? "Running UMAP…"
        : "Reducing with PCA…");

    const res = await fetch(`${API_BASE}/embed`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ images_b64, method: state.currentMethod }),
    });

    if (!res.ok) {
      let msg = `Server error ${res.status}`;
      try { const err = await res.json(); msg = err.detail || msg; } catch {}
      throw new Error(msg);
    }

    const data = await res.json();
    state.points3d        = data.points_3d;
    state.patchColors     = data.patch_colors;
    state.patchImagesB64  = data.patch_images_b64;
    state.imageIndices    = data.image_indices;
    state.patchesPerImage = data.patches_per_image;
    state.gridSize        = data.grid_size;

    infoTime.textContent   = data.elapsed_ms + " ms";
    infoMethod.textContent = data.method.toUpperCase();

    // Store preprocessed images and refresh canvas
    data.preprocessed_images_b64.forEach((b64, i) => {
      if (state.images[i]) state.images[i].preprocessedB64 = b64;
    });
    updateInfoCards();
    renderImageCanvas();

    await buildScatterPlot(data.points_3d, data.patch_images_b64, data.image_indices);
    renderImageLegend();

    setStatus("done");
    rightSub.textContent = `${data.points_3d.length} patches · ${state.images.length} images · ${data.method.toUpperCase()} · ${data.elapsed_ms} ms`;
    axesLegend.classList.remove("hidden");

  } catch (err) {
    console.error(err);
    setStatus("error");
    rightSub.textContent = "Error: " + err.message;
  } finally {
    showLoading(false);
    runBtn.disabled = false;
  }
}

// ── Patch texture factory ─────────────────────────────────────────────────────
const SPRITE_SCALE = 0.072;  // world-unit size of each thumbnail

function createPatchTexture(b64, borderColor = "rgba(255,255,255,0.5)", highlight = false) {
  return new Promise((resolve) => {
    if (!b64) { resolve(null); return; }
    const img = new Image();
    img.onload = () => {
      const size = 128;  // canvas resolution (upscaled for clarity)
      const border = 2;
      const canvas = document.createElement("canvas");
      canvas.width = size;
      canvas.height = size;
      const ctx = canvas.getContext("2d");

      // Solid background — prevents transparent bleed-through
      ctx.fillStyle = "#111218";
      ctx.fillRect(0, 0, size, size);

      // Patch image
      ctx.drawImage(img, border, border, size - border * 2, size - border * 2);

      // Border
      ctx.strokeStyle = highlight ? "#ffffff" : borderColor;
      ctx.lineWidth   = highlight ? 3 : 1.5;
      if (highlight) {
        ctx.shadowColor = borderColor;
        ctx.shadowBlur  = 12;
      }
      ctx.strokeRect(border / 2, border / 2, size - border, size - border);
      ctx.shadowBlur = 0;

      resolve(new THREE.CanvasTexture(canvas));
    };
    img.src = "data:image/png;base64," + b64;
  });
}

// ── Build 3D scatter plot ─────────────────────────────────────────────────────
async function buildScatterPlot(points, images, imageIndices) {
  // Remove existing points group
  if (pointsGroup) {
    scene.remove(pointsGroup);
    pointsGroup.traverse((obj) => {
      if (obj.material) {
        if (obj.material.map) obj.material.map.dispose();
        obj.material.dispose();
      }
    });
  }
  sphereMeshes = [];
  pointsGroup  = new THREE.Group();

  // Build all textures in parallel, border tinted by image index
  const textures = await Promise.all(images.map((b64, i) => {
    const color = IMAGE_COLORS[imageIndices[i] % IMAGE_COLORS.length];
    return createPatchTexture(b64, color, false);
  }));

  points.forEach(([x, y, z], i) => {
    const mat = new THREE.SpriteMaterial({
      map: textures[i],
      sizeAttenuation: true,
      transparent: false,
      depthWrite: true,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.position.set(x, y, z);
    sprite.scale.setScalar(SPRITE_SCALE);
    sprite.userData = { index: i, imageIdx: imageIndices[i] };
    pointsGroup.add(sprite);
    sphereMeshes.push(sprite);
  });

  scene.add(pointsGroup);
  camera.position.set(0, 0, 3);
  controls.reset();
}

// ── Raycaster for 3D hover ────────────────────────────────────────────────────
const raycaster = new THREE.Raycaster();
raycaster.params.Mesh = {};
const mouse = new THREE.Vector2();
let lastHovered = -1;

threeCanvas.addEventListener("mousemove", (e) => {
  if (!sphereMeshes.length) return;
  const rect = threeCanvas.getBoundingClientRect();
  mouse.x =  ((e.clientX - rect.left)  / rect.width)  * 2 - 1;
  mouse.y = -((e.clientY - rect.top)   / rect.height) * 2 + 1;

  raycaster.setFromCamera(mouse, camera);
  const hits = raycaster.intersectObjects(sphereMeshes);

  if (hits.length > 0) {
    const mesh = hits[0].object;
    const idx    = mesh.userData.index;
    const imgIdx = mesh.userData.imageIdx;
    if (idx !== lastHovered) {
      if (lastHovered >= 0) resetSphere(lastHovered);
      highlightSphere(idx);
      lastHovered = idx;
    }
    // Hover card
    const offset   = state.patchesPerImage.slice(0, imgIdx).reduce((a, b) => a + b, 0);
    const localIdx = idx - offset;
    const grid = state.gridSize;
    const row  = Math.floor(localIdx / grid);
    const col  = localIdx % grid;
    hoverImg.src           = "data:image/png;base64," + state.patchImagesB64[idx];
    hoverLabel.textContent = `Image ${imgIdx + 1} · Patch #${localIdx}`;
    hoverPos.textContent   = `Row ${row} · Col ${col}`;
    hoverCard.classList.remove("hidden");

    // Position card near cursor, avoid overflow
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    hoverCard.style.left = Math.min(cx + 14, rect.width  - 160) + "px";
    hoverCard.style.top  = Math.max(cy - 40, 4) + "px";

    // Sync image grid highlight only for the selected image
    if (imgIdx === state.selectedImageIdx) drawGridLines(localIdx);
    threeCanvas.style.cursor = "pointer";
  } else {
    if (lastHovered >= 0) { resetSphere(lastHovered); lastHovered = -1; }
    hoverCard.classList.add("hidden");
    if (state.patchImagesB64.length) drawGridLines();
    threeCanvas.style.cursor = "default";
  }
});

threeCanvas.addEventListener("mouseleave", () => {
  if (lastHovered >= 0) { resetSphere(lastHovered); lastHovered = -1; }
  hoverCard.classList.add("hidden");
  if (state.patchImagesB64.length) drawGridLines();
});

threeCanvas.addEventListener("click", (e) => {
  if (!sphereMeshes.length) return;
  const rect = threeCanvas.getBoundingClientRect();
  mouse.x =  ((e.clientX - rect.left)  / rect.width)  * 2 - 1;
  mouse.y = -((e.clientY - rect.top)   / rect.height) * 2 + 1;
  raycaster.setFromCamera(mouse, camera);
  const hits = raycaster.intersectObjects(sphereMeshes);
  if (hits.length > 0) {
    const imgIdx = hits[0].object.userData.imageIdx;
    if (imgIdx !== state.selectedImageIdx) selectImage(imgIdx);
  }
});

function highlightSphere(idx) {
  const sprite = sphereMeshes[idx];
  if (!sprite) return;
  sprite.scale.setScalar(SPRITE_SCALE * 2.2);
  const imgIdx = sprite.userData.imageIdx;
  const color  = IMAGE_COLORS[imgIdx % IMAGE_COLORS.length];
  createPatchTexture(state.patchImagesB64[idx], color, true).then((tex) => {
    if (!tex) return;
    if (sprite.material.map) sprite.material.map.dispose();
    sprite.material.map = tex;
    sprite.material.needsUpdate = true;
  });
}
function resetSphere(idx) {
  const sprite = sphereMeshes[idx];
  if (!sprite) return;
  sprite.scale.setScalar(SPRITE_SCALE);
  const imgIdx = sprite.userData.imageIdx;
  const color  = IMAGE_COLORS[imgIdx % IMAGE_COLORS.length];
  createPatchTexture(state.patchImagesB64[idx], color, false).then((tex) => {
    if (!tex) return;
    if (sprite.material.map) sprite.material.map.dispose();
    sprite.material.map = tex;
    sprite.material.needsUpdate = true;
  });
}
function highlightPatchInScene(idx) {
  if (!sphereMeshes.length) return;
  if (lastHovered >= 0) resetSphere(lastHovered);
  if (idx >= 0) highlightSphere(idx);
  lastHovered = idx;
}

// ── UI helpers ────────────────────────────────────────────────────────────────
function setStatus(state) {
  statusBadge.className = "status-badge " + state;
  const labels = { idle: "● Ready", loading: "● Processing…", done: "● Done", error: "● Error" };
  statusBadge.textContent = labels[state] || state;
}

function showLoading(show, text = "") {
  if (show) {
    loadingText.textContent = text;
    loadingOverlay.classList.remove("hidden");
  } else {
    loadingOverlay.classList.add("hidden");
  }
}

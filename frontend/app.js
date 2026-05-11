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

// Per-image color overrides (idx -> hex string), persisted in localStorage
let imageColorOverrides = {};
let showPatchBorder = true;

function getImageColor(idx) {
  return imageColorOverrides[idx] ?? IMAGE_COLORS[idx % IMAGE_COLORS.length];
}
function persistImageColorOverrides() {
  localStorage.setItem("vit_img_colors", JSON.stringify(imageColorOverrides));
}
function loadImageColorOverrides() {
  try { return JSON.parse(localStorage.getItem("vit_img_colors") || "{}"); }
  catch { return {}; }
}
imageColorOverrides = loadImageColorOverrides();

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
  if (w === 0 || h === 0) return; // guard: skip while layout is in transition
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
  animEngine.tick();
  renderer.render(scene, camera);
}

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
      state.images.push({ file, dataUrl: e.target.result, name: file.name, preprocessedB64: null, visible: true });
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
    const color = getImageColor(idx);
    const item = document.createElement("div");
    item.className = "image-thumb-item" + (idx === state.selectedImageIdx ? " selected" : "");
    item.style.setProperty("--img-color", color);
    item.innerHTML = `
      <input type="checkbox" class="img-thumb-visibility" ${imgData.visible ? 'checked' : ''} title="Toggle visibility in 3D space" />
      <input type="color" class="img-thumb-colordot" value="${color}" title="Click to change colour" />
      <img class="img-thumb-preview" src="${imgData.dataUrl}" alt="" />
      <span class="img-thumb-name">${imgData.name}</span>
      <button class="img-thumb-remove" title="Remove">✕</button>
    `;

    const visCb = item.querySelector(".img-thumb-visibility");
    visCb.addEventListener("click", e => e.stopPropagation());
    visCb.addEventListener("change", e => {
      state.images[idx].visible = e.target.checked;
      updatePointsVisibility();
    });

    const cp = item.querySelector(".img-thumb-colordot");
    cp.addEventListener("click", e => e.stopPropagation());
    cp.addEventListener("input", e => {
      imageColorOverrides[idx] = e.target.value;
      item.style.setProperty("--img-color", e.target.value);
      persistImageColorOverrides();
      renderImageLegend();
      if (state.patchImagesB64.length) buildScatterPlot(state.points3d, state.patchImagesB64, state.imageIndices);
    });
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

function updatePointsVisibility() {
  if (!pointsGroup) return;
  sphereMeshes.forEach(sprite => {
    const imgIdx = sprite.userData.imageIdx;
    sprite.visible = state.images[imgIdx] ? state.images[imgIdx].visible : false;
  });
}

function renderImageLegend() {
  if (!state.images.length) { imageLegend.classList.add("hidden"); return; }
  imageLegend.classList.remove("hidden");
  imageLegend.innerHTML = state.images.map((imgData, i) => {
    const color = getImageColor(i);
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
    const hlColor = getImageColor(state.selectedImageIdx);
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
    rebuildParticles(); // refresh bounds after new data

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
let currentSpriteScale = SPRITE_SCALE;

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

      // Patch image — no padding when border is hidden
      const pad = (showPatchBorder || highlight) ? border : 0;
      ctx.drawImage(img, pad, pad, size - pad * 2, size - pad * 2);

      // Border
      if (showPatchBorder || highlight) {
        ctx.strokeStyle = highlight ? "#ffffff" : borderColor;
        ctx.lineWidth   = highlight ? 3 : 1.5;
        if (highlight) {
          ctx.shadowColor = borderColor;
          ctx.shadowBlur  = 12;
        }
        ctx.strokeRect(border / 2, border / 2, size - border, size - border);
        ctx.shadowBlur = 0;
      }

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
    const color = getImageColor(imageIndices[i]);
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
    sprite.scale.setScalar(currentSpriteScale);
    sprite.userData = { index: i, imageIdx: imageIndices[i] };
    sprite.visible = state.images[imageIndices[i]] ? state.images[imageIndices[i]].visible : true;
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
  sprite.scale.setScalar(currentSpriteScale * 2.2);
  const imgIdx = sprite.userData.imageIdx;
  const color  = getImageColor(imgIdx);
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
  sprite.scale.setScalar(currentSpriteScale);
  const imgIdx = sprite.userData.imageIdx;
  const color  = getImageColor(imgIdx);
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

// ══════════════════════════════════════════════════════════════════════════════
// SETTINGS + ANIMATION ENGINE
// ══════════════════════════════════════════════════════════════════════════════

// ── Sprite size update ────────────────────────────────────────────────────────
function updateAllSpriteSizes(scale) {
  currentSpriteScale = scale;
  sphereMeshes.forEach((s, i) => {
    if (i !== lastHovered) s.scale.setScalar(scale);
  });
}

// ── Focus Mode ────────────────────────────────────────────────────────────────
function setFocusMode(on) {
  // Disconnect observer so intermediate h=0 frames don't corrupt camera
  resizeObs.disconnect();
  document.getElementById("app").classList.toggle("focus-mode", on);
  // Re-attach and resize once layout is fully settled
  setTimeout(() => {
    resizeObs.observe(threeCanvas.parentElement);
    resizeRenderer();
  }, 200);
}

// ── Easing Functions ──────────────────────────────────────────────────────────
const easings = {
  linear:         t => t,
  easeInCubic:    t => t * t * t,
  easeOutCubic:   t => 1 - Math.pow(1 - t, 3),
  easeInOutCubic: t => t < 0.5 ? 4*t*t*t : 1 - Math.pow(-2*t+2, 3)/2,
};

// ── Animation Generators ──────────────────────────────────────────────────────
function genRotate(cam, target, opts = {}) {
  const { degrees = 360, axis = "y", duration = 5000, easing = "linear" } = opts;
  const angle = (degrees * Math.PI) / 180;
  const rel = { x: cam.x - target.x, y: cam.y - target.y, z: cam.z - target.z };
  return {
    duration, easing,
    metadata: { type: "rotate", degrees, axis, duration },
    interpolate(t) {
      const a = angle * t;
      let r = { ...rel };
      if (axis === "y") { r.x = rel.x*Math.cos(a) - rel.z*Math.sin(a); r.z = rel.x*Math.sin(a) + rel.z*Math.cos(a); }
      else if (axis === "x") { r.y = rel.y*Math.cos(a) - rel.z*Math.sin(a); r.z = rel.y*Math.sin(a) + rel.z*Math.cos(a); }
      else { r.x = rel.x*Math.cos(a) - rel.y*Math.sin(a); r.y = rel.x*Math.sin(a) + rel.y*Math.cos(a); }
      return { cameraPos: { x: r.x+target.x, y: r.y+target.y, z: r.z+target.z }, targetPos: { ...target } };
    }
  };
}

function genZoom(cam, target, opts = {}) {
  const { factor = 2.0, duration = 3000, easing = "easeInOutCubic" } = opts;
  const dir  = { x: cam.x-target.x, y: cam.y-target.y, z: cam.z-target.z };
  const dist = Math.sqrt(dir.x**2 + dir.y**2 + dir.z**2) || 0.001;
  const nd   = { x: dir.x/dist, y: dir.y/dist, z: dir.z/dist };
  const targetDist = dist / factor;
  return {
    duration, easing,
    metadata: { type: "zoom", factor, duration },
    interpolate(t) {
      const d = dist + (targetDist - dist) * t;
      return { cameraPos: { x: target.x+nd.x*d, y: target.y+nd.y*d, z: target.z+nd.z*d }, targetPos: { ...target } };
    }
  };
}

function genSpiral(cam, target, opts = {}) {
  const { direction = "up", rotations = 2, heightChange = 1.5, duration = 6000, easing = "linear" } = opts;
  const totalAngle = rotations * 2 * Math.PI;
  const heightDelta = direction === "up" ? heightChange : -heightChange;
  const rel = { x: cam.x - target.x, y: cam.y - target.y, z: cam.z - target.z };
  return {
    duration, easing,
    metadata: { type: "spiral", direction, rotations, heightChange, duration },
    interpolate(t) {
      const a = totalAngle * t;
      const hOff = direction === "oscillate" ? Math.sin(t*2*Math.PI)*Math.abs(heightChange) : heightDelta * t;
      const r = { x: rel.x*Math.cos(a) - rel.z*Math.sin(a), y: rel.y + hOff, z: rel.x*Math.sin(a) + rel.z*Math.cos(a) };
      return { cameraPos: { x: r.x+target.x, y: r.y+target.y, z: r.z+target.z }, targetPos: { ...target } };
    }
  };
}

function genWander(cam, target, opts = {}) {
  const { amplitude = 1.0, frequency = 0.5, duration = 8000, easing = "linear" } = opts;
  return {
    duration, easing,
    metadata: { type: "wander", amplitude, frequency, duration },
    interpolate(t) {
      const a1 = amplitude * Math.sin(t * frequency * Math.PI * 2);
      const a2 = amplitude * 0.7 * Math.sin(t * frequency * Math.PI * 3.17);
      const a3 = amplitude * 0.5 * Math.sin(t * frequency * Math.PI * 5.31);
      return {
        cameraPos: { x: cam.x + a1, y: cam.y + a2, z: cam.z + a3 },
        targetPos: { x: target.x + a1*0.3, y: target.y + a2*0.3, z: target.z + a3*0.3 }
      };
    }
  };
}

const GENERATORS = { rotate: genRotate, zoom: genZoom, spiral: genSpiral, wander: genWander };

// ── Animation Engine ──────────────────────────────────────────────────────────
// ── Scene background + particles ────────────────────────────────────────────
let bgSettings = { startColor: '#111218', endColor: '#1f2035', gradient: false };
let particleMesh = null;
let particleSettings = { enabled: false, count: 600, size: 1.5, color: '#a0a8c0' };

function hexToThreeColor(hex) {
  return new THREE.Color(hex);
}

function setSceneBackground() {
  if (bgSettings.gradient) {
    // Draw gradient onto a canvas and use as texture
    const sz  = 512;
    const cnv = document.createElement('canvas');
    cnv.width = sz; cnv.height = sz;
    const ctx = cnv.getContext('2d');
    const grad = ctx.createLinearGradient(0, 0, sz, sz);
    grad.addColorStop(0, bgSettings.startColor);
    grad.addColorStop(1, bgSettings.endColor);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, sz, sz);
    const tex = new THREE.CanvasTexture(cnv);
    scene.background = tex;
    renderer.setClearColor(0x000000, 0);
  } else {
    scene.background = hexToThreeColor(bgSettings.startColor);
    renderer.setClearColor(bgSettings.startColor, 1);
  }
}

function rebuildParticles() {
  // Remove old particle mesh
  if (particleMesh) { scene.remove(particleMesh); particleMesh.geometry.dispose(); particleMesh.material.dispose(); particleMesh = null; }
  if (!particleSettings.enabled) return;

  // Determine bounds from current scatter points, or fall back to unit cube
  const pts  = state.points3d;
  let xMin = -5, xMax = 5, yMin = -5, yMax = 5, zMin = -5, zMax = 5;
  if (pts.length) {
    xMin = Math.min(...pts.map(p => p[0])); xMax = Math.max(...pts.map(p => p[0]));
    yMin = Math.min(...pts.map(p => p[1])); yMax = Math.max(...pts.map(p => p[1]));
    zMin = Math.min(...pts.map(p => p[2])); zMax = Math.max(...pts.map(p => p[2]));
  }
  const EXP = 3.0;
  const rx = (xMax - xMin) * EXP, ry = (yMax - yMin) * EXP, rz = (zMax - zMin) * EXP;
  const cx = (xMin + xMax) / 2,   cy = (yMin + yMax) / 2,   cz = (zMin + zMax) / 2;

  const n   = particleSettings.count;
  const pos = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    pos[i*3]   = cx + (Math.random() - 0.5) * rx;
    pos[i*3+1] = cy + (Math.random() - 0.5) * ry;
    pos[i*3+2] = cz + (Math.random() - 0.5) * rz;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const mat = new THREE.PointsMaterial({
    size:            particleSettings.size * 0.04,
    color:           new THREE.Color(particleSettings.color),
    transparent:     true,
    opacity:         0.7,
    sizeAttenuation: true,
    depthWrite:      false,
  });
  particleMesh = new THREE.Points(geo, mat);
  scene.add(particleMesh);
}

const BLEND_MS = 350; // crossfade window at each step boundary

function lerpState(a, b, t) {
  return {
    cameraPos: {
      x: a.cameraPos.x + (b.cameraPos.x - a.cameraPos.x) * t,
      y: a.cameraPos.y + (b.cameraPos.y - a.cameraPos.y) * t,
      z: a.cameraPos.z + (b.cameraPos.z - a.cameraPos.z) * t,
    },
    targetPos: {
      x: a.targetPos.x + (b.targetPos.x - a.targetPos.x) * t,
      y: a.targetPos.y + (b.targetPos.y - a.targetPos.y) * t,
      z: a.targetPos.z + (b.targetPos.z - a.targetPos.z) * t,
    }
  };
}

const animEngine = (() => {
  const seq = {
    isPlaying: false, isPaused: false,
    keyframes: [], startTime: 0, elapsedBeforePause: 0,
    loop: false, speed: 1.0, totalDuration: 0
  };

  function calcTotal(kfs) { return kfs.reduce((s, kf) => s + (kf.duration || 3000), 0); }

  function hydrateKeyframes(rawFrames) {
    let curCam = camera.position.clone();
    let curTgt = controls.target.clone();
    return rawFrames.map(frame => {
      const gen = GENERATORS[frame.metadata?.type];
      if (gen) {
        const sCam = { x: curCam.x, y: curCam.y, z: curCam.z };
        const sTgt = { x: curTgt.x, y: curTgt.y, z: curTgt.z };
        const kf   = gen(sCam, sTgt, { ...frame.metadata, duration: frame.duration, easing: frame.easing });
        const end  = kf.interpolate(1);
        curCam.set(end.cameraPos.x, end.cameraPos.y, end.cameraPos.z);
        curTgt.set(end.targetPos.x, end.targetPos.y, end.targetPos.z);
        return kf;
      }
      // fallback linear lerp
      const s = curCam.clone(), st = curTgt.clone();
      const e  = new THREE.Vector3(frame.cameraPos?.x||0, frame.cameraPos?.y||0, frame.cameraPos?.z||0);
      const et = new THREE.Vector3(frame.targetPos?.x||0, frame.targetPos?.y||0, frame.targetPos?.z||0);
      curCam.copy(e); curTgt.copy(et);
      return { ...frame, interpolate: t => ({ cameraPos: new THREE.Vector3().lerpVectors(s, e, t), targetPos: new THREE.Vector3().lerpVectors(st, et, t) }) };
    });
  }

  return {
    play(rawFrames, options = {}) {
      if (!rawFrames?.length) return;
      const kfs = hydrateKeyframes(rawFrames);
      seq.isPlaying = true; seq.isPaused = false;
      seq.keyframes = kfs; seq.startTime = performance.now();
      seq.elapsedBeforePause = 0;
      seq.loop  = options.loop  || false;
      seq.speed = options.speed || 1.0;
      seq.totalDuration = calcTotal(kfs);
      controls.enabled = false;
      animPanelSetPlaying(true);
    },
    pause() {
      if (!seq.isPlaying || seq.isPaused) return;
      seq.elapsedBeforePause = (performance.now() - seq.startTime) * seq.speed;
      seq.isPaused = true;
      animPanelSetPaused(true);
    },
    resume() {
      if (!seq.isPlaying || !seq.isPaused) return;
      seq.startTime = performance.now() - seq.elapsedBeforePause / seq.speed;
      seq.isPaused = false;
      animPanelSetPaused(false);
    },
    stop() {
      seq.isPlaying = false; seq.isPaused = false;
      controls.enabled = true;
      setFocusMode(false);
      animPanelSetPlaying(false);
    },
    setSpeed(s) {
      if (seq.isPlaying && !seq.isPaused) {
        const elapsed = (performance.now() - seq.startTime) * seq.speed;
        seq.speed = s;
        seq.startTime = performance.now() - elapsed / s;
      } else { seq.speed = s; }
    },
    getState() {
      const currentTime = seq.isPlaying
        ? Math.min((performance.now() - seq.startTime) * seq.speed, seq.totalDuration)
        : 0;
      return { isPlaying: seq.isPlaying, isPaused: seq.isPaused, currentTime, totalDuration: seq.totalDuration };
    },
    tick() {
      if (!seq.isPlaying || seq.isPaused || !seq.keyframes.length) return;
      const elapsed = (performance.now() - seq.startTime) * seq.speed;
      if (elapsed >= seq.totalDuration) {
        if (seq.loop) {
          seq.startTime = performance.now();
        } else {
          const last = seq.keyframes[seq.keyframes.length - 1];
          const end  = last.interpolate(1);
          camera.position.set(end.cameraPos.x, end.cameraPos.y, end.cameraPos.z);
          controls.target.set(end.targetPos.x, end.targetPos.y, end.targetPos.z);
          this.stop();
        }
        return;
      }
      let acc = 0;
      for (let i = 0; i < seq.keyframes.length; i++) {
        const kf  = seq.keyframes[i];
        const dur = kf.duration || 3000;
        if (elapsed <= acc + dur) {
          const localT = (elapsed - acc) / dur;
          const easeFn = easings[kf.easing || "easeInOutCubic"] || easings.linear;
          const t  = easeFn(Math.max(0, Math.min(1, localT)));
          let st   = kf.interpolate(t);

          // ── Crossfade into the next step during the last BLEND_MS ──────────
          const nextKf = seq.keyframes[i + 1];
          if (nextKf) {
            const timeLeft = (acc + dur) - elapsed;
            if (timeLeft < BLEND_MS) {
              const blendT   = easings.easeInOutCubic(1 - timeLeft / BLEND_MS);
              const nextSt   = nextKf.interpolate(0);
              st = lerpState(st, nextSt, blendT);
            }
          }

          camera.position.set(st.cameraPos.x, st.cameraPos.y, st.cameraPos.z);
          controls.target.set(st.targetPos.x, st.targetPos.y, st.targetPos.z);
          camera.lookAt(controls.target);
          break;
        }
        acc += dur;
      }
    }
  };
})();

// ── LocalStorage ──────────────────────────────────────────────────────────────
function loadSavedAnimations() {
  try { return JSON.parse(localStorage.getItem("vit_animations") || "[]"); }
  catch { return []; }
}
function persistAnimations() {
  localStorage.setItem("vit_animations", JSON.stringify(savedAnimations));
}

// ── Settings Panel ────────────────────────────────────────────────────────────
// ── Display Settings persistence ──────────────────────────────────────────────
const DS_KEY = "vit_display_settings";

function saveDisplaySettings() {
  const s = {
    spriteSize:      parseFloat(document.getElementById("sl-sprite").value),
    autoRotate:      document.getElementById("cb-autorotate").checked,
    rotateSpeed:     parseFloat(document.getElementById("sl-rotspeed").value),
    showAxes:        document.getElementById("cb-axes").checked,
    showPatchBorder: document.getElementById("cb-border").checked,
    showAnimPanel:   document.getElementById("cb-animshow").checked,
    bgStartColor:    document.getElementById("cp-bg-start").value,
    bgEndColor:      document.getElementById("cp-bg-end").value,
    bgGradient:      document.getElementById("cb-bg-gradient").checked,
    particlesEnabled: document.getElementById("cb-particles").checked,
    particleCount:   parseInt(document.getElementById("sl-pcount").value),
    particleSize:    parseFloat(document.getElementById("sl-psize").value),
    particleColor:   document.getElementById("cp-pcolor").value,
  };
  localStorage.setItem(DS_KEY, JSON.stringify(s));
}

function loadDisplaySettings() {
  try { return JSON.parse(localStorage.getItem(DS_KEY) || "null"); }
  catch { return null; }
}

function initSettingsPanel() {
  const toggle = document.getElementById("settings-toggle");
  const panel  = document.getElementById("settings-panel");
  const close  = document.getElementById("settings-close");
  toggle.addEventListener("click", () => panel.classList.toggle("hidden"));
  close.addEventListener("click",  () => panel.classList.add("hidden"));

  // ── Restore saved values into DOM ─────────────────────────────────────────
  const saved = loadDisplaySettings();
  if (saved) {
    if (saved.spriteSize      != null) document.getElementById("sl-sprite").value      = saved.spriteSize;
    if (saved.autoRotate      != null) document.getElementById("cb-autorotate").checked = saved.autoRotate;
    if (saved.rotateSpeed     != null) document.getElementById("sl-rotspeed").value     = saved.rotateSpeed;
    if (saved.showAxes        != null) document.getElementById("cb-axes").checked       = saved.showAxes;
    if (saved.showAnimPanel   != null) document.getElementById("cb-animshow").checked   = saved.showAnimPanel;
    if (saved.bgStartColor)            document.getElementById("cp-bg-start").value     = saved.bgStartColor;
    if (saved.bgEndColor)              document.getElementById("cp-bg-end").value       = saved.bgEndColor;
    if (saved.bgGradient      != null) document.getElementById("cb-bg-gradient").checked = saved.bgGradient;
    if (saved.particlesEnabled != null) document.getElementById("cb-particles").checked = saved.particlesEnabled;
    if (saved.particleCount   != null) document.getElementById("sl-pcount").value       = saved.particleCount;
    if (saved.particleSize    != null) document.getElementById("sl-psize").value        = saved.particleSize;
    if (saved.particleColor)           document.getElementById("cp-pcolor").value       = saved.particleColor;
  }

  // ── Sprite Size ───────────────────────────────────────────────────────────
  const slSprite  = document.getElementById("sl-sprite");
  const lblSprite = document.getElementById("lbl-sprite");
  function applySpriteSize() {
    const v = parseFloat(slSprite.value);
    lblSprite.textContent = v.toFixed(3);
    updateAllSpriteSizes(v);
    saveDisplaySettings();
  }
  slSprite.addEventListener("input", applySpriteSize);
  applySpriteSize();

  // ── Auto Rotate ───────────────────────────────────────────────────────────
  const cbAutoRotate = document.getElementById("cb-autorotate");
  const rowRotSpeed  = document.getElementById("row-rotspeed");
  function syncAutoRotate() {
    controls.autoRotate = cbAutoRotate.checked;
    rowRotSpeed.classList.toggle("fp-hidden-row", !cbAutoRotate.checked);
    saveDisplaySettings();
  }
  cbAutoRotate.addEventListener("change", syncAutoRotate);
  syncAutoRotate();

  const slRotSpeed  = document.getElementById("sl-rotspeed");
  const lblRotSpeed = document.getElementById("lbl-rotspeed");
  function applyRotSpeed() {
    controls.autoRotateSpeed = parseFloat(slRotSpeed.value);
    lblRotSpeed.textContent  = parseFloat(slRotSpeed.value).toFixed(1);
    saveDisplaySettings();
  }
  slRotSpeed.addEventListener("input", applyRotSpeed);
  applyRotSpeed();

  // ── Show Axes ─────────────────────────────────────────────────────────────
  const cbAxes = document.getElementById("cb-axes");
  function applyAxes() { axesHelper.visible = cbAxes.checked; saveDisplaySettings(); }
  cbAxes.addEventListener("change", applyAxes);
  applyAxes();

  // ── Show Patch Borders ────────────────────────────────────────────────────
  const cbBorder = document.getElementById("cb-border");
  if (saved?.showPatchBorder != null) {
    cbBorder.checked = saved.showPatchBorder;
    showPatchBorder  = saved.showPatchBorder;
  }
  cbBorder.addEventListener("change", () => {
    showPatchBorder = cbBorder.checked;
    saveDisplaySettings();
    if (state.patchImagesB64.length) buildScatterPlot(state.points3d, state.patchImagesB64, state.imageIndices);
  });

  // ── Show Animation Panel ──────────────────────────────────────────────────
  const cbAnimShow = document.getElementById("cb-animshow");
  function applyAnimShow() {
    document.getElementById("anim-panel").classList.toggle("hidden", !cbAnimShow.checked);
    saveDisplaySettings();
  }
  cbAnimShow.addEventListener("change", applyAnimShow);
  applyAnimShow();

  // ── Background ────────────────────────────────────────────────────────────
  const cpBgStart  = document.getElementById("cp-bg-start");
  const cpBgEnd    = document.getElementById("cp-bg-end");
  const cbGradient = document.getElementById("cb-bg-gradient");
  function applyBg() {
    bgSettings.startColor = cpBgStart.value;
    bgSettings.endColor   = cpBgEnd.value;
    bgSettings.gradient   = cbGradient.checked;
    setSceneBackground();
    saveDisplaySettings();
  }
  function syncGradientEnd() {
    cpBgEnd.style.opacity = cbGradient.checked ? "1" : "0.35";
    applyBg();
  }
  cpBgStart.addEventListener("input",   applyBg);
  cpBgEnd.addEventListener("input",     applyBg);
  cbGradient.addEventListener("change", syncGradientEnd);
  syncGradientEnd();

  // ── Particles ─────────────────────────────────────────────────────────────
  const cbParticles  = document.getElementById("cb-particles");
  const rowParticles = document.getElementById("row-particles");
  const slPcount     = document.getElementById("sl-pcount");
  const lblPcount    = document.getElementById("lbl-pcount");
  const slPsize      = document.getElementById("sl-psize");
  const lblPsize     = document.getElementById("lbl-psize");
  const cpPcolor     = document.getElementById("cp-pcolor");

  function applyParticleToggle() {
    particleSettings.enabled = cbParticles.checked;
    rowParticles.style.display = cbParticles.checked ? "flex" : "none";
    rebuildParticles();
    saveDisplaySettings();
  }
  cbParticles.addEventListener("change", applyParticleToggle);
  applyParticleToggle();

  function applyParticleCount() {
    lblPcount.textContent  = slPcount.value;
    particleSettings.count = parseInt(slPcount.value);
    if (particleSettings.enabled) rebuildParticles();
    saveDisplaySettings();
  }
  slPcount.addEventListener("input", applyParticleCount);
  applyParticleCount();

  function applyParticleSize() {
    lblPsize.textContent = parseFloat(slPsize.value).toFixed(1);
    particleSettings.size = parseFloat(slPsize.value);
    if (particleMesh) particleMesh.material.size = particleSettings.size * 0.04;
    saveDisplaySettings();
  }
  slPsize.addEventListener("input", applyParticleSize);
  applyParticleSize();

  cpPcolor.addEventListener("input", () => {
    particleSettings.color = cpPcolor.value;
    if (particleMesh) particleMesh.material.color.set(cpPcolor.value);
    saveDisplaySettings();
  });
}

// ── Animation Panel ───────────────────────────────────────────────────────────
let animPanelLoop   = false;
let savedAnimations = loadSavedAnimations();
let currentAnimation = null;

function initAnimPanel() {
  populateAnimSelect();

  const animSelect = document.getElementById("anim-select");
  const editBtn    = document.getElementById("anim-edit-btn");
  const delBtn     = document.getElementById("anim-del-btn");
  const newBtn     = document.getElementById("anim-new-btn");
  const playBtn    = document.getElementById("anim-play-btn");
  const stopBtn    = document.getElementById("anim-stop-btn");
  const loopBtn    = document.getElementById("anim-loop-btn");
  const slSpeed    = document.getElementById("sl-aspeed");
  const lblSpeed   = document.getElementById("lbl-aspeed");

  animSelect.addEventListener("change", () => {
    currentAnimation = savedAnimations.find(a => a.name === animSelect.value) || null;
    editBtn.disabled = delBtn.disabled = !currentAnimation;
  });

  newBtn.addEventListener("click",  () => openEditor(null));
  editBtn.addEventListener("click", () => { if (currentAnimation) openEditor(currentAnimation); });
  delBtn.addEventListener("click",  () => {
    if (!currentAnimation) return;
    if (!confirm(`Delete "${currentAnimation.name}"?`)) return;
    savedAnimations   = savedAnimations.filter(a => a.name !== currentAnimation.name);
    currentAnimation  = null;
    persistAnimations();
    populateAnimSelect();
    editBtn.disabled = delBtn.disabled = true;
  });

  playBtn.addEventListener("click", () => {
    const st = animEngine.getState();
    if (st.isPlaying && !st.isPaused)  { animEngine.pause(); return; }
    if (st.isPaused)                   { animEngine.resume(); return; }
    if (!currentAnimation?.steps?.length) { alert("No animation selected. Create one first."); return; }
    animEngine.play(currentAnimation.steps, { loop: animPanelLoop, speed: parseFloat(slSpeed.value) });
    if (document.getElementById("cb-focus").checked) setFocusMode(true);
  });

  stopBtn.addEventListener("click", () => animEngine.stop());

  document.getElementById("anim-present-btn").addEventListener("click", () => {
    if (!currentAnimation?.steps?.length) { alert("No animation selected. Create one first."); return; }
    setFocusMode(true);
    animEngine.play(currentAnimation.steps, { loop: animPanelLoop, speed: parseFloat(slSpeed.value) });
  });

  loopBtn.addEventListener("click", () => {
    animPanelLoop = !animPanelLoop;
    loopBtn.classList.toggle("active", animPanelLoop);
  });

  slSpeed.addEventListener("input", () => {
    const v = parseFloat(slSpeed.value);
    lblSpeed.textContent = v.toFixed(2) + "×";
    animEngine.setSpeed(v);
  });

  // Progress polling
  setInterval(() => {
    const st = animEngine.getState();
    const fill = document.getElementById("anim-prog-fill");
    const curT = document.getElementById("anim-cur-t");
    const totT = document.getElementById("anim-tot-t");
    if (st.totalDuration > 0) {
      fill.style.width = Math.min(st.currentTime / st.totalDuration, 1) * 100 + "%";
      curT.textContent = fmtTime(st.currentTime);
      totT.textContent = fmtTime(st.totalDuration);
    } else {
      fill.style.width = "0%";
      curT.textContent = "0:00";
    }
  }, 100);
}

function fmtTime(ms) {
  const s = Math.floor(ms / 1000);
  return `${Math.floor(s/60)}:${(s%60).toString().padStart(2, "0")}`;
}

function animPanelSetPlaying(playing) {
  const playBtn = document.getElementById("anim-play-btn");
  const stopBtn = document.getElementById("anim-stop-btn");
  if (playing) { playBtn.textContent = "⏸"; playBtn.classList.add("is-pause");    stopBtn.disabled = false; }
  else         { playBtn.textContent = "▶"; playBtn.classList.remove("is-pause"); stopBtn.disabled = true;  }
}
function animPanelSetPaused(paused) {
  const playBtn = document.getElementById("anim-play-btn");
  playBtn.textContent = paused ? "▶" : "⏸";
  playBtn.classList.toggle("is-pause", !paused);
}

function populateAnimSelect() {
  const sel = document.getElementById("anim-select");
  sel.innerHTML = '<option value="">— Select Animation —</option>';
  savedAnimations.forEach(a => {
    const opt = document.createElement("option");
    opt.value = a.name; opt.textContent = a.name;
    sel.appendChild(opt);
  });
  if (currentAnimation) sel.value = currentAnimation.name;
}

// ── Animation Editor ──────────────────────────────────────────────────────────
let editorSteps  = [];
let editingName  = null;

const STEP_DEFAULTS = {
  rotate: { degrees: 360, axis: "y",  duration: 5000, easing: "linear" },
  zoom:   { factor: 2.0,              duration: 3000, easing: "easeInOutCubic" },
  spiral: { direction: "up", rotations: 2, heightChange: 1.5, duration: 6000, easing: "linear" },
  wander: { amplitude: 1.0, frequency: 0.5, duration: 8000, easing: "linear" },
};

const STEP_PARAM_DEFS = {
  rotate: [
    { key: "degrees",  label: "Degrees",       type: "number", min: -720,  max: 720,   step: 15 },
    { key: "axis",     label: "Axis",           type: "select", options: ["y","x","z"] },
    { key: "duration", label: "Duration (ms)",  type: "number", min: 500,   max: 30000, step: 500 },
    { key: "easing",   label: "Easing",         type: "select", options: ["linear","easeInCubic","easeOutCubic","easeInOutCubic"] },
  ],
  zoom: [
    { key: "factor",   label: "Zoom Factor",    type: "number", min: 0.1,   max: 10,    step: 0.1 },
    { key: "duration", label: "Duration (ms)",  type: "number", min: 500,   max: 30000, step: 500 },
    { key: "easing",   label: "Easing",         type: "select", options: ["linear","easeInCubic","easeOutCubic","easeInOutCubic"] },
  ],
  spiral: [
    { key: "rotations",   label: "Rotations",      type: "number", min: 0.25, max: 10, step: 0.25 },
    { key: "direction",   label: "Direction",       type: "select", options: ["up","down","oscillate"] },
    { key: "heightChange",label: "Height Change",   type: "number", min: 0.1,  max: 10, step: 0.1 },
    { key: "duration",    label: "Duration (ms)",   type: "number", min: 500,  max: 30000, step: 500 },
    { key: "easing",      label: "Easing",          type: "select", options: ["linear","easeInCubic","easeOutCubic","easeInOutCubic"] },
  ],
  wander: [
    { key: "amplitude", label: "Amplitude",     type: "number", min: 0.1, max: 5,     step: 0.1 },
    { key: "frequency", label: "Frequency",     type: "number", min: 0.1, max: 5,     step: 0.1 },
    { key: "duration",  label: "Duration (ms)", type: "number", min: 500, max: 30000, step: 500 },
    { key: "easing",    label: "Easing",        type: "select", options: ["linear","easeInCubic","easeOutCubic","easeInOutCubic"] },
  ],
};

const NUM_KEYS = new Set(["degrees","factor","rotations","heightChange","amplitude","frequency","duration"]);

function openEditor(anim) {
  const nameInput = document.getElementById("aeb-name");
  if (anim) {
    editingName  = anim.name;
    nameInput.value = anim.name;
    editorSteps  = anim.steps.map(s => ({ type: s.type, params: { ...s.params } }));
  } else {
    editingName  = null;
    nameInput.value = "";
    editorSteps  = [];
  }
  renderEditorSteps();
  document.getElementById("anim-editor").classList.remove("hidden");
}

function closeEditor() {
  document.getElementById("anim-editor").classList.add("hidden");
}

function updateEditorTotal() {
  const total = editorSteps.reduce((s, step) => s + (step.params.duration || 3000), 0);
  const el = document.getElementById("aeb-total-dur");
  if (el) el.textContent = `Total: ${(total / 1000).toFixed(1)} s`;
}

function renderEditorSteps() {
  const container = document.getElementById("aeb-steps");
  if (!editorSteps.length) {
    container.innerHTML = '<div class="aeb-empty">No steps yet. Add a step below.</div>';
    updateEditorTotal();
    return;
  }
  container.innerHTML = "";
  editorSteps.forEach((step, idx) => {
    const defs = STEP_PARAM_DEFS[step.type] || [];
    const paramsHtml = defs.map(def => {
      const val = step.params[def.key] ?? (STEP_DEFAULTS[step.type]?.[def.key] ?? "");
      if (def.type === "select") {
        const opts = def.options.map(o => `<option value="${o}"${o===val?" selected":""}>${o}</option>`).join("");
        return `<div class="aeb-param"><label>${def.label}</label><select data-idx="${idx}" data-key="${def.key}">${opts}</select></div>`;
      }
      return `<div class="aeb-param"><label>${def.label}</label><input type="number" data-idx="${idx}" data-key="${def.key}" value="${val}" min="${def.min??""}" max="${def.max??""}" step="${def.step??1}" /></div>`;
    }).join("");

    const div = document.createElement("div");
    div.className = "aeb-step";
    div.innerHTML = `
      <div class="aeb-step-head">
        <span class="aeb-step-type ${step.type}">${step.type}</span>
        <span class="aeb-step-dur">${((step.params.duration||3000)/1000).toFixed(1)}s</span>
        <button class="aeb-step-mv aeb-mv-up" data-idx="${idx}" title="Move up">↑</button>
        <button class="aeb-step-mv aeb-mv-dn" data-idx="${idx}" title="Move down">↓</button>
        <button class="aeb-step-remove" data-idx="${idx}" title="Remove">✕</button>
      </div>
      <div class="aeb-step-params">${paramsHtml}</div>
    `;
    container.appendChild(div);
  });

  container.querySelectorAll("input[data-idx], select[data-idx]").forEach(el => {
    el.addEventListener("change", () => {
      const i   = parseInt(el.dataset.idx);
      const key = el.dataset.key;
      editorSteps[i].params[key] = NUM_KEYS.has(key) ? parseFloat(el.value) : el.value;
      if (key === "duration") {
        const dur = container.querySelectorAll(".aeb-step")[i]?.querySelector(".aeb-step-dur");
        if (dur) dur.textContent = (parseFloat(el.value)/1000).toFixed(1) + "s";
      }
      updateEditorTotal();
    });
  });
  container.querySelectorAll(".aeb-step-remove").forEach(btn => {
    btn.addEventListener("click", () => { editorSteps.splice(parseInt(btn.dataset.idx), 1); renderEditorSteps(); });
  });
  container.querySelectorAll(".aeb-mv-up").forEach(btn => {
    btn.addEventListener("click", () => {
      const i = parseInt(btn.dataset.idx);
      if (i > 0) { [editorSteps[i-1], editorSteps[i]] = [editorSteps[i], editorSteps[i-1]]; renderEditorSteps(); }
    });
  });
  container.querySelectorAll(".aeb-mv-dn").forEach(btn => {
    btn.addEventListener("click", () => {
      const i = parseInt(btn.dataset.idx);
      if (i < editorSteps.length-1) { [editorSteps[i], editorSteps[i+1]] = [editorSteps[i+1], editorSteps[i]]; renderEditorSteps(); }
    });
  });
  updateEditorTotal();
}

function initAnimEditor() {
  document.getElementById("aeb-close").addEventListener("click",  closeEditor);
  document.getElementById("aeb-cancel").addEventListener("click", closeEditor);
  document.getElementById("anim-editor").addEventListener("click", e => { if (e.target === document.getElementById("anim-editor")) closeEditor(); });

  document.querySelectorAll(".aeb-add button[data-type]").forEach(btn => {
    btn.addEventListener("click", () => {
      const type = btn.dataset.type;
      editorSteps.push({ type, params: { ...STEP_DEFAULTS[type] } });
      renderEditorSteps();
    });
  });

  document.getElementById("aeb-save").addEventListener("click", () => {
    const name = document.getElementById("aeb-name").value.trim();
    if (!name) { alert("Please enter a name for this animation."); return; }
    if (!editorSteps.length) { alert("Please add at least one step."); return; }
    const anim = {
      name,
      steps: editorSteps.map(s => ({
        type:     s.type,
        duration: s.params.duration || 3000,
        easing:   s.params.easing   || "easeInOutCubic",
        metadata: { type: s.type, ...s.params },
        params:   { ...s.params },
      }))
    };
    savedAnimations = savedAnimations.filter(a => a.name !== name && a.name !== editingName);
    savedAnimations.push(anim);
    persistAnimations();
    currentAnimation = anim;
    populateAnimSelect();
    document.getElementById("anim-select").value = anim.name;
    document.getElementById("anim-edit-btn").disabled = false;
    document.getElementById("anim-del-btn").disabled  = false;
    closeEditor();
  });
}

// ── ESC exits focus mode ──────────────────────────────────────────────────────
window.addEventListener("keydown", e => {
  if (e.key === "Escape") { animEngine.stop(); setFocusMode(false); }
});

// ── Boot ──────────────────────────────────────────────────────────────────────
initSettingsPanel();
initAnimPanel();
initAnimEditor();
animate();


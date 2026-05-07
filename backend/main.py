"""
ViT Patch Embedding Visualization - FastAPI Backend
Extracts patch embeddings from ViT and reduces them to 3D for visualization.
"""
import io
import base64
import time
from typing import Literal

import numpy as np
import torch
import timm
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

app = FastAPI(title="ViT Embedding Visualizer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Model singleton
# ---------------------------------------------------------------------------
_model = None
_transform = None
_mean = None
_std = None

def get_model():
    global _model, _transform, _mean, _std
    if _model is None:
        print("[INFO] Loading ViT model...")
        _model = timm.create_model("vit_base_patch16_224", pretrained=True)
        _model.eval()
        data_cfg = timm.data.resolve_model_data_config(_model)
        _transform = timm.data.create_transform(**data_cfg, is_training=False)
        _mean = np.array(data_cfg["mean"])
        _std  = np.array(data_cfg["std"])
        print(f"[INFO] Model loaded. mean={_mean}, std={_std}")
    return _model, _transform, _mean, _std


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class EmbedRequest(BaseModel):
    images_b64: list[str]                               # base64 PNG/JPEG list
    method: Literal["pca", "umap", "tsne"] = "pca"


class EmbedResponse(BaseModel):
    points_3d: list[list[float]]        # shape [total_N, 3]
    patch_colors: list[list[int]]       # shape [total_N, 3]  mean RGB per patch
    patch_images_b64: list[str]         # base64 PNG for each patch
    preprocessed_images_b64: list[str]  # one per input image
    image_indices: list[int]            # per-patch: which image (0-based)
    patches_per_image: list[int]        # number of patches per image
    grid_size: int                      # e.g. 14
    method: str
    elapsed_ms: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
PATCH_SIZE = 16
IMG_SIZE   = 224
GRID       = IMG_SIZE // PATCH_SIZE   # 14


def image_from_b64(b64: str) -> Image.Image:
    raw = base64.b64decode(b64)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def extract_patch_embeddings(img_pil: Image.Image):
    """Return patch embeddings [N, D] and the preprocessed tensor image."""
    model, transform, mean, std = get_model()
    tensor = transform(img_pil).unsqueeze(0)   # [1, 3, 224, 224]

    with torch.no_grad():
        # timm ViT: forward_features returns [1, N+1, D]  (N=196, D=768)
        feats = model.forward_features(tensor)

    # Remove CLS token → [N, D]
    patch_embs = feats[0, 1:, :].numpy()   # [196, 768]

    # Convert preprocessed tensor back to PIL image (what ViT actually saw)
    img_arr = tensor[0].permute(1, 2, 0).numpy()  # [224, 224, 3]
    img_arr = (img_arr * std + mean).clip(0, 1)
    img_arr = (img_arr * 255).astype(np.uint8)
    preprocessed_pil = Image.fromarray(img_arr)

    return patch_embs, preprocessed_pil


def get_patch_colors_and_imgs(img_pil: Image.Image, grid: int, patch_px: int):
    """Return mean RGB color and base64 thumbnail for each patch."""
    img_resized = img_pil.resize((grid * patch_px, grid * patch_px), Image.LANCZOS)
    arr = np.array(img_resized)   # [H, W, 3]

    colors = []
    thumbs = []
    for row in range(grid):
        for col in range(grid):
            y0, y1 = row * patch_px, (row + 1) * patch_px
            x0, x1 = col * patch_px, (col + 1) * patch_px
            patch = arr[y0:y1, x0:x1]
            colors.append(patch.reshape(-1, 3).mean(axis=0).astype(int).tolist())

            # Encode small patch as base64 PNG
            patch_img = Image.fromarray(patch.astype(np.uint8))
            buf = io.BytesIO()
            patch_img.save(buf, format="PNG")
            thumbs.append(base64.b64encode(buf.getvalue()).decode())

    return colors, thumbs


def reduce_to_3d(embeddings: np.ndarray, method: str) -> np.ndarray:
    """Reduce [N, D] → [N, 3]."""
    if method == "pca":
        reducer = PCA(n_components=3, random_state=42)
        return reducer.fit_transform(embeddings)

    elif method == "umap":
        try:
            import umap
        except ImportError:
            raise HTTPException(status_code=500, detail="umap-learn not installed")
        reducer = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=42)
        return reducer.fit_transform(embeddings)

    elif method == "tsne":
        reducer = TSNE(n_components=3, perplexity=30, max_iter=1000, random_state=42)
        return reducer.fit_transform(embeddings)

    raise ValueError(f"Unknown method: {method}")


def normalize_points(pts: np.ndarray) -> np.ndarray:
    """Scale to roughly [-1, 1] for Three.js."""
    center = pts.mean(axis=0)
    pts = pts - center
    scale = np.abs(pts).max()
    if scale > 0:
        pts /= scale
    return pts


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.post("/embed", response_model=EmbedResponse)
async def embed(req: EmbedRequest):
    t0 = time.time()

    all_embs: list = []
    all_colors: list = []
    all_thumbs: list = []
    all_preprocessed_b64: list = []
    all_image_indices: list = []
    patches_per_image: list = []

    for img_idx, img_b64 in enumerate(req.images_b64):
        try:
            img = image_from_b64(img_b64)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image at index {img_idx}: {e}")

        embs, preprocessed_pil = extract_patch_embeddings(img)

        buf = io.BytesIO()
        preprocessed_pil.save(buf, format="PNG")
        all_preprocessed_b64.append(base64.b64encode(buf.getvalue()).decode())

        colors, thumbs = get_patch_colors_and_imgs(preprocessed_pil, GRID, PATCH_SIZE)

        n = embs.shape[0]
        all_embs.append(embs)
        all_colors.extend(colors)
        all_thumbs.extend(thumbs)
        all_image_indices.extend([img_idx] * n)
        patches_per_image.append(n)

    stacked = np.vstack(all_embs)
    pts3d = reduce_to_3d(stacked, req.method)
    pts3d = normalize_points(pts3d)

    elapsed = (time.time() - t0) * 1000

    return EmbedResponse(
        points_3d=pts3d.tolist(),
        patch_colors=all_colors,
        patch_images_b64=all_thumbs,
        preprocessed_images_b64=all_preprocessed_b64,
        image_indices=all_image_indices,
        patches_per_image=patches_per_image,
        grid_size=GRID,
        method=req.method,
        elapsed_ms=round(elapsed, 1),
    )


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------
app.mount("/static", StaticFiles(directory="../frontend"), name="static")

@app.get("/")
def index():
    return FileResponse("../frontend/index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)

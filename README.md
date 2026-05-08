# PatchViz — ViT Patch Embedding Visualizer

以互動式 3D 散佈圖探索 Vision Transformer（ViT）的 patch 嵌入空間。

![ViT Patch Embedding Visualizer](https://img.shields.io/badge/Python-3.10+-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green) ![Three.js](https://img.shields.io/badge/Three.js-r160+-orange)

---

## 功能特色

- **上傳多張圖片**，同時可視化所有圖片的 patch 嵌入，並以不同顏色區分來源
- **自動萃取** ViT-B/16 每張圖片的 196 個 patch（14×14 格）embedding（768 維）
- **三種降維方式**可切換：PCA、t-SNE、UMAP
- **互動式 3D 散佈圖**（Three.js）：滑鼠懸停即顯示對應的 patch 圖片，支援旋轉、縮放、平移
- **Patch 網格疊加**：在原始圖片上即時高亮被 hover 的 patch
- **顯示設定面板**：調整點大小、自動旋轉速度、座標軸顯示、背景色等

---

## 系統架構

```
PatchViz/
├── backend/
│   └── main.py        # FastAPI 後端：模型載入、embedding 萃取、降維、API
└── frontend/
    ├── index.html     # 頁面結構
    ├── app.js         # Three.js 3D 視覺化 + 互動邏輯
    └── style.css      # 樣式
```

**資料流：**

```
使用者上傳圖片
    → 前端 base64 編碼後 POST /embed
    → 後端 ViT-B/16 forward_features（移除 CLS token）
    → 降維至 3D（PCA / t-SNE / UMAP）
    → 回傳點座標、patch 顏色、patch 縮圖
    → 前端 Three.js 渲染 3D 散佈圖
```

---

## 環境需求

- Python 3.10+
- Node.js（僅開發用，前端以 ES Module 直接載入）

---

## 安裝與啟動

### 1. 安裝 Python 套件

```bash
pip install -r requirements.txt
# 選用：啟用 UMAP 降維
pip install umap-learn
```

### 2. 啟動後端

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 3. 開啟前端

直接在瀏覽器開啟 [http://localhost:8000](http://localhost:8000)，後端已靜態掛載 `frontend/` 目錄。

---

## API

### `POST /embed`

萃取並降維 patch 嵌入。

**Request Body**

| 欄位 | 型別 | 說明 |
|------|------|------|
| `images_b64` | `list[str]` | base64 編碼的圖片（PNG / JPEG） |
| `method` | `"pca" \| "tsne" \| "umap"` | 降維方法（預設 `pca`） |

**Response**

| 欄位 | 說明 |
|------|------|
| `points_3d` | 各 patch 的 3D 座標，已正規化至 [-1, 1] |
| `patch_colors` | 各 patch 的平均 RGB 顏色 |
| `patch_images_b64` | 各 patch 的縮圖（base64 PNG） |
| `preprocessed_images_b64` | ViT 實際接收到的前處理圖片 |
| `image_indices` | 各 patch 所屬圖片索引 |
| `patches_per_image` | 每張圖片的 patch 數 |
| `grid_size` | patch 網格大小（固定 14） |
| `elapsed_ms` | 處理耗時（毫秒） |

### `GET /health`

健康檢查，回傳 `{"status": "ok"}`。

---

## 使用方式

1. 拖曳或點擊上傳區域選取圖片（支援多選）
2. 選擇降維方法（PCA / t-SNE / UMAP）
3. 點擊 **Visualize Embeddings** 按鈕
4. 在 3D 空間中旋轉、縮放探索 patch 嵌入分佈
5. 滑鼠懸停於任一點，左側圖片上會同步高亮對應 patch

---

## 技術細節

- **模型**：`vit_base_patch16_224`（timm 預訓練，ImageNet），patch 大小 16×16，輸入解析度 224×224
- **嵌入**：`forward_features` 輸出去除 CLS token 後，每張圖得到 196 × 768 的特徵矩陣
- **降維**：所有圖片的 patch 嵌入一起降維，跨圖片比較更具意義
- **點顏色**：以該 patch 在前處理後圖片中的平均 RGB 作為顏色，方便識別語義區域

---

## License

MIT

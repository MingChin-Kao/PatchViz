"""Quick end-to-end test of the /embed API"""
import base64, json, urllib.request, time

IMG_PATH = "/home/mingchin/video_generation/embedding_visualization/image_001.jpg"

with open(IMG_PATH, "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

payload = json.dumps({"image_b64": b64, "method": "pca"}).encode()
req = urllib.request.Request(
    "http://localhost:8000/embed",
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST",
)

t0 = time.time()
print("Sending request (ViT model downloads on first call, may take a minute)...")
with urllib.request.urlopen(req, timeout=300) as r:
    data = json.loads(r.read())
elapsed = time.time() - t0

print(f"✓ {len(data['points_3d'])} patches")
print(f"✓ Backend time: {data['elapsed_ms']} ms, total: {elapsed:.1f}s")
print(f"✓ First 3D point: {[round(v,4) for v in data['points_3d'][0]]}")
print(f"✓ Grid size: {data['grid_size']}")
print("All good!")

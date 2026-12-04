import importlib.util
import os
from ultralytics import YOLO

# 1. Pick best.onnx if onnxruntime is installed; otherwise use your custom best.pt
has_onnxruntime = importlib.util.find_spec("onnxruntime") is not None

if has_onnxruntime and os.path.exists("engine_fire_smoke/best.onnx"):
  model_path = "engine_fire_smoke/best.onnx"
elif os.path.exists("engine_fire_smoke/best.pt"):
  model_path = "engine_fire_smoke/best.pt"
else:
  model_path = "yolo11n.pt"

print(f"Loading model: {model_path} on CPU...")
model = YOLO(model_path, task="detect")

# 2. Point to your 10 downloaded fire/smoke test images
test_source = "data/test_images"

results = model.predict(
    source=test_source,
    imgsz=416,
    conf=0.35,
    device="cpu",
    save=True,
    project="engine_fire_smoke/runs/detect",
    name="day4_fire_test",
    exist_ok=True,
)

# 3. Print pure inference latency and detections for every image
for res in results:
  img_name = os.path.basename(res.path)
  speed = res.speed
  total_ms = speed["preprocess"] + speed["inference"] + speed["postprocess"]
  print(
      f"\n[{img_name}] Inference: {speed['inference']:.1f} ms | Total:"
      f" {total_ms:.1f} ms ({1000/total_ms:.1f} FPS)"
  )

  if len(res.boxes) == 0:
    print("  -> No fire or smoke detected.")
  else:
    for box in res.boxes:
      cls_id = int(box.cls[0])
      label = model.names[cls_id]
      conf = float(box.conf[0])
      coords = [round(x, 1) for x in box.xyxy[0].tolist()]
      print(f"  -> Detected: {label} | Confidence: {conf:.2f} | BBox: {coords}")
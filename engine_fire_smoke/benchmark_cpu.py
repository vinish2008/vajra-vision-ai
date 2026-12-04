import importlib.util
import json
import os
from detector import FireSmokeDetector


def evaluate_config(weights_path, image_paths, imgsz):
  detector = FireSmokeDetector(weights_path=weights_path, conf_thresh=0.40)
  detector.predict_image(image_paths[0], imgsz=imgsz)  # Warm-up

  inf_times, total_times, total_detections = [], [], 0
  for img_path in image_paths:
    res = detector.predict_image(img_path, imgsz=imgsz)
    inf_times.append(res["inference_ms"])
    total_times.append(res["total_ms"])
    total_detections += res["detection_count"]

  avg_inf = round(sum(inf_times) / len(inf_times), 2)
  avg_total = round(sum(total_times) / len(total_times), 2)
  fps = round(1000.0 / avg_total, 1) if avg_total > 0 else 0.0

  return {
      "weights": os.path.basename(weights_path),
      "imgsz": imgsz,
      "images_tested": len(image_paths),
      "avg_inference_ms": avg_inf,
      "avg_total_ms": avg_total,
      "estimated_fps": fps,
      "total_detections": total_detections,
  }


if __name__ == "__main__":
  test_dir = "data/test_images"
  images = [
      os.path.join(test_dir, f)
      for f in sorted(os.listdir(test_dir))
      if f.lower().endswith((".jpg", ".jpeg", ".png"))
  ]

  has_ort = importlib.util.find_spec("onnxruntime") is not None
  runs = [
      ("engine_fire_smoke/best.pt", 320),
      ("engine_fire_smoke/best.pt", 416),
      ("engine_fire_smoke/best.pt", 640),
  ]
  if has_ort and os.path.exists("engine_fire_smoke/best.onnx"):
    runs.append(("engine_fire_smoke/best.onnx", 416))

  summary = []
  for w_path, size in runs:
    print(f"Benchmarking {os.path.basename(w_path)} at imgsz={size}...")
    metrics = evaluate_config(w_path, images, imgsz=size)
    summary.append(metrics)
    print(
        f"  -> Avg Inference: {metrics['avg_inference_ms']} ms | "
        f"Total: {metrics['avg_total_ms']} ms ({metrics['estimated_fps']} FPS) | "
        f"Detections: {metrics['total_detections']}"
    )

  os.makedirs("engine_fire_smoke/outputs", exist_ok=True)
  report_path = "engine_fire_smoke/outputs/day7_benchmark_report.json"
  with open(report_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

  print(f"\nSaved benchmark report to: {report_path}")
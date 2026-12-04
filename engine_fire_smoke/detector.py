import json
import os
from datetime import datetime, timezone
from ultralytics import YOLO


class FireSmokeDetector:
    def __init__(self, weights_path="engine_fire_smoke/best.pt", conf_thresh=0.40):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model weights not found at: {weights_path}")
        self.weights_path = weights_path
        self.conf_thresh = conf_thresh
        self.model = YOLO(self.weights_path, task="detect")

    def predict_image(self, image_path, imgsz=416):
        results = self.model.predict(source=image_path, imgsz=imgsz, conf=self.conf_thresh, device="cpu", verbose=False)
        res = results[0]
        speed = res.speed
        total_ms = round(speed["preprocess"] + speed["inference"] + speed["postprocess"], 2)
        detections = []
        for box in res.boxes:
            cls_id = int(box.cls[0])
            label = self.model.names[cls_id]
            if label not in ("fire", "smoke"):
                continue
            detections.append({
                "class": label,
                "confidence": round(float(box.conf[0]), 4),
                "bbox_xyxy": [round(float(x), 1) for x in box.xyxy[0].tolist()],
            })
        return {
            "engine": "engine_1_fire_smoke",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source": os.path.basename(image_path),
            "inference_ms": round(speed["inference"], 2),
            "total_ms": total_ms,
            "detection_count": len(detections),
            "detections": detections,
        }


if __name__ == "__main__":
    detector = FireSmokeDetector(weights_path="engine_fire_smoke/best.pt", conf_thresh=0.40)
    test_dir = "data/test_images"
    batch_report = []
    for fname in sorted(os.listdir(test_dir)):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            output = detector.predict_image(os.path.join(test_dir, fname))
            batch_report.append(output)
    os.makedirs("engine_fire_smoke/outputs", exist_ok=True)
    report_path = "engine_fire_smoke/outputs/day5_sample_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(batch_report, f, indent=2)
    avg_ms = sum(item["inference_ms"] for item in batch_report) / len(batch_report)
    print(f"Processed {len(batch_report)} images - Avg CPU Inference: {avg_ms:.2f} ms")
    print(f"Saved structured JSON report to: {report_path}")

import json
import os
from datetime import datetime, timezone
from detector import FireSmokeDetector


class VajraHazardFusion:
    """Combines Engine 1 YOLOv11n visual detections with offline IoT sensor telemetry."""

    def __init__(self, weights_path="engine_fire_smoke/best.pt", conf_thresh=0.40):
        self.detector = FireSmokeDetector(weights_path=weights_path, conf_thresh=conf_thresh)

    def fuse(self, image_path, telemetry, imgsz=416):
        vision = self.detector.predict_image(image_path, imgsz=imgsz)

        # Extract visual signals
        classes_seen = {d["class"] for d in vision["detections"]}
        max_vis_conf = max((d["confidence"] for d in vision["detections"]), default=0.0)
        vis_fire = "fire" in classes_seen
        vis_smoke = "smoke" in classes_seen

        # Extract ESP32 / LoRa telemetry signals (with safe defaults)
        flame_detected = bool(telemetry.get("flame_detected", False))
        mq2_ppm = float(telemetry.get("mq2_ppm", 0.0))
        temp_c = float(telemetry.get("temp_c", 28.0))

        # Fusion decision-support logic
        if (vis_fire and (flame_detected or temp_c >= 50.0)) or (vis_smoke and mq2_ppm >= 300.0):
            alert_level = "CRITICAL_MULTI_MODAL"
            rationale = "Corroborated by both visual detection and physical sensor threshold."
        elif vis_fire or vis_smoke:
            alert_level = "ELEVATED_VISUAL_ONLY"
            rationale = "Visual hazard detected; physical sensors below critical threshold."
        elif flame_detected or mq2_ppm >= 300.0 or temp_c >= 55.0:
            alert_level = "ELEVATED_SENSOR_ONLY"
            rationale = "Physical sensor anomaly detected; no visual fire/smoke in frame."
        else:
            alert_level = "NORMAL_MONITORING"
            rationale = "No visual or sensor hazard indicators above threshold."

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "node_id": telemetry.get("node_id", "VAJRA-NODE-01"),
            "location": telemetry.get("location", {"lat": 13.0827, "lon": 80.2707, "simulated": True}),
            "alert_level": alert_level,
            "rationale": rationale,
            "vision_summary": {
                "fire_detected": vis_fire,
                "smoke_detected": vis_smoke,
                "max_confidence": round(max_vis_conf, 3),
                "inference_ms": vision["inference_ms"],
            },
            "sensor_telemetry": {
                "flame_detected": flame_detected,
                "mq2_ppm": mq2_ppm,
                "temp_c": temp_c,
            },
            "advisory_note": (
                "Decision-support output only. Requires human responder verification; "
                "does not certify structural safety or absence of survivors."
            ),
        }


if __name__ == "__main__":
    test_dir = "data/test_images"
    sample_img = os.path.join(test_dir, sorted(os.listdir(test_dir))[0])

    # Simulated offline LoRa packet from ESP32 node
    sample_packet = {
        "node_id": "VAJRA-ESP32-04",
        "location": {"lat": 13.0499, "lon": 80.2824, "simulated": True},
        "flame_detected": True,
        "mq2_ppm": 420.5,
        "temp_c": 58.2,
    }

    fusion_engine = VajraHazardFusion()
    fused_report = fusion_engine.fuse(sample_img, sample_packet)

    os.makedirs("engine_fire_smoke/outputs", exist_ok=True)
    out_path = "engine_fire_smoke/outputs/day11_fusion_sample.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fused_report, f, indent=2)

    print(json.dumps(fused_report, indent=2))
    print(f"\nSaved Day 11 fusion report to: {out_path}")

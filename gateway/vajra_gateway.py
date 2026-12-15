import json
import os
import sys
from datetime import datetime, timezone
import httpx

sys.path.insert(0, os.path.abspath("engine_fire_smoke"))
from fusion_bridge import VajraHazardFusion


class VajraUnifiedGateway:
    """Interconnects Intern 1 (Engine 1: Fire/Smoke + IoT) & Intern 2 (Engine 2: Human/Survivor)."""

    def __init__(
        self,
        engine1_url="http://127.0.0.1:8001/predict",
        engine2_url="http://127.0.0.1:8002/predict",
        timeout_sec=3.0,
    ):
        self.engine1_url = engine1_url
        self.engine2_url = engine2_url
        self.timeout_sec = timeout_sec
        self.local_fusion = VajraHazardFusion()

    def _query_engine2(self, image_path):
        """Calls Intern 2's FastAPI service; returns structured offline fallback if offline."""
        try:
            with open(image_path, "rb") as f:
                resp = httpx.post(
                    self.engine2_url,
                    files={"file": (os.path.basename(image_path), f, "image/jpeg")},
                    timeout=self.timeout_sec,
                )
            if resp.status_code == 200:
                data = resp.json()
                data["connection_mode"] = "LIVE_HTTP_INTERCONNECT"
                return data
        except Exception:
            pass

        # Safe fallback when Intern 2 service is not started yet
        return {
            "engine": "engine_2_human_survivor",
            "connection_mode": "OFFLINE_STUB_READY",
            "detections": [],
            "survivor_alert": False,
            "advisory_note": (
                "Engine 2 offline stub active. Zero visual detections NEVER confirms absence of survivors."
            ),
        }

    def process_incident(self, image_path, telemetry, imgsz=416):
        # 1. Intern 1: Fire/Smoke Vision + ESP32 Sensor Fusion
        e1_fused = self.local_fusion.fuse(image_path, telemetry, imgsz=imgsz)

        # 2. Intern 2: Human/Survivor Detection (Live HTTP or Stub)
        e2_result = self._query_engine2(image_path)
        human_dets = e2_result.get("detections", [])
        humans_visible = len(human_dets) > 0

        # 3. Joint Triage Priority Logic
        hazard_level = e1_fused["alert_level"]
        if hazard_level == "CRITICAL_MULTI_MODAL" and humans_visible:
            dispatch_priority = "P1_IMMEDIATE_RESCUE_AND_SUPPRESSION"
        elif hazard_level == "CRITICAL_MULTI_MODAL" or humans_visible:
            dispatch_priority = "P2_HIGH_PRIORITY_RESPONSE"
        elif "ELEVATED" in hazard_level:
            dispatch_priority = "P3_VERIFY_AND_MONITOR"
        else:
            dispatch_priority = "P4_ROUTINE_PATROL"

        return {
            "gateway_version": "vajra-gateway-v1.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "node_id": e1_fused["node_id"],
            "location": e1_fused["location"],
            "dispatch_priority": dispatch_priority,
            "intern_1_fire_smoke_fusion": {
                "alert_level": hazard_level,
                "rationale": e1_fused["rationale"],
                "vision_summary": e1_fused["vision_summary"],
                "sensor_telemetry": e1_fused["sensor_telemetry"],
            },
            "intern_2_human_detection": {
                "connection_mode": e2_result.get("connection_mode", "UNKNOWN"),
                "persons_detected_count": len(human_dets),
                "detections": human_dets,
            },
            "safety_boundary": (
                "Decision-support output only. Requires human responder verification; "
                "zero visual detections does NOT certify absence of trapped survivors or structural safety."
            ),
        }


if __name__ == "__main__":
    test_dir = "data/test_images"
    sample_img = os.path.join(test_dir, sorted(os.listdir(test_dir))[0])

    sample_telemetry = {
        "node_id": "VAJRA-ESP32-04",
        "location": {"lat": 13.0499, "lon": 80.2824, "simulated": True},
        "flame_detected": True,
        "mq2_ppm": 465.0,
        "temp_c": 61.0,
    }

    gateway = VajraUnifiedGateway()
    incident = gateway.process_incident(sample_img, sample_telemetry, imgsz=416)

    os.makedirs("gateway/outputs", exist_ok=True)
    out_path = "gateway/outputs/day14_unified_incident.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(incident, f, indent=2)

    print(json.dumps(incident, indent=2))
    print(f"\nSaved Day 14 unified incident packet to: {out_path}")

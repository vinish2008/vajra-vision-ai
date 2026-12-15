import argparse
import json
import os
import time
from datetime import datetime, timezone
from vajra_gateway import VajraUnifiedGateway
from gateway_api import _append_incident


SCENARIO_PACKETS = [
    {
        "node_id": "VAJRA-ESP32-01",
        "location": {"lat": 13.0827, "lon": 80.2707, "simulated": True},
        "flame_detected": False,
        "mq2_ppm": 92.0,
        "temp_c": 30.8,
    },
    {
        "node_id": "VAJRA-ESP32-02",
        "location": {"lat": 13.0604, "lon": 80.2496, "simulated": True},
        "flame_detected": False,
        "mq2_ppm": 360.0,
        "temp_c": 41.2,
    },
    {
        "node_id": "VAJRA-ESP32-04",
        "location": {"lat": 13.0499, "lon": 80.2824, "simulated": True},
        "flame_detected": True,
        "mq2_ppm": 495.5,
        "temp_c": 64.0,
    },
]


def run_e2e(engine2_url="http://127.0.0.1:8002/predict", imgsz=416):
    test_dir = "data/test_images"
    images = [os.path.join(test_dir, f) for f in sorted(os.listdir(test_dir))]
    if not images:
        raise FileNotFoundError("No test images found in data/test_images")

    gateway = VajraUnifiedGateway(engine2_url=engine2_url)
    results = []
    t_start = time.perf_counter()

    for idx, packet in enumerate(SCENARIO_PACKETS):
        img_path = images[idx % len(images)]
        step_t0 = time.perf_counter()
        incident = gateway.process_incident(img_path, packet, imgsz=imgsz)
        latency_ms = round((time.perf_counter() - step_t0) * 1000.0, 2)

        incident["source_image"] = os.path.basename(img_path)
        incident["gateway_roundtrip_ms"] = latency_ms
        _append_incident(incident)
        results.append(incident)

        print(
            f"[Node {packet['node_id']}] Priority={incident['dispatch_priority']} | "
            f"E1={incident['intern_1_fire_smoke_fusion']['alert_level']} | "
            f"E2={incident['intern_2_human_detection']['connection_mode']} | "
            f"Latency={latency_ms} ms"
        )

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_packets": len(results),
        "total_pipeline_ms": total_ms,
        "avg_packet_ms": round(total_ms / len(results), 2),
        "engine2_endpoint": engine2_url,
        "incidents": results,
    }

    os.makedirs("gateway/outputs", exist_ok=True)
    report_path = "gateway/outputs/day17_e2e_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nCompleted {len(results)} E2E packets in {total_ms} ms (avg {report['avg_packet_ms']} ms/packet).")
    print(f"Saved Day 17 E2E report to: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VAJRA Phase 3 End-to-End Multi-Node Runner")
    parser.add_argument("--engine2-url", default="http://127.0.0.1:8002/predict", help="Intern 2 Engine URL")
    parser.add_argument("--imgsz", type=int, default=416, help="YOLOv11n inference image size")
    args = parser.parse_args()
    run_e2e(engine2_url=args.engine2_url, imgsz=args.imgsz)

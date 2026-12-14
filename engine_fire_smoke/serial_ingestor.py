import json
import os
import time
from fusion_bridge import VajraHazardFusion


def parse_lora_line(raw_line):
    """Parses JSON or CSV telemetry from ESP32 LoRa receiver."""
    line = raw_line.strip()
    if not line:
        return None
    if line.startswith("{"):
        return json.loads(line)
    parts = [p.strip() for p in line.split(",")]
    return {
        "node_id": parts[0],
        "flame_detected": bool(int(parts[1])),
        "mq2_ppm": float(parts[2]),
        "temp_c": float(parts[3]),
        "location": {
            "lat": float(parts[4]),
            "lon": float(parts[5]),
            "simulated": True,
        },
    }


def run_offline_replay():
    fusion = VajraHazardFusion()
    test_dir = "data/test_images"
    images = [os.path.join(test_dir, f) for f in sorted(os.listdir(test_dir))[:3]]

    simulated_serial_stream = [
        '{"node_id": "VAJRA-ESP32-01", "flame_detected": false, "mq2_ppm": 95.0, "temp_c": 31.4, "location": {"lat": 13.0827, "lon": 80.2707, "simulated": true}}',
        "VAJRA-ESP32-02,0,345.0,39.8,13.0604,80.2496",
        '{"node_id": "VAJRA-ESP32-04", "flame_detected": true, "mq2_ppm": 485.2, "temp_c": 62.5, "location": {"lat": 13.0499, "lon": 80.2824, "simulated": true}}',
    ]

    alerts = []
    for idx, (raw_pkt, img_path) in enumerate(zip(simulated_serial_stream, images), start=1):
        packet = parse_lora_line(raw_pkt)
        result = fusion.fuse(img_path, packet, imgsz=416)
        alerts.append(result)
        print(f"[Packet {idx}] Node: {result['node_id']} -> {result['alert_level']} ({result['rationale']})")
        time.sleep(0.2)

    os.makedirs("engine_fire_smoke/outputs", exist_ok=True)
    log_path = "engine_fire_smoke/outputs/day12_serial_fusion_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(alerts, f, indent=2)
    print(f"\nSaved Day 12 serial fusion log to: {log_path}")


if __name__ == "__main__":
    run_offline_replay()

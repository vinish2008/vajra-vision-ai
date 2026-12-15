import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone
from vajra_gateway import VajraUnifiedGateway


NODE_PROFILES = [
    {"node_id": "VAJRA-ESP32-01", "flame_detected": False, "mq2_ppm": 88.0, "temp_c": 30.2},
    {"node_id": "VAJRA-ESP32-02", "flame_detected": False, "mq2_ppm": 355.0, "temp_c": 42.0},
    {"node_id": "VAJRA-ESP32-03", "flame_detected": True, "mq2_ppm": 210.0, "temp_c": 52.5},
    {"node_id": "VAJRA-ESP32-04", "flame_detected": True, "mq2_ppm": 510.0, "temp_c": 66.8},
]


def percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return round(sorted_vals[f], 2)
    return round(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f), 2)


def run_stress_test(iterations=20, imgsz=416, engine2_url="http://127.0.0.1:8002/predict"):
    test_dir = "data/test_images"
    images = [os.path.join(test_dir, f) for f in sorted(os.listdir(test_dir))]
    if not images:
        raise FileNotFoundError("No test images found in data/test_images")

    gateway = VajraUnifiedGateway(engine2_url=engine2_url)
    latencies_ms = []
    priority_counts = {}
    e2_modes = set()

    print(f"Running VAJRA Gateway CPU stress test ({iterations} packets @ imgsz={imgsz})...")
    wall_start = time.perf_counter()

    for i in range(iterations):
        img_path = images[i % len(images)]
        base = NODE_PROFILES[i % len(NODE_PROFILES)]
        telemetry = {
            **base,
            "location": {"lat": 13.05 + (i * 0.001), "lon": 80.27 + (i * 0.001), "simulated": True},
        }

        t0 = time.perf_counter()
        incident = gateway.process_incident(img_path, telemetry, imgsz=imgsz)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        prio = incident["dispatch_priority"]
        priority_counts[prio] = priority_counts.get(prio, 0) + 1
        e2_modes.add(incident["intern_2_human_detection"]["connection_mode"])

    wall_total_sec = time.perf_counter() - wall_start
    steady_ms = latencies_ms[1:] if len(latencies_ms) > 1 else latencies_ms
    sorted_steady = sorted(steady_ms)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "iterations": iterations,
        "imgsz": imgsz,
        "cold_start_packet_ms": round(latencies_ms[0], 2),
        "steady_state_min_ms": round(min(sorted_steady), 2),
        "steady_state_avg_ms": round(statistics.mean(sorted_steady), 2),
        "steady_state_p95_ms": percentile(sorted_steady, 95),
        "steady_state_max_ms": round(max(sorted_steady), 2),
        "effective_throughput_fps": round(iterations / wall_total_sec, 2),
        "priority_breakdown": priority_counts,
        "engine2_modes_observed": sorted(e2_modes),
    }

    os.makedirs("gateway/outputs", exist_ok=True)
    out_path = "gateway/outputs/day18_stress_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nSaved Day 18 stress benchmark report to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VAJRA Gateway CPU Stress & Latency Profiler")
    parser.add_argument("--iterations", type=int, default=20, help="Number of burst packets")
    parser.add_argument("--imgsz", type=int, default=416, help="Inference image size")
    parser.add_argument("--engine2-url", default="http://127.0.0.1:8002/predict", help="Intern 2 URL")
    args = parser.parse_args()
    run_stress_test(iterations=args.iterations, imgsz=args.imgsz, engine2_url=args.engine2_url)

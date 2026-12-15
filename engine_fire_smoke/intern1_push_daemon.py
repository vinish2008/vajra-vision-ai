import argparse
import json
import os
import time
import httpx
from fusion_bridge import VajraHazardFusion


def run_daemon(server_url, watch_dir, node_id, sector, api_key, poll_sec=2.0):
    os.makedirs(watch_dir, exist_ok=True)
    fusion = VajraHazardFusion()
    seen_files = set()
    target_endpoint = f"{server_url.rstrip('/')}/incident"
    headers = {"X-API-Key": api_key} if api_key else {}

    print(f"[{node_id} | {sector}] Watching '{watch_dir}' -> Pushing to {target_endpoint}")
    while True:
        for fname in sorted(os.listdir(watch_dir)):
            if fname in seen_files or not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            fpath = os.path.join(watch_dir, fname)
            seen_files.add(fname)

            # Check for matching sidecar telemetry JSON (e.g., frame1.json), else use default
            sidecar_json = os.path.splitext(fpath)[0] + ".json"
            if os.path.exists(sidecar_json):
                with open(sidecar_json, "r", encoding="utf-8") as jf:
                    telemetry = json.load(jf)
            else:
                telemetry = {
                    "node_id": node_id,
                    "sector": sector,
                    "flame_detected": False,
                    "mq2_ppm": 110.0,
                    "temp_c": 31.0,
                    "location": {"lat": 13.0827, "lon": 80.2707, "simulated": True},
                }

            fused = fusion.fuse(fpath, telemetry, imgsz=416)
            fused["sector"] = sector

            try:
                with open(fpath, "rb") as img_f:
                    resp = httpx.post(
                        target_endpoint,
                        headers=headers,
                        data={
                            "node_id": node_id,
                            "sector": sector,
                            "flame_detected": str(telemetry.get("flame_detected", False)).lower(),
                            "mq2_ppm": str(telemetry.get("mq2_ppm", 0.0)),
                            "temp_c": str(telemetry.get("temp_c", 28.0)),
                            "fusion_payload": json.dumps(fused),
                        },
                        files={"file": (fname, img_f, "image/jpeg")},
                        timeout=5.0,
                    )
                print(f"[SENT] {fname} -> HTTP {resp.status_code} | Alert={fused['alert_level']}")
            except Exception as exc:
                print(f"[ERROR] Failed pushing {fname} to {target_endpoint}: {exc}")

        time.sleep(poll_sec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VAJRA Intern 1 Outbound Watch-Folder Daemon")
    parser.add_argument("--server", required=True, help="Co-intern Gateway URL, e.g. http://192.168.1.15:8000")
    parser.add_argument("--watch-dir", default="engine_fire_smoke/watch_outbox", help="Folder to watch for frames")
    parser.add_argument("--node-id", default="INTERN1-NODE-01", help="Node identifier")
    parser.add_argument("--sector", default="SECTOR-NORTH", help="Deployment sector")
    parser.add_argument("--api-key", default="", help="Shared VAJRA API key")
    args = parser.parse_args()
    run_daemon(args.server, args.watch_dir, args.node_id, args.sector, args.api_key)

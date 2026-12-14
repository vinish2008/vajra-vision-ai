import argparse
import json
import os
from serial_ingestor import parse_lora_line, run_offline_replay
from fusion_bridge import VajraHazardFusion

try:
    import serial
except ImportError:
    serial = None


def listen_serial_port(port="COM3", baudrate=115200, max_packets=5):
    if serial is None:
        print("pyserial not installed. Falling back to offline replay...")
        run_offline_replay()
        return

    fusion = VajraHazardFusion()
    test_dir = "data/test_images"
    sample_img = os.path.join(test_dir, sorted(os.listdir(test_dir))[0])

    try:
        with serial.Serial(port, baudrate, timeout=2.0) as ser:
            print(f"Listening on {port} @ {baudrate} baud (max {max_packets} packets)...")
            alerts = []
            while len(alerts) < max_packets:
                raw = ser.readline().decode("utf-8", errors="ignore").strip()
                packet = parse_lora_line(raw)
                if not packet:
                    continue
                result = fusion.fuse(sample_img, packet, imgsz=416)
                alerts.append(result)
                print(f"[{result['node_id']}] {result['alert_level']} | {result['rationale']}")

            os.makedirs("engine_fire_smoke/outputs", exist_ok=True)
            out_path = "engine_fire_smoke/outputs/day13_live_serial_log.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(alerts, f, indent=2)
            print(f"Saved live serial log to {out_path}")

    except Exception as exc:
        print(f"Serial port {port} unavailable ({exc}). Running offline simulation fallback...")
        run_offline_replay()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VAJRA Engine 1 Live ESP32/LoRa Serial Runner")
    parser.add_argument("--port", default="COM3", help="USB Serial COM port (e.g., COM3)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--packets", type=int, default=5, help="Number of packets to capture")
    args = parser.parse_args()
    listen_serial_port(port=args.port, baudrate=args.baud, max_packets=args.packets)

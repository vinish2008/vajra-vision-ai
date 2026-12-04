# VAJRA Vision AI — Engine 1 (Fire & Smoke Detection)

CPU-optimized YOLOv11n fire and smoke detection module for the **VAJRA-IoT** disaster management platform.

## Decision-Support Boundary
Engine 1 provides visual hazard alerts (ire, smoke) strictly as **decision-support telemetry** for first responders. It does not certify structural safety or confirm the absence of survivors.

## Project Structure
- engine_fire_smoke/detector.py — Core FireSmokeDetector class (est.pt, conf=0.40, imgsz=416)
- engine_fire_smoke/stream_detector.py — Real-time video/webcam monitor with 3-frame temporal debouncing
- engine_fire_smoke/benchmark_cpu.py — CPU resolution benchmark (320 vs 416 vs 640)
- engine_fire_smoke/api.py — FastAPI microservice (/health, /predict)
- 	ests/test_engine1.py — Automated pytest verification suite

## CPU Benchmark Summary (10 Test Images)
| Input Resolution (imgsz) | Avg Inference | Avg Total | Estimated FPS |
| :--- | :---: | :---: | :---: |
| 320 | 16.62 ms | 17.96 ms | 55.7 FPS |
| 416 (Default) | 24.43 ms | 26.23 ms | 38.1 FPS |
| 640 | 42.63 ms | 45.12 ms | 22.2 FPS |

## Quick Start
`ash
pip install -r requirements.txt
python -m pytest -v
python -m uvicorn api:app --app-dir engine_fire_smoke --host 127.0.0.1 --port 8000
`

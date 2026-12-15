# VAJRA-IoT & VAJRA Vision AI — Unified Disaster Decision-Support System

20-day internship deliverable combining **Intern 1 (Engine 1: YOLOv11n Fire & Smoke Detection + ESP32/LoRa Sensor Fusion)** with **Intern 2 (Engine 2: Human/Survivor Detection)** inside a **Unified VAJRA Vision Gateway** and offline tactical command console.

## 20-Day Milestone Plan
- **Days 1-10:** Engine 1 core detector, camera stream monitor, CPU benchmark, FastAPI microservice & pytest suite.
- **Days 11-13:** Multi-modal Vision + ESP32/LoRa+sensor fusion, offline replay ingestor & USB-Serial listener.
- **Days 14-17:** Unified VAJRA Gateway interconnecting Intern 1 + Intern 2, Gateway FASTAPI service, offline command dashboard & E2E runner.
- **Days 18-20:** CPU stress benchmark, false-positive & P1 triage regression tests, complete README.md & one-click demo launcher.

## Quick Start
```powershell
python -m pip install -r requirements.txt
python -m pytest -v
python gateway/run_e2e_pipeline.py
python -m uvicorn gateway_api:app --app-dir gateway --host 127.0.0.1 --port 8000
```

## Safety Boundary
Decision-support output only. Zero visual detections NEVER certifies structural safety or absence of trapped survivors.

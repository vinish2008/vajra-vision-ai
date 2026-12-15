import json
import os
import shutil
import tempfile
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from vajra_gateway import VajraUnifiedGateway

app = FastAPI(
    title="VAJRA Unified Vision Gateway API",
    description="Interconnects Intern 1 (Fire/Smoke + ESP32 IoT) and Intern 2 (Human/Survivor Detection).",
    version="1.0.0",
)

gateway = VajraUnifiedGateway()
FEED_PATH = "gateway/outputs/incidents_feed.json"


def _append_incident(record):
    os.makedirs(os.path.dirname(FEED_PATH), exist_ok=True)
    history = []
    if os.path.exists(FEED_PATH):
        try:
            with open(FEED_PATH, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = []
    history.insert(0, record)
    history = history[:50]
    with open(FEED_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse("gateway/dashboard.html")


@app.get("/health")
def health():
    return {
        "status": "online",
        "service": "vajra_unified_gateway",
        "engine1_target": gateway.engine1_url,
        "engine2_target": gateway.engine2_url,
    }


@app.post("/incident")
async def create_incident(
    file: UploadFile = File(...),
    node_id: str = Form("VAJRA-ESP32-01"),
    flame_detected: bool = Form(False),
    mq2_ppm: float = Form(100.0),
    temp_c: float = Form(30.0),
    lat: float = Form(13.0827),
    lon: float = Form(80.2707),
    imgsz: int = Form(416),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    suffix = os.path.splitext(file.filename or "frame.jpg")[1] or ".jpg"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        telemetry = {
            "node_id": node_id,
            "flame_detected": flame_detected,
            "mq2_ppm": mq2_ppm,
            "temp_c": temp_c,
            "location": {"lat": lat, "lon": lon, "simulated": True},
        }
        incident = gateway.process_incident(tmp_path, telemetry, imgsz=imgsz)
        incident["source_image"] = file.filename
        _append_incident(incident)
        return incident
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/incidents")
def list_incidents(limit: int = 10):
    if not os.path.exists(FEED_PATH):
        return {"count": 0, "incidents": []}
    with open(FEED_PATH, "r", encoding="utf-8") as f:
        history = json.load(f)
    return {"count": len(history[:limit]), "incidents": history[:limit]}

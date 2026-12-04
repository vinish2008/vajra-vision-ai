import os
import shutil
import tempfile
from fastapi import FastAPI, File, HTTPException, UploadFile
from detector import FireSmokeDetector

app = FastAPI(
    title="VAJRA Engine 1 - Fire & Smoke Detection API",
    version="1.0.0",
)

# Load YOLOv11n once at startup for fast CPU inference
detector = FireSmokeDetector(
    weights_path="engine_fire_smoke/best.pt", conf_thresh=0.40
)


@app.get("/health")
def health_check():
  return {
      "status": "online",
      "engine": "engine_1_fire_smoke",
      "device": "cpu",
      "default_imgsz": 416,
  }


@app.post("/predict")
def predict_fire_smoke(file: UploadFile = File(...), imgsz: int = 416):
  if not file.filename.lower().endswith((".jpg", ".jpeg", ".png")):
    raise HTTPException(
        status_code=400, detail="Only .jpg, .jpeg, or .png images are supported."
    )

  suffix = os.path.splitext(file.filename)[1]
  with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
    shutil.copyfileobj(file.file, tmp)
    tmp_path = tmp.name

  try:
    result = detector.predict_image(tmp_path, imgsz=imgsz)
    result["source"] = file.filename
    result["advisory_note"] = (
        "Decision-support output only. Does not certify area safety or absence"
        " of survivors."
    )
    return result
  finally:
    if os.path.exists(tmp_path):
      os.remove(tmp_path)
import os
import sys
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath("engine_fire_smoke"))

from api import app
from detector import FireSmokeDetector

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert data["engine"] == "engine_1_fire_smoke"
    assert data["default_imgsz"] == 416


def test_detector_schema_and_classes():
    detector = FireSmokeDetector(
        weights_path="engine_fire_smoke/best.pt", conf_thresh=0.40
    )
    test_images = sorted(os.listdir("data/test_images"))
    sample_path = os.path.join("data/test_images", test_images[0])

    result = detector.predict_image(sample_path, imgsz=416)
    assert result["engine"] == "engine_1_fire_smoke"
    assert isinstance(result["inference_ms"], float)
    assert isinstance(result["detections"], list)
    for det in result["detections"]:
        assert det["class"] in ("fire", "smoke")
        assert 0.0 <= det["confidence"] <= 1.0
        assert len(det["bbox_xyxy"]) == 4


def test_predict_api_valid_image():
    test_images = sorted(os.listdir("data/test_images"))
    sample_path = os.path.join("data/test_images", test_images[0])

    with open(sample_path, "rb") as img_file:
        response = client.post(
            "/predict?imgsz=416",
            files={"file": (test_images[0], img_file, "image/jpeg")},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["source"] == test_images[0]
    assert "Decision-support output only" in body["advisory_note"]


def test_predict_api_rejects_non_image():
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400

import os
import sys
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath("gateway"))
from gateway_api import app

client = TestClient(app)


def test_gateway_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "online"
    assert body["service"] == "vajra_unified_gateway"


def test_gateway_incident_submission_and_feed():
    test_images = sorted(os.listdir("data/test_images"))
    sample_path = os.path.join("data/test_images", test_images[0])

    with open(sample_path, "rb") as img:
        resp = client.post(
            "/incident",
            data={
                "node_id": "VAJRA-TEST-09",
                "flame_detected": "true",
                "mq2_ppm": "450.0",
                "temp_c": "60.5",
                "lat": "13.0500",
                "lon": "80.2800",
                "imgsz": "416",
            },
            files={"file": (test_images[0], img, "image/jpeg")},
        )

    assert resp.status_code == 200
    incident = resp.json()
    assert incident["node_id"] == "VAJRA-TEST-09"
    assert incident["dispatch_priority"].startswith("P")
    assert "zero visual detections does NOT certify absence" in incident["safety_boundary"]

    feed_resp = client.get("/incidents?limit=5")
    assert feed_resp.status_code == 200
    assert feed_resp.json()["count"] >= 1


def test_gateway_dashboard_html():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "VAJRA-IoT Unified Vision Gateway" in resp.text

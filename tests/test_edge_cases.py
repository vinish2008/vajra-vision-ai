import os
import sys
from unittest.mock import patch
import pytest

sys.path.insert(0, os.path.abspath("engine_fire_smoke"))
sys.path.insert(0, os.path.abspath("gateway"))

from fusion_bridge import VajraHazardFusion
from serial_ingestor import parse_lora_line
from vajra_gateway import VajraUnifiedGateway


def _sample_image():
    test_dir = "data/test_images"
    return os.path.join(test_dir, sorted(os.listdir(test_dir))[0])


def test_fusion_missing_telemetry_keys_uses_safe_defaults():
    """Malformed or partial LoRa packets must not crash fusion."""
    fusion = VajraHazardFusion()
    result = fusion.fuse(_sample_image(), telemetry={"node_id": "VAJRA-PARTIAL-01"}, imgsz=416)
    assert result["node_id"] == "VAJRA-PARTIAL-01"
    assert result["sensor_telemetry"]["flame_detected"] is False
    assert result["sensor_telemetry"]["mq2_ppm"] == 0.0
    assert result["sensor_telemetry"]["temp_c"] == 28.0
    assert "Requires human responder verification" in result["advisory_note"]


def test_fusion_false_positive_sunlight_guard():
    """Visual fire detection without physical heat/flame/smoke stays ELEVATED, not CRITICAL."""
    fusion = VajraHazardFusion()
    fake_vision = {
        "detections": [{"class": "fire", "confidence": 0.72, "bbox": [10, 10, 80, 80]}],
        "inference_ms": 18.5,
    }
    cool_packet = {"node_id": "VAJRA-SUN-02", "flame_detected": False, "mq2_ppm": 95.0, "temp_c": 31.0}

    with patch.object(fusion.detector, "predict_image", return_value=fake_vision):
        result = fusion.fuse(_sample_image(), cool_packet)

    assert result["alert_level"] == "ELEVATED_VISUAL_ONLY"
    assert "below critical threshold" in result["rationale"]


def test_fusion_sensor_only_anomaly():
    """High MQ-2 gas/temp with zero visual fire/smoke triggers ELEVATED_SENSOR_ONLY."""
    fusion = VajraHazardFusion()
    clear_vision = {"detections": [], "inference_ms": 17.2}
    gas_packet = {"node_id": "VAJRA-GAS-03", "flame_detected": False, "mq2_ppm": 410.0, "temp_c": 36.0}

    with patch.object(fusion.detector, "predict_image", return_value=clear_vision):
        result = fusion.fuse(_sample_image(), gas_packet)

    assert result["alert_level"] == "ELEVATED_SENSOR_ONLY"


def test_serial_parser_blank_and_csv_lines():
    assert parse_lora_line("   ") is None
    parsed = parse_lora_line("VAJRA-CSV-05,1,390.5,57.2,13.0810,80.2710")
    assert parsed["node_id"] == "VAJRA-CSV-05"
    assert parsed["flame_detected"] is True
    assert parsed["mq2_ppm"] == 390.5
    assert parsed["location"]["simulated"] is True


def test_gateway_p1_escalation_with_live_intern2_survivor():
    """Corroborated critical fire + Intern 2 human detection must escalate to P1."""
    gateway = VajraUnifiedGateway()
    fake_e1 = {
        "node_id": "VAJRA-ESP32-04",
        "location": {"lat": 13.0499, "lon": 80.2824, "simulated": True},
        "alert_level": "CRITICAL_MULTI_MODAL",
        "rationale": "Corroborated by both visual detection and physical sensor threshold.",
        "vision_summary": {"fire_detected": True, "smoke_detected": True, "max_confidence": 0.89, "inference_ms": 20.1},
        "sensor_telemetry": {"flame_detected": True, "mq2_ppm": 480.0, "temp_c": 63.0},
    }
    fake_e2 = {
        "connection_mode": "LIVE_HTTP_INTERCONNECT",
        "detections": [{"class": "person", "confidence": 0.84, "bbox": [120, 90, 210, 310]}],
    }

    with patch.object(gateway.local_fusion, "fuse", return_value=fake_e1), \
         patch.object(gateway, "_query_engine2", return_value=fake_e2):
        incident = gateway.process_incident(_sample_image(), {"node_id": "VAJRA-ESP32-04"})

    assert incident["dispatch_priority"] == "P1_IMMEDIATE_RESCUE_AND_SUPPRESSION"
    assert incident["intern_2_human_detection"]["persons_detected_count"] == 1
    assert "zero visual detections does NOT certify absence" in incident["safety_boundary"]

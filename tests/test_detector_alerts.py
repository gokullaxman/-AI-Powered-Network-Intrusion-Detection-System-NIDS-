"""Integration tests for parallel detector, exact severity mapping, deduplication, and database."""

import pytest
from src.alert_manager import AlertManager
from src.database import DatabaseManager, anonymize_ip
from src.detector import DetectionResult, NIDSDetector, calculate_alert_severity


def test_calculate_alert_severity_rules():
    # Rule 1: CRITICAL - conf >= 0.90 AND DDoS / Botnet / Infiltration
    sev, risk = calculate_alert_severity("DDoS", 0.95)
    assert sev == "CRITICAL"
    assert risk == "CRITICAL"

    # Rule 2: HIGH - conf >= 0.90 AND DoS / Brute Force
    sev, risk = calculate_alert_severity("DoS", 0.92)
    assert sev == "HIGH"

    # Rule 3: HIGH - 0.75 <= conf < 0.90 AND DDoS
    sev, risk = calculate_alert_severity("DDoS", 0.80)
    assert sev == "HIGH"

    # Rule 4: MEDIUM - 0.75 <= conf < 0.90 for Port Scan
    sev, risk = calculate_alert_severity("Port Scan", 0.85)
    assert sev == "MEDIUM"

    # Rule 5: MEDIUM - conf >= 0.90 for Port Scan (other attack types)
    sev, risk = calculate_alert_severity("Port Scan", 0.95)
    assert sev == "MEDIUM"
    assert risk == "MEDIUM"

    # Rule 6: LOW - 0.50 <= conf < 0.75
    sev, risk = calculate_alert_severity("DoS", 0.65)
    assert sev == "LOW"


def test_ip_anonymization():
    assert anonymize_ip("192.168.1.55", anonymize=False) == "192.168.1.55"
    assert anonymize_ip("192.168.1.55", anonymize=True) == "192.168.1.xxx"
    assert anonymize_ip("10.0.5.20", anonymize=True) == "10.0.5.xxx"
    # Custom salt
    custom_anon = anonymize_ip("2001:db8::1", anonymize=True, salt="test_salt_123")
    assert custom_anon.startswith("anon-")


def test_database_and_alert_deduplication(tmp_path):
    test_db_path = str(tmp_path / "test_nids.db")
    test_db = DatabaseManager(db_path=test_db_path)
    test_db.init_db()

    # Create 2 similar alerts within 60s window
    inc1 = test_db.get_or_create_incident("DDoS", "CRITICAL", window_seconds=60)
    inc2 = test_db.get_or_create_incident("DDoS", "CRITICAL", window_seconds=60)

    # Should deduplicate into same incident
    assert inc1.id == inc2.id
    assert inc2.event_count == 2

    # Create alert with foreign key
    alert = test_db.create_alert(
        source="192.168.1.100",
        destination="10.0.0.5",
        attack_type="DDoS",
        confidence=0.98,
        severity="CRITICAL",
        description="CRITICAL - DDoS detected",
        incident_id=inc1.id,
    )
    assert alert.id is not None
    assert alert.incident_id == inc1.id


def test_alert_manager_none_packet_metadata(tmp_path):
    test_db_path = str(tmp_path / "test_nids_meta.db")
    test_db = DatabaseManager(db_path=test_db_path)
    test_db.init_db()

    mgr = AlertManager(aggregation_window_seconds=60)
    # Mock DetectionResult
    result = DetectionResult(
        is_attack=True,
        attack_type="Port Scan",
        confidence=0.88,
        severity="MEDIUM",
        risk_level="MEDIUM",
        detection_source="SUPERVISED",
        anomaly_score=0.1,
        supervised_confidence=0.88,
        model_version="xgboost_v1",
    )
    # flow_metadata with None values
    meta = {
        "Source IP": "10.0.0.1",
        "Destination IP": "10.0.0.2",
        "Source Port": None,
        "Destination Port": 80,
        "Protocol": None,
        "Total Fwd Packets": None,
        "Total Backward Packets": None,
        "Total Length of Fwd Packets": None,
        "Total Length of Bwd Packets": None,
    }
    alert, traffic_rec = mgr.process_detection(result, meta)
    assert alert is not None
    assert traffic_rec.packet_count >= 1
    assert traffic_rec.byte_count == 0

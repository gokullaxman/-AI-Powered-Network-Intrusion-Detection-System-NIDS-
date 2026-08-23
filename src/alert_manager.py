"""Creates alerts from detection results and groups related alerts into incidents."""

from __future__ import annotations

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from src.config import config
from src.database import Alert, Incident, TrafficRecord, db
from src.detector import DetectionResult
from src.logger import logger


class AlertManager:
    """Handles alert creation, deduplication, and incident grouping."""

    def __init__(self, aggregation_window_seconds: Optional[int] = None):
        self.aggregation_window_seconds = (
            aggregation_window_seconds or config.alert_aggregation_window_seconds
        )

    def process_detection(
        self,
        result: DetectionResult,
        flow_metadata: Dict[str, Any],
        anonymize: Optional[bool] = None,
    ) -> Tuple[Optional[Alert], TrafficRecord]:
        """Record traffic and generate/aggregate alert if an intrusion is detected."""
        src_ip = str(flow_metadata.get("Source IP") or flow_metadata.get("source_ip") or "0.0.0.0")
        dst_ip = str(flow_metadata.get("Destination IP") or flow_metadata.get("destination_ip") or "0.0.0.0")
        src_port = int(flow_metadata.get("Source Port") or flow_metadata.get("source_port") or 0)
        dst_port = int(flow_metadata.get("Destination Port") or flow_metadata.get("destination_port") or 0)
        proto_num = int(flow_metadata.get("Protocol") or flow_metadata.get("protocol") or 6)
        protocol_name = {6: "TCP", 17: "UDP", 1: "ICMP"}.get(proto_num, "TCP")

        tot_pkts = int((flow_metadata.get("Total Fwd Packets") or 0) + (flow_metadata.get("Total Backward Packets") or 1))
        tot_bytes = int((flow_metadata.get("Total Length of Fwd Packets") or 0) + (flow_metadata.get("Total Length of Bwd Packets") or 0))

        # 1. Record all traffic in database for volume tracking
        traffic_rec = db.record_traffic(
            source=src_ip,
            destination=dst_ip,
            protocol=protocol_name,
            packet_count=max(tot_pkts, 1),
            byte_count=max(tot_bytes, 0),
            prediction=result.attack_type,
            confidence=result.confidence,
            anonymize=anonymize,
        )

        # 2. If flow is Benign, do not create an alert
        if not result.is_attack or result.attack_type == "BENIGN":
            return None, traffic_rec

        # 3. Sliding-window Incident Aggregation (Deduplication)
        incident = db.get_or_create_incident(
            attack_type=result.attack_type,
            severity=result.severity,
            window_seconds=self.aggregation_window_seconds,
        )

        # 4. Construct human-readable alert description
        description = (
            f"{result.severity} - {result.attack_type} detected from {src_ip}:{src_port} "
            f"to {dst_ip}:{dst_port} ({protocol_name}) - Confidence: {result.confidence * 100:.1f}% "
            f"[{result.detection_source}] (Incident ID: {incident.id})"
        )

        # 5. Insert Alert into Database
        alert = db.create_alert(
            source=src_ip,
            destination=dst_ip,
            protocol=protocol_name,
            source_port=src_port,
            destination_port=dst_port,
            attack_type=result.attack_type,
            confidence=result.confidence,
            severity=result.severity,
            description=description,
            incident_id=incident.id,
            model_version=result.model_version,
            anonymize=anonymize,
        )

        logger.warning(f"SECURITY ALERT [{result.severity}]: {description}")
        return alert, traffic_rec

    def get_aggregated_incident_summary(self, incident_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve aggregated incident details including all member alerts."""
        with db.SessionLocal() as session:
            inc = session.query(Incident).filter_by(id=incident_id).first()
            if not inc:
                return None
            alerts = [a.to_dict() for a in inc.alerts]
            return {
                "incident": inc.to_dict(),
                "alert_count": len(alerts),
                "alerts": alerts,
            }

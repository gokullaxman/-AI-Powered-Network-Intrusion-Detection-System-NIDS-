"""Flow Processing and Bidirectional Flow Reconstruction module for AI-Powered NIDS.

Aggregates raw packets into bidirectional 5-tuple network flows, tracks timing,
packet counts, byte volumes, and TCP flags, and generates feature records for ML inference.
"""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure root directory is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from src.logger import logger


@dataclass
class FlowKey:
    """Canonical 5-tuple identifier for bidirectional network flows."""

    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int

    @property
    def forward_key(self) -> Tuple[str, str, int, int, int]:
        return (self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.protocol)

    @property
    def backward_key(self) -> Tuple[str, str, int, int, int]:
        return (self.dst_ip, self.src_ip, self.dst_port, self.src_port, self.protocol)

    @property
    def canonical(self) -> Tuple[Tuple[str, int], Tuple[str, int], int]:
        endpoint_a = (self.src_ip, self.src_port)
        endpoint_b = (self.dst_ip, self.dst_port)
        if endpoint_a <= endpoint_b:
            return (endpoint_a, endpoint_b, self.protocol)
        return (endpoint_b, endpoint_a, self.protocol)


@dataclass
class FlowRecord:
    """Bidirectional flow metadata and statistical accumulator."""

    flow_key: FlowKey
    start_time: float
    last_seen: float
    fwd_packets: int = 0
    bwd_packets: int = 0
    fwd_bytes: int = 0
    bwd_bytes: int = 0
    fwd_packet_lengths: List[int] = field(default_factory=list)
    bwd_packet_lengths: List[int] = field(default_factory=list)
    fwd_iats: List[float] = field(default_factory=list)
    bwd_iats: List[float] = field(default_factory=list)
    syn_flags: int = 0
    ack_flags: int = 0
    rst_flags: int = 0
    fin_flags: int = 0
    psh_flags: int = 0
    urg_flags: int = 0
    last_fwd_time: Optional[float] = None
    last_bwd_time: Optional[float] = None

    def add_packet(
        self,
        is_forward: bool,
        length: int,
        timestamp: float,
        flags: Dict[str, int],
    ) -> None:
        """Update flow metrics with packet metadata."""
        self.last_seen = timestamp

        if is_forward:
            if self.last_fwd_time is not None:
                self.fwd_iats.append(max((timestamp - self.last_fwd_time) * 1e6, 0.0))
            self.last_fwd_time = timestamp
            self.fwd_packets += 1
            self.fwd_bytes += length
            self.fwd_packet_lengths.append(length)
        else:
            if self.last_bwd_time is not None:
                self.bwd_iats.append(max((timestamp - self.last_bwd_time) * 1e6, 0.0))
            self.last_bwd_time = timestamp
            self.bwd_packets += 1
            self.bwd_bytes += length
            self.bwd_packet_lengths.append(length)

        # Flag counters
        self.syn_flags += flags.get("SYN", 0)
        self.ack_flags += flags.get("ACK", 0)
        self.rst_flags += flags.get("RST", 0)
        self.fin_flags += flags.get("FIN", 0)
        self.psh_flags += flags.get("PSH", 0)
        self.urg_flags += flags.get("URG", 0)

    def to_feature_dict(self) -> Dict[str, Any]:
        """Convert accumulated flow statistics into standard NIDS feature dictionary."""
        dur_sec = max(self.last_seen - self.start_time, 1e-6)
        dur_us = dur_sec * 1e6

        tot_pkts = self.fwd_packets + self.bwd_packets
        tot_bytes = self.fwd_bytes + self.bwd_bytes

        fwd_lens = self.fwd_packet_lengths or [0]
        bwd_lens = self.bwd_packet_lengths or [0]
        all_lens = fwd_lens + bwd_lens

        return {
            # Metadata
            "Source IP": self.flow_key.src_ip,
            "Destination IP": self.flow_key.dst_ip,
            "Source Port": self.flow_key.src_port,
            "Destination Port": self.flow_key.dst_port,
            "Protocol": self.flow_key.protocol,
            # Base features
            "Flow Duration": dur_us,
            "Total Fwd Packets": self.fwd_packets,
            "Total Backward Packets": self.bwd_packets,
            "Total Length of Fwd Packets": self.fwd_bytes,
            "Total Length of Bwd Packets": self.bwd_bytes,
            "Fwd Packet Length Max": int(np.max(fwd_lens)),
            "Fwd Packet Length Min": int(np.min(fwd_lens)),
            "Fwd Packet Length Mean": float(np.mean(fwd_lens)),
            "Fwd Packet Length Std": float(np.std(fwd_lens)),
            "Bwd Packet Length Max": int(np.max(bwd_lens)),
            "Bwd Packet Length Min": int(np.min(bwd_lens)),
            "Bwd Packet Length Mean": float(np.mean(bwd_lens)),
            "Bwd Packet Length Std": float(np.std(bwd_lens)),
            "Flow Bytes/s": float(tot_bytes / dur_sec),
            "Flow Packets/s": float(tot_pkts / dur_sec),
            "Flow IAT Mean": float(dur_us / max(tot_pkts, 1)),
            "Flow IAT Std": 0.0,
            "Flow IAT Max": dur_us,
            "Flow IAT Min": 0.0,
            "Fwd IAT Total": float(np.sum(self.fwd_iats)) if self.fwd_iats else 0.0,
            "Fwd IAT Mean": float(np.mean(self.fwd_iats)) if self.fwd_iats else 0.0,
            "Bwd IAT Total": float(np.sum(self.bwd_iats)) if self.bwd_iats else 0.0,
            "Bwd IAT Mean": float(np.mean(self.bwd_iats)) if self.bwd_iats else 0.0,
            "Fwd Header Length": self.fwd_packets * 20,
            "Bwd Header Length": self.bwd_packets * 20,
            "Fwd Packets/s": float(self.fwd_packets / dur_sec),
            "Bwd Packets/s": float(self.bwd_packets / dur_sec),
            "Min Packet Length": int(np.min(all_lens)),
            "Max Packet Length": int(np.max(all_lens)),
            "Packet Length Mean": float(np.mean(all_lens)),
            "Packet Length Std": float(np.std(all_lens)),
            "Packet Length Variance": float(np.var(all_lens)),
            "FIN Flag Count": self.fin_flags,
            "SYN Flag Count": self.syn_flags,
            "RST Flag Count": self.rst_flags,
            "PSH Flag Count": self.psh_flags,
            "ACK Flag Count": self.ack_flags,
            "URG Flag Count": self.urg_flags,
            "Down/Up Ratio": float(self.bwd_packets / max(self.fwd_packets, 1)),
            "Average Packet Size": float(tot_bytes / max(tot_pkts, 1)),
            "Init_Win_bytes_forward": 64240 if self.syn_flags > 0 else 0,
            "Init_Win_bytes_backward": 65535 if self.ack_flags > 0 else 0,
            "act_data_pkt_fwd": max(self.fwd_packets - 1, 0),
            "min_seg_size_forward": 20,
            "Active Mean": 0.0,
            "Idle Mean": 0.0,
        }


class FlowProcessor:
    """Maintains active flow table, handles timeouts, and emits finished flows."""

    def __init__(
        self,
        flow_timeout_seconds: float = 10.0,
        flow_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.flow_timeout_seconds = flow_timeout_seconds
        self.flow_callback = flow_callback
        self.active_flows: Dict[Any, FlowRecord] = {}

    def process_packet(
        self,
        src_ip: str,
        dst_ip: str,
        src_port: int,
        dst_port: int,
        protocol: int,
        length: int,
        timestamp: Optional[float] = None,
        flags: Optional[Dict[str, int]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Ingest a packet into the active flow table and return flow dict if expired."""
        ts = timestamp or time.time()
        pkt_flags = flags or {}

        flow_key = FlowKey(src_ip, dst_ip, src_port, dst_port, protocol)
        canonical_key = flow_key.canonical

        if canonical_key in self.active_flows:
            flow_record = self.active_flows[canonical_key]
            is_forward = (flow_key.src_ip == flow_record.flow_key.src_ip)
            flow_record.add_packet(is_forward, length, ts, pkt_flags)

            # Check for TCP connection teardown (FIN or RST)
            if pkt_flags.get("FIN", 0) or pkt_flags.get("RST", 0):
                completed = flow_record.to_feature_dict()
                del self.active_flows[canonical_key]
                if self.flow_callback:
                    self.flow_callback(completed)
                return completed

        else:
            # New flow
            flow_record = FlowRecord(flow_key=flow_key, start_time=ts, last_seen=ts)
            flow_record.add_packet(True, length, ts, pkt_flags)
            self.active_flows[canonical_key] = flow_record

        return None

    def flush_expired_flows(self, current_time: Optional[float] = None) -> List[Dict[str, Any]]:
        """Evict flows that have been idle past the timeout window."""
        now = current_time or time.time()
        expired_keys = []
        completed_flows = []

        for key, flow in self.active_flows.items():
            if (now - flow.last_seen) >= self.flow_timeout_seconds:
                expired_keys.append(key)
                feature_dict = flow.to_feature_dict()
                completed_flows.append(feature_dict)
                if self.flow_callback:
                    self.flow_callback(feature_dict)

        for key in expired_keys:
            del self.active_flows[key]

        return completed_flows

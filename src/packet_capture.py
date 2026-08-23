"""Handles packet capture with Scapy, PCAP parsing, and synthetic traffic generation."""

from __future__ import annotations

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import random
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
from scapy.all import IP, TCP, UDP, ICMP, PcapReader, rdpcap, sniff

from src.alert_manager import AlertManager
from src.config import config
from src.detector import NIDSDetector
from src.flow_processor import FlowProcessor
from src.logger import logger


def check_capture_prerequisites() -> Dict[str, Any]:
    """Check operating system privilege and Npcap/libpcap availability."""
    import platform
    is_windows = platform.system() == "Windows"
    
    npcap_available = False
    if is_windows:
        system32 = Path("C:/Windows/System32")
        npcap_available = (
            (system32 / "Npcap").exists()
            or (system32 / "wpcap.dll").exists()
            or (system32 / "Packet.dll").exists()
        )
    else:
        import os
        npcap_available = os.geteuid() == 0 if hasattr(os, "geteuid") else True

    return {
        "is_windows": is_windows,
        "npcap_installed": npcap_available,
        "recommended_action": (
            "Ensure Npcap is installed with WinPcap compatibility mode on Windows, and run as Administrator."
            if not npcap_available
            else "Capture prerequisites satisfied."
        ),
    }


class LivePacketSniffer:
    """Captures live network packets from a network interface."""

    def __init__(
        self,
        interface: Optional[str] = None,
        packet_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.interface = interface or config.network_interface
        self.packet_callback = packet_callback
        self.is_running = False
        self._thread: Optional[threading.Thread] = None

    def _packet_handler(self, pkt: Any) -> None:
        """Parse packet metadata (headers only, zero payload inspection)."""
        if not pkt.haslayer(IP):
            return

        ip_layer = pkt[IP]
        src_ip = ip_layer.src
        dst_ip = ip_layer.dst
        proto_num = ip_layer.proto
        length = len(pkt)
        ts = float(pkt.time)

        src_port = 0
        dst_port = 0
        flags: Dict[str, int] = {}

        if pkt.haslayer(TCP):
            tcp_layer = pkt[TCP]
            src_port = int(tcp_layer.sport)
            dst_port = int(tcp_layer.dport)
            flags = {
                "SYN": 1 if tcp_layer.flags.S else 0,
                "ACK": 1 if tcp_layer.flags.A else 0,
                "RST": 1 if tcp_layer.flags.R else 0,
                "FIN": 1 if tcp_layer.flags.F else 0,
                "PSH": 1 if tcp_layer.flags.P else 0,
                "URG": 1 if tcp_layer.flags.U else 0,
            }
        elif pkt.haslayer(UDP):
            udp_layer = pkt[UDP]
            src_port = int(udp_layer.sport)
            dst_port = int(udp_layer.dport)
        elif pkt.haslayer(ICMP):
            proto_num = 1

        pkt_data = {
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": src_port,
            "dst_port": dst_port,
            "protocol": proto_num,
            "length": length,
            "timestamp": ts,
            "flags": flags,
        }

        if self.packet_callback:
            self.packet_callback(pkt_data)

    def start(self, count: int = 0, timeout: Optional[int] = None) -> None:
        """Start packet capture loop."""
        self.is_running = True
        logger.info(f"Starting live packet sniffer on interface: {self.interface or 'default'}")

        try:
            sniff(
                iface=self.interface,
                prn=self._packet_handler,
                count=count,
                timeout=timeout,
                store=False,
                stop_filter=lambda _: not self.is_running,
            )
        except Exception as exc:
            logger.error(f"Live packet sniffing error: {exc}")
            raise

    def stop(self) -> None:
        """Stop packet capture."""
        self.is_running = False
        logger.info("Live packet sniffer stopped.")


class SyntheticTrafficStreamer:
    """Generates sample network flows for testing and demonstration."""

    def __init__(self, flow_callback: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.flow_callback = flow_callback
        self.is_running = False

    def generate_synthetic_flow(self, scenario: str = "BENIGN") -> Dict[str, Any]:
        """Generate a flow record matching specified traffic scenario."""
        scenario = scenario.upper()
        ts = time.time()

        src_ip = f"192.168.1.{random.randint(10, 200)}"
        dst_ip = f"10.0.0.{random.randint(2, 50)}"

        if scenario == "DDOS":
            duration = random.uniform(500, 3000)
            fwd_pkts = random.randint(150, 400)
            bwd_pkts = 0
            fwd_bytes = fwd_pkts * random.randint(40, 80)
            bwd_bytes = 0
            src_port = random.randint(1024, 65000)
            dst_port = 80
            syn = 1
            ack = 0
        elif scenario == "DOS":
            duration = random.uniform(2000, 10000)
            fwd_pkts = random.randint(80, 200)
            bwd_pkts = random.randint(0, 2)
            fwd_bytes = fwd_pkts * 200
            bwd_bytes = bwd_pkts * 64
            src_port = random.randint(1024, 65000)
            dst_port = 80
            syn = 1
            ack = 0
        elif scenario == "PORTSCAN" or scenario == "PORT SCAN":
            duration = random.uniform(100, 800)
            fwd_pkts = random.randint(1, 2)
            bwd_pkts = random.randint(0, 1)
            fwd_bytes = fwd_pkts * 44
            bwd_bytes = bwd_pkts * 40
            src_port = random.randint(40000, 65000)
            dst_port = random.randint(20, 1024)
            syn = 1
            ack = 0
        elif scenario == "BRUTEFORCE" or scenario == "BRUTE FORCE":
            duration = random.uniform(4000, 15000)
            fwd_pkts = random.randint(20, 40)
            bwd_pkts = random.randint(18, 35)
            fwd_bytes = fwd_pkts * 120
            bwd_bytes = bwd_pkts * 250
            src_port = random.randint(30000, 65000)
            dst_port = random.choice([22, 21, 3389])
            syn = 1
            ack = 1
        elif scenario == "BOTNET":
            duration = random.uniform(30000, 80000)
            fwd_pkts = random.randint(15, 30)
            bwd_pkts = random.randint(15, 30)
            fwd_bytes = fwd_pkts * 140
            bwd_bytes = bwd_pkts * 280
            src_port = random.randint(1024, 65000)
            dst_port = random.choice([6667, 8080])
            syn = 1
            ack = 1
        else:  # BENIGN
            duration = random.uniform(10000, 50000)
            fwd_pkts = random.randint(5, 20)
            bwd_pkts = random.randint(5, 25)
            fwd_bytes = fwd_pkts * random.randint(80, 600)
            bwd_bytes = bwd_pkts * random.randint(100, 1200)
            src_port = random.randint(30000, 65000)
            dst_port = random.choice([80, 443, 53, 8080])
            syn = 1
            ack = 1

        dur_sec = max(duration / 1e6, 1e-6)
        tot_pkts = fwd_pkts + bwd_pkts
        tot_bytes = fwd_bytes + bwd_bytes

        flow_dict = {
            "Source IP": src_ip,
            "Destination IP": dst_ip,
            "Source Port": src_port,
            "Destination Port": dst_port,
            "Protocol": 6,
            "Flow Duration": duration,
            "Total Fwd Packets": fwd_pkts,
            "Total Backward Packets": bwd_pkts,
            "Total Length of Fwd Packets": fwd_bytes,
            "Total Length of Bwd Packets": bwd_bytes,
            "Fwd Packet Length Max": int(fwd_bytes / max(fwd_pkts, 1) * 1.4),
            "Fwd Packet Length Min": 40,
            "Fwd Packet Length Mean": float(fwd_bytes / max(fwd_pkts, 1)),
            "Fwd Packet Length Std": 25.0,
            "Bwd Packet Length Max": int(bwd_bytes / max(bwd_pkts, 1) * 1.4) if bwd_pkts > 0 else 0,
            "Bwd Packet Length Min": 40 if bwd_pkts > 0 else 0,
            "Bwd Packet Length Mean": float(bwd_bytes / max(bwd_pkts, 1)) if bwd_pkts > 0 else 0.0,
            "Bwd Packet Length Std": 25.0 if bwd_pkts > 0 else 0.0,
            "Flow Bytes/s": float(tot_bytes / dur_sec),
            "Flow Packets/s": float(tot_pkts / dur_sec),
            "Flow IAT Mean": float(duration / max(tot_pkts, 1)),
            "Flow IAT Std": 10.0,
            "Flow IAT Max": float(duration * 0.4),
            "Flow IAT Min": 0.0,
            "Fwd IAT Total": float(duration * 0.8),
            "Fwd IAT Mean": float(duration * 0.8 / max(fwd_pkts, 1)),
            "Bwd IAT Total": float(duration * 0.8) if bwd_pkts > 0 else 0.0,
            "Bwd IAT Mean": float(duration * 0.8 / max(bwd_pkts, 1)) if bwd_pkts > 0 else 0.0,
            "Fwd Header Length": fwd_pkts * 20,
            "Bwd Header Length": bwd_pkts * 20,
            "Fwd Packets/s": float(fwd_pkts / dur_sec),
            "Bwd Packets/s": float(bwd_pkts / dur_sec),
            "Min Packet Length": 40,
            "Max Packet Length": int(tot_bytes / max(tot_pkts, 1) * 2),
            "Packet Length Mean": float(tot_bytes / max(tot_pkts, 1)),
            "Packet Length Std": 30.0,
            "Packet Length Variance": 900.0,
            "FIN Flag Count": 0,
            "SYN Flag Count": syn,
            "RST Flag Count": 0,
            "PSH Flag Count": 1 if fwd_bytes > 500 else 0,
            "ACK Flag Count": ack,
            "URG Flag Count": 0,
            "Down/Up Ratio": float(bwd_pkts / max(fwd_pkts, 1)),
            "Average Packet Size": float(tot_bytes / max(tot_pkts, 1)),
            "Init_Win_bytes_forward": 64240 if syn else 0,
            "Init_Win_bytes_backward": 65535 if ack else 0,
            "act_data_pkt_fwd": max(fwd_pkts - 1, 0),
            "min_seg_size_forward": 20,
            "Active Mean": 0.0,
            "Idle Mean": 0.0,
        }

        if self.flow_callback:
            self.flow_callback(flow_dict)

        return flow_dict

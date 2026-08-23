"""Generator for realistic CICIDS2017 sample fixture dataset for CI/tests."""

import numpy as np
import pandas as pd
from pathlib import Path

def generate_fixture_dataset(output_path: Path, n_samples: int = 4000, seed: int = 42) -> None:
    np.random.seed(seed)
    
    classes = {
        "BENIGN": int(n_samples * 0.45),
        "DoS": int(n_samples * 0.15),
        "DDoS": int(n_samples * 0.12),
        "Port Scan": int(n_samples * 0.10),
        "Brute Force": int(n_samples * 0.08),
        "Botnet": int(n_samples * 0.04),
        "Web Attack": int(n_samples * 0.04),
        "Infiltration": int(n_samples * 0.02),
    }

    records = []
    
    for label, count in classes.items():
        for i in range(count):
            # Base IP / Port / Protocol metadata
            src_ip = f"192.168.1.{np.random.randint(2, 250)}"
            dst_ip = f"10.0.0.{np.random.randint(2, 100)}"
            protocol = int(np.random.choice([6, 17, 1], p=[0.85, 0.12, 0.03])) # TCP, UDP, ICMP
            
            if label == "BENIGN":
                duration = np.random.exponential(15000) + 100
                fwd_pkts = np.random.poisson(8) + 1
                bwd_pkts = np.random.poisson(7) + 1
                fwd_bytes = fwd_pkts * np.random.randint(50, 800)
                bwd_bytes = bwd_pkts * np.random.randint(100, 1400)
                src_port = np.random.randint(30000, 65000)
                dst_port = np.random.choice([80, 443, 22, 53, 8080], p=[0.3, 0.5, 0.05, 0.1, 0.05])
                syn_flag = 1 if protocol == 6 else 0
                ack_flag = 1 if protocol == 6 else 0
                rst_flag = 0
            elif label == "DoS":
                duration = np.random.exponential(3000) + 10
                fwd_pkts = np.random.poisson(50) + 10
                bwd_pkts = np.random.poisson(1)
                fwd_bytes = fwd_pkts * np.random.randint(100, 300)
                bwd_bytes = bwd_pkts * 64
                src_port = np.random.randint(1024, 65000)
                dst_port = 80
                syn_flag = 1
                ack_flag = 0
                rst_flag = 0
            elif label == "DDoS":
                duration = np.random.exponential(800) + 5
                fwd_pkts = np.random.poisson(120) + 30
                bwd_pkts = 0
                fwd_bytes = fwd_pkts * np.random.randint(40, 120)
                bwd_bytes = 0
                src_port = np.random.randint(1024, 65000)
                dst_port = 80
                syn_flag = 1
                ack_flag = 0
                rst_flag = 0
            elif label == "Port Scan":
                duration = np.random.exponential(200) + 2
                fwd_pkts = np.random.choice([1, 2])
                bwd_pkts = np.random.choice([0, 1])
                fwd_bytes = fwd_pkts * 44
                bwd_bytes = bwd_pkts * 40
                src_port = np.random.randint(40000, 65000)
                dst_port = np.random.randint(1, 1024)
                syn_flag = 1
                ack_flag = 0
                rst_flag = np.random.choice([0, 1], p=[0.7, 0.3])
            elif label == "Brute Force":
                duration = np.random.exponential(8000) + 500
                fwd_pkts = np.random.poisson(25) + 5
                bwd_pkts = np.random.poisson(20) + 5
                fwd_bytes = fwd_pkts * np.random.randint(80, 200)
                bwd_bytes = bwd_pkts * np.random.randint(100, 400)
                src_port = np.random.randint(30000, 65000)
                dst_port = np.random.choice([22, 21, 3389], p=[0.6, 0.3, 0.1])
                syn_flag = 1
                ack_flag = 1
                rst_flag = 0
            elif label == "Botnet":
                duration = np.random.exponential(60000) + 1000
                fwd_pkts = np.random.poisson(15) + 2
                bwd_pkts = np.random.poisson(12) + 2
                fwd_bytes = fwd_pkts * 120
                bwd_bytes = bwd_pkts * 240
                src_port = np.random.randint(1024, 65000)
                dst_port = np.random.choice([6667, 8080, 443])
                syn_flag = 1
                ack_flag = 1
                rst_flag = 0
            elif label == "Web Attack":
                duration = np.random.exponential(5000) + 300
                fwd_pkts = np.random.poisson(12) + 2
                bwd_pkts = np.random.poisson(10) + 2
                fwd_bytes = fwd_pkts * np.random.randint(300, 1500)
                bwd_bytes = bwd_pkts * np.random.randint(500, 3000)
                src_port = np.random.randint(1024, 65000)
                dst_port = np.random.choice([80, 443, 8080])
                syn_flag = 1
                ack_flag = 1
                rst_flag = 0
            else: # Infiltration
                duration = np.random.exponential(45000) + 2000
                fwd_pkts = np.random.poisson(30) + 5
                bwd_pkts = np.random.poisson(28) + 5
                fwd_bytes = fwd_pkts * np.random.randint(200, 800)
                bwd_bytes = bwd_pkts * np.random.randint(300, 1200)
                src_port = np.random.randint(1024, 65000)
                dst_port = np.random.choice([443, 8443, 445])
                syn_flag = 1
                ack_flag = 1
                rst_flag = 0

            # Derived rate calculations
            dur_sec = max(duration / 1e6, 1e-6)
            flow_bytes_s = (fwd_bytes + bwd_bytes) / dur_sec
            flow_pkts_s = (fwd_pkts + bwd_pkts) / dur_sec
            
            # Inject a few realistic infinite/NaN values for CICIDS2017 quirk handling verification
            if i % 800 == 0 and i > 0:
                flow_bytes_s = np.inf

            tot_pkts = max(fwd_pkts + bwd_pkts, 1)
            tot_bytes = fwd_bytes + bwd_bytes
            avg_pkt_size = tot_bytes / tot_pkts
            
            rec = {
                "Source IP": src_ip,
                "Destination IP": dst_ip,
                "Source Port": src_port,
                "Destination Port": dst_port,
                "Protocol": protocol,
                "Flow Duration": duration,
                "Total Fwd Packets": fwd_pkts,
                "Total Backward Packets": bwd_pkts,
                "Total Length of Fwd Packets": fwd_bytes,
                "Total Length of Bwd Packets": bwd_bytes,
                "Fwd Packet Length Max": int(fwd_bytes / max(fwd_pkts, 1) * 1.5),
                "Fwd Packet Length Min": int(fwd_bytes / max(fwd_pkts, 1) * 0.5),
                "Fwd Packet Length Mean": float(fwd_bytes / max(fwd_pkts, 1)),
                "Fwd Packet Length Std": float(np.random.uniform(5, 50)),
                "Bwd Packet Length Max": int(bwd_bytes / max(bwd_pkts, 1) * 1.5) if bwd_pkts > 0 else 0,
                "Bwd Packet Length Min": int(bwd_bytes / max(bwd_pkts, 1) * 0.5) if bwd_pkts > 0 else 0,
                "Bwd Packet Length Mean": float(bwd_bytes / max(bwd_pkts, 1)) if bwd_pkts > 0 else 0.0,
                "Bwd Packet Length Std": float(np.random.uniform(5, 50)) if bwd_pkts > 0 else 0.0,
                "Flow Bytes/s": flow_bytes_s,
                "Flow Packets/s": flow_pkts_s,
                "Flow IAT Mean": float(duration / max(tot_pkts, 1)),
                "Flow IAT Std": float(np.random.uniform(10, 100)),
                "Flow IAT Max": float(duration * 0.4),
                "Flow IAT Min": float(duration * 0.01),
                "Fwd IAT Total": float(duration * 0.8),
                "Fwd IAT Mean": float(duration * 0.8 / max(fwd_pkts, 1)),
                "Bwd IAT Total": float(duration * 0.8) if bwd_pkts > 0 else 0.0,
                "Bwd IAT Mean": float(duration * 0.8 / max(bwd_pkts, 1)) if bwd_pkts > 0 else 0.0,
                "Fwd Header Length": fwd_pkts * 20,
                "Bwd Header Length": bwd_pkts * 20,
                "Fwd Packets/s": fwd_pkts / dur_sec,
                "Bwd Packets/s": bwd_pkts / dur_sec,
                "Min Packet Length": 40,
                "Max Packet Length": int(avg_pkt_size * 2),
                "Packet Length Mean": avg_pkt_size,
                "Packet Length Std": float(np.random.uniform(10, 100)),
                "Packet Length Variance": float(np.random.uniform(100, 10000)),
                "FIN Flag Count": 0,
                "SYN Flag Count": syn_flag,
                "RST Flag Count": rst_flag,
                "PSH Flag Count": 1 if fwd_bytes > 500 else 0,
                "ACK Flag Count": ack_flag,
                "URG Flag Count": 0,
                "Down/Up Ratio": float(bwd_pkts / max(fwd_pkts, 1)),
                "Average Packet Size": avg_pkt_size,
                "Init_Win_bytes_forward": 64240 if syn_flag else 0,
                "Init_Win_bytes_backward": 65535 if ack_flag else 0,
                "act_data_pkt_fwd": max(fwd_pkts - 1, 0),
                "min_seg_size_forward": 20,
                "Active Mean": float(np.random.uniform(0, 1000)),
                "Idle Mean": float(np.random.uniform(0, 5000)),
                "Label": label,
            }
            records.append(rec)

    df = pd.DataFrame(records)
    # Shuffle
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Fixture dataset generated at {output_path} with {len(df)} rows across {len(classes)} classes.")

if __name__ == "__main__":
    out = Path("tests/fixtures/sample_cicids2017.csv")
    generate_fixture_dataset(out)

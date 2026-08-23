"""Runs prediction on individual network flows or CSV files."""

from __future__ import annotations

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import json
from typing import Any, Dict, List, Optional, Union
import pandas as pd
from rich.console import Console
from rich.table import Table

from src.detector import NIDSDetector
from src.logger import logger

console = Console()


def predict_sample(
    sample_dict: Dict[str, Any],
    model_version: Optional[str] = None,
    print_output: bool = True,
) -> Dict[str, Any]:
    """Predict intrusion status and feature attributions for a single network flow."""
    detector = NIDSDetector(model_version=model_version)
    result = detector.inspect_flow(sample_dict, metadata=sample_dict)
    res_dict = result.to_dict()

    if print_output:
        console.print("\n[bold cyan]Flow Inspection Result[/bold cyan]")
        console.print(f"[bold]Prediction:[/bold] [{'red' if result.is_attack else 'green'}]{result.attack_type}[/]")
        console.print(f"[bold]Confidence:[/bold] {result.confidence * 100:.2f}%")
        
        sev_color = {
            "CRITICAL": "bold red",
            "HIGH": "red",
            "MEDIUM": "yellow",
            "LOW": "blue",
            "NONE": "green",
        }.get(result.severity, "white")
        console.print(f"[bold]Risk Level / Severity:[/bold] [{sev_color}]{result.severity}[/]")
        console.print(f"[bold]Detection Source:[/bold] {result.detection_source}")
        console.print(f"[bold]Active Model:[/bold] {result.model_version}")

        if result.feature_attributions and "top_contributing_features" in result.feature_attributions:
            console.print("\n[bold yellow]Model-Derived Feature Attributions (Top Contributors):[/bold yellow]")
            table = Table(show_header=True, header_style="bold magenta", box=None)
            table.add_column("Rank", style="dim", width=6)
            table.add_column("Feature Name", width=30)
            table.add_column("Attribution Weight", width=20)
            table.add_column("Scaled Value", width=15)

            for feat in result.feature_attributions["top_contributing_features"]:
                table.add_row(
                    str(feat["rank"]),
                    feat["feature"],
                    f"{feat['attribution_weight']:+.4f} ({feat['direction']})",
                    f"{feat['feature_value']:.4f}",
                )
            console.print(table)
            console.print(f"[dim italic]{result.feature_attributions.get('disclaimer', '')}[/dim italic]\n")

    return res_dict


def predict_batch(
    csv_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    limit: Optional[int] = 50,
) -> pd.DataFrame:
    """Run batch predictions over a CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Input CSV file not found at: {path}")

    df = pd.read_csv(path, nrows=limit)
    logger.info(f"Loaded {len(df)} samples from {path} for batch prediction.")

    detector = NIDSDetector()
    results = []

    for idx, row in df.iterrows():
        row_dict = row.to_dict()
        res = detector.inspect_flow(row_dict, metadata={"row_index": idx})
        results.append({
            "index": idx,
            "prediction": res.attack_type,
            "is_attack": res.is_attack,
            "confidence": res.confidence,
            "severity": res.severity,
            "detection_source": res.detection_source,
        })

    res_df = pd.DataFrame(results)
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(out, index=False)
        logger.info(f"Batch prediction results saved to: {out}")

    return res_df


if __name__ == "__main__":
    sample_flow = {
        "Flow Duration": 1500,
        "Total Fwd Packets": 100,
        "Total Backward Packets": 1,
        "Total Length of Fwd Packets": 6400,
        "Total Length of Bwd Packets": 64,
        "Flow Bytes/s": 4266666.0,
        "Flow Packets/s": 67333.0,
        "SYN Flag Count": 1,
        "ACK Flag Count": 0,
        "Source IP": "192.168.1.105",
        "Destination IP": "10.0.0.5",
        "Source Port": 45120,
        "Destination Port": 80,
        "Protocol": 6,
    }
    predict_sample(sample_flow)

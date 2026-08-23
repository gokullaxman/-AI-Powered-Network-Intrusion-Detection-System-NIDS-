"""Command-line interface for training, evaluating, and running the NIDS."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from src.config import config
from src.logger import logger

console = Console()


def handle_preprocess(args: argparse.Namespace) -> None:
    """Execute preprocessing workflow."""
    console.print("[bold green]Preprocessing dataset...[/bold green]")
    from src.data_loader import NIDSDataLoader
    from src.feature_engineering import FeatureEngineer
    from src.preprocessing import PreprocessingPipeline, split_data_leakage_free

    loader = NIDSDataLoader(dataset_path=args.dataset)
    feat_df, meta_df = loader.load_and_prepare(nrows=args.limit)

    engineer = FeatureEngineer()
    engineered_df = engineer.extract_derived_features(feat_df)

    (
        X_train_raw,
        X_val_raw,
        X_test_raw,
        y_train_bin,
        y_val_bin,
        y_test_bin,
        y_train_multi,
        y_val_multi,
        y_test_multi,
    ) = split_data_leakage_free(
        engineered_df,
        target_col="is_attack",
        multiclass_col="attack_category",
        random_seed=config.random_seed,
    )

    pipeline = PreprocessingPipeline(random_seed=config.random_seed)
    pipeline.fit(X_train_raw, y_multiclass=y_train_multi)
    pipeline.save()

    console.print("[green]Data successfully preprocessed and split:[/green]")
    console.print(f"  * Training Samples:   [bold]{len(X_train_raw):,}[/bold]")
    console.print(f"  * Validation Samples: [bold]{len(X_val_raw):,}[/bold]")
    console.print(f"  * Test Samples:       [bold]{len(X_test_raw):,}[/bold]")
    console.print(f"  * Engineered Features: [bold]{len(pipeline.feature_columns)}[/bold]")
    console.print(f"  * Fitted Pipeline:    [bold]{config.model_dir / 'preprocessing_pipeline_v1.pkl'}[/bold]")


def handle_train(args: argparse.Namespace) -> None:
    """Execute model training and validation benchmarking."""
    console.print("[bold green]Training models...[/bold green]")
    from src.train import ModelTrainer

    trainer = ModelTrainer(random_seed=config.random_seed)
    res = trainer.run_full_training_pipeline(nrows=args.limit)

    active_name = escape(str(res.get('active_model', '')))
    console.print(f"\n[bold cyan]Training complete. Active model:[/bold cyan] [bold green]{active_name}[/bold green]")
    test_m = res.get("test_metrics", {})
    if test_m:
        console.print(f"  * Test Accuracy:       [bold]{test_m.get('accuracy', 0)*100:.2f}%[/bold]")
        console.print(f"  * Test Detection Rate: [bold]{test_m.get('detection_rate', 0)*100:.2f}%[/bold]")
        console.print(f"  * Test FPR:            [bold]{test_m.get('fpr', 0)*100:.2f}%[/bold]")
        console.print(f"  * Test F1-Score:       [bold]{test_m.get('f1_score', 0)*100:.2f}%[/bold]")


def handle_evaluate(args: argparse.Namespace) -> None:
    """Display model benchmark evaluation table."""
    eval_file = config.reports_dir / "evaluation_results.json"
    if not eval_file.exists():
        console.print(f"[bold red]Evaluation results not found at: {eval_file}[/bold red]")
        console.print("Please run [cyan]python run.py train[/cyan] first to generate model benchmarks.")
        sys.exit(1)

    with open(eval_file, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    console.print("[bold cyan]Model Benchmark Comparison (Validation Set)[/bold cyan]\n")
    table = Table(show_header=True, header_style="bold magenta", box=None)
    table.add_column("Model Architecture", width=25)
    table.add_column("Accuracy", width=12)
    table.add_column("Precision", width=12)
    table.add_column("Detection Rate", width=16)
    table.add_column("F1-Score", width=12)
    table.add_column("FPR", width=10)
    table.add_column("Status", width=12)

    val_bench = eval_data.get("validation_benchmarks", {})
    active_m = eval_data.get("active_model", "")

    for m_name, m_mets in val_bench.items():
        if m_name in {"multiclass_classifier_v1", "anomaly_detector_v1"}:
            continue
        is_act = (m_name == active_m)
        status_str = "[bold green]ACTIVE[/bold green]" if is_act else "[dim]Candidate[/dim]"
        table.add_row(
            m_name.replace("_v1", "").replace("_", " ").title(),
            f"{m_mets.get('accuracy', 0)*100:.2f}%",
            f"{m_mets.get('precision', 0)*100:.2f}%",
            f"{m_mets.get('detection_rate', m_mets.get('recall', 0))*100:.2f}%",
            f"{m_mets.get('f1_score', 0)*100:.2f}%",
            f"{m_mets.get('fpr', 0)*100:.2f}%",
            status_str,
        )

    console.print(table)


def handle_predict(args: argparse.Namespace) -> None:
    """Execute prediction on sample or file."""
    from src.predict import predict_batch, predict_sample

    if args.file:
        console.print(f"[cyan]Running batch prediction on file: {args.file}[/cyan]")
        res_df = predict_batch(args.file, output_path=args.output, limit=args.limit)
        console.print(f"[green]Successfully processed {len(res_df)} samples.[/green]")
    else:
        # Default sample flow
        sample = {
            "Flow Duration": 2200,
            "Total Fwd Packets": 120,
            "Total Backward Packets": 0,
            "Total Length of Fwd Packets": 7200,
            "Total Length of Bwd Packets": 0,
            "Flow Bytes/s": 3272727.0,
            "Flow Packets/s": 54545.0,
            "SYN Flag Count": 1,
            "ACK Flag Count": 0,
            "Source IP": "192.168.1.150",
            "Destination IP": "10.0.0.1",
            "Source Port": 51234,
            "Destination Port": 80,
            "Protocol": 6,
        }
        predict_sample(sample)


def handle_dashboard(args: argparse.Namespace) -> None:
    """Launch Streamlit dashboard."""
    dashboard_path = BASE_DIR / "dashboard" / "app.py"
    if not dashboard_path.exists():
        console.print(f"[bold red]Dashboard file not found at: {dashboard_path}[/bold red]")
        sys.exit(1)

    console.print("[bold green]Launching dashboard on http://localhost:8501...[/bold green]")
    port = str(args.port or 8501)
    cmd = [sys.executable, "-m", "streamlit", "run", str(dashboard_path), "--server.port", port, "--server.headless", "true"]
    subprocess.run(cmd)


def handle_monitor(args: argparse.Namespace) -> None:
    """Run real-time traffic monitoring and alert generation."""
    console.print("[bold green]Starting real-time monitor...[/bold green]")
    from src.alert_manager import AlertManager
    from src.detector import NIDSDetector
    from src.packet_capture import SyntheticTrafficStreamer

    detector = NIDSDetector()
    alert_mgr = AlertManager()
    streamer = SyntheticTrafficStreamer()

    duration = args.duration or 15
    console.print(f"[cyan]Streaming traffic for {duration} seconds (Ctrl+C to stop)...[/cyan]\n")

    start_t = time.time()
    count = 0
    scenarios = ["BENIGN", "BENIGN", "PORTSCAN", "DOS", "DDOS", "BRUTEFORCE"]

    try:
        while (time.time() - start_t) < duration:
            scen = scenarios[count % len(scenarios)]
            flow = streamer.generate_synthetic_flow(scenario=scen)
            det_res = detector.inspect_flow(flow, metadata=flow)
            alert, _ = alert_mgr.process_detection(det_res, flow)
            
            status_icon = "[ALERT]" if det_res.is_attack else "[OK]"
            sev = escape(f"{det_res.severity:8s}")
            pred = escape(f"{det_res.attack_type:15s}")
            src = escape(f"{flow.get('Source IP', '?')}:{flow.get('Source Port', '?')}")
            console.print(
                f"{status_icon} [{sev}] Flow #{count+1:03d} | "
                f"Pred: [bold]{pred}[/bold] | "
                f"Conf: {det_res.confidence*100:5.1f}% | "
                f"Src: {src}"
            )
            count += 1
            time.sleep(0.5)

    except KeyboardInterrupt:
        console.print("\n[yellow]Monitoring interrupted by user.[/yellow]")

    console.print(f"\n[bold green]Monitoring session complete. Processed {count} flows.[/bold green]")


def main() -> None:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Network Intrusion Detection System (NIDS) CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available Commands")

    # preprocess
    p_prep = subparsers.add_parser("preprocess", help="Preprocess raw dataset and extract features")
    p_prep.add_argument("--dataset", type=str, default=None, help="Path to CSV dataset")
    p_prep.add_argument("--limit", type=int, default=None, help="Max rows to process")

    # train
    p_train = subparsers.add_parser("train", help="Train baseline and main ML models")
    p_train.add_argument("--limit", type=int, default=None, help="Max rows for training")

    # evaluate
    subparsers.add_parser("evaluate", help="Display model comparison benchmarks")

    # predict
    p_pred = subparsers.add_parser("predict", help="Predict on a flow or batch CSV")
    p_pred.add_argument("--file", type=str, default=None, help="Path to input CSV")
    p_pred.add_argument("--output", type=str, default=None, help="Path to save predictions")
    p_pred.add_argument("--limit", type=int, default=50, help="Row limit for batch")

    # dashboard
    p_dash = subparsers.add_parser("dashboard", help="Launch Streamlit Dashboard")
    p_dash.add_argument("--port", type=int, default=8501, help="Port to run dashboard")

    # monitor
    p_mon = subparsers.add_parser("monitor", help="Run real-time traffic monitor")
    p_mon.add_argument("--duration", type=int, default=15, help="Monitoring duration in seconds")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    commands = {
        "preprocess": handle_preprocess,
        "train": handle_train,
        "evaluate": handle_evaluate,
        "predict": handle_predict,
        "dashboard": handle_dashboard,
        "monitor": handle_monitor,
    }

    cmd_fn = commands.get(args.command)
    if cmd_fn:
        cmd_fn(args)


if __name__ == "__main__":
    main()

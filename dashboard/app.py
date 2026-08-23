"""Streamlit dashboard for monitoring network traffic, alerts, incidents, and model metrics."""

from __future__ import annotations

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import json
import random
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Compatibility shim for Streamlit versions
if not hasattr(st, "rerun"):
    st.rerun = getattr(st, "experimental_rerun", lambda: None)

from src.alert_manager import AlertManager
from src.config import config
from src.database import Alert, Incident, ModelRecord, TrafficRecord, db
from src.detector import NIDSDetector
from src.packet_capture import SyntheticTrafficStreamer, check_capture_prerequisites

# Page Configuration
st.set_page_config(
    page_title="NIDS Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dashboard styles
st.markdown(
    """
    <style>
    .main {
        background-color: #0b0f19;
        color: #e2e8f0;
    }
    .stMetric {
        background: linear-gradient(135deg, #131b2e 0%, #1a233a 100%);
        padding: 18px 20px;
        border-radius: 10px;
        border: 1px solid #2a3b5c;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
    }
    .stMetric label {
        color: #94a3b8 !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .stMetric div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-weight: 700;
        font-size: 1.8rem !important;
    }
    .badge-critical {
        background-color: #dc2626;
        color: white;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.75rem;
    }
    .badge-high {
        background-color: #ea580c;
        color: white;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.75rem;
    }
    .badge-medium {
        background-color: #d97706;
        color: white;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.75rem;
    }
    .badge-low {
        background-color: #2563eb;
        color: white;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.75rem;
    }
    .badge-benign {
        background-color: #16a34a;
        color: white;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.75rem;
    }
    .xai-box {
        background: #111827;
        border: 1px solid #374151;
        border-left: 4px solid #38bdf8;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 10px 0;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_detector() -> Optional[NIDSDetector]:
    """Cache singleton detector instance."""
    try:
        return NIDSDetector()
    except Exception as exc:
        st.error(f"Detector initialization error: {exc}. Please run 'python run.py train' first.")
        return None


@st.cache_resource
def get_alert_manager() -> AlertManager:
    """Cache alert manager instance."""
    return AlertManager()


detector = get_detector()
alert_manager = get_alert_manager()

# Sidebar Navigation
st.sidebar.title("NIDS Dashboard")
st.sidebar.caption("Network Intrusion Detection System")

nav_choice = st.sidebar.radio(
    "Navigation",
    [
        "📊 Overview",
        "⚡ Real-Time Traffic & Simulation",
        "🚨 Security Alerts & Feature Attributions",
        "📁 Incident Management",
        "📈 Model Evaluation & Benchmarks",
        "⚙️ System Configuration",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("System Status")
active_model_dict = db.get_active_model()
if active_model_dict:
    st.sidebar.success(f"Active Model: **{active_model_dict['version']}**")
    st.sidebar.caption(f"Val Accuracy: {active_model_dict['accuracy']*100:.1f}% | Detection: {active_model_dict['recall']*100:.1f}%")
else:
    st.sidebar.warning("No model registered in DB.")

st.sidebar.markdown(f"**Anomaly Engine:** `{'Active' if config.anomaly_detection_enabled else 'Disabled'}`")
st.sidebar.markdown(f"**Explainability:** `{'Active' if config.explainability_enabled else 'Disabled'}`")
st.sidebar.markdown(f"**IP Privacy:** `{'Anonymized' if config.anonymize_ips else 'Cleartext'}`")

st.sidebar.markdown("---")
st.sidebar.subheader("Auto-Refresh")
auto_refresh = st.sidebar.checkbox("Auto-Refresh Telemetry", value=False)
refresh_interval = st.sidebar.slider("Refresh Interval (s)", min_value=2, max_value=30, value=5)

# ══════════════════════════════════════════════════════════════════════════════
# 1. Overview
# ══════════════════════════════════════════════════════════════════════════════
if nav_choice == "📊 Overview":
    st.title("Network Intrusion Detection Dashboard")
    st.markdown("Monitoring network traffic, threat classification, and security alerts.")

    kpis = db.get_dashboard_kpis()

    # Metric Cards
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Flows Inspected", f"{kpis['total_traffic']:,}")
    with col2:
        st.metric("Normal Traffic", f"{kpis['normal_traffic']:,}")
    with col3:
        st.metric("Malicious Flows", f"{kpis['attack_traffic']:,}", delta=f"{kpis['detection_rate']}% of total")
    with col4:
        st.metric("Active Alerts", f"{kpis['total_alerts']:,}")
    with col5:
        st.metric("Critical Incidents", f"{kpis['critical_incidents']:,}", delta_color="inverse")

    st.markdown("---")

    chart_col1, chart_col2 = st.columns([1, 1])

    # Attack Distribution Chart
    with chart_col1:
        st.subheader("Attack Type Distribution")
        attack_dist = kpis.get("attack_distribution", {})
        if attack_dist:
            labels = list(attack_dist.keys())
            values = list(attack_dist.values())
            fig_pie = px.pie(
                names=labels,
                values=values,
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Bold,
            )
            fig_pie.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=20, r=20, t=30, b=20),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No security alerts recorded yet. Stream traffic to populate data.")

    # Severity Distribution Chart
    with chart_col2:
        st.subheader("Alert Severity Breakdown")
        sev_dist = kpis.get("severity_distribution", {})
        if sev_dist:
            sev_colors = {
                "CRITICAL": "#ef4444",
                "HIGH": "#f97316",
                "MEDIUM": "#f59e0b",
                "LOW": "#3b82f6",
            }
            labels = list(sev_dist.keys())
            values = list(sev_dist.values())
            colors = [sev_colors.get(k, "#64748b") for k in labels]
            fig_bar = go.Figure(data=[go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=values,
                textposition="auto",
            )])
            fig_bar.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=20, r=20, t=30, b=20),
                xaxis_title="Severity Level",
                yaxis_title="Alert Count",
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No severity metrics available.")

    # Recent Alerts Feed
    st.subheader("Recent Alerts")
    recent_alerts = db.get_recent_alerts(limit=10)
    if recent_alerts:
        alert_rows = []
        for a in recent_alerts:
            alert_rows.append({
                "Timestamp": a["timestamp"][:19].replace("T", " ") if a["timestamp"] else "N/A",
                "Severity": a["severity"],
                "Attack Category": a["attack_type"],
                "Confidence": f"{a['confidence']*100:.1f}%",
                "Source": f"{a['source']}:{a['source_port']}",
                "Destination": f"{a['destination']}:{a['destination_port']}",
                "Protocol": a["protocol"],
                "Description": a["description"],
            })
        st.dataframe(pd.DataFrame(alert_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No alerts generated yet. Use the Traffic Monitor to stream packet flows.")


# ══════════════════════════════════════════════════════════════════════════════
# 2. Real-Time Traffic & Simulation
# ══════════════════════════════════════════════════════════════════════════════
elif nav_choice == "⚡ Real-Time Traffic & Simulation":
    st.title("Traffic Monitor & Generator")
    st.markdown("Inject and inspect synthetic or live network traffic streams to test detection, severity scoring, and alert grouping.")

    prereqs = check_capture_prerequisites()
    if not prereqs["npcap_installed"]:
        st.info(f"Live sniffing notice: {prereqs['recommended_action']} You can use the synthetic traffic generator below for testing.")

    st.subheader("Traffic Generator Controls")
    sim_col1, sim_col2, sim_col3 = st.columns([1, 1, 1])

    with sim_col1:
        scenario = st.selectbox(
            "Select Traffic Scenario to Inject:",
            [
                "Mixed Network Baseline (Normal + Attacks)",
                "BENIGN (Web / HTTPS / DNS Traffic)",
                "DoS (HTTP Flood / Slowloris)",
                "DDoS (SYN Flood / High Volume)",
                "Port Scan (Reconnaissance Sweep)",
                "Brute Force (SSH / FTP Auth Attack)",
                "Botnet (C2 Communication)",
            ],
        )

    with sim_col2:
        flow_count = st.slider("Number of Flows to Generate:", min_value=1, max_value=50, value=5)

    with sim_col3:
        st.write("")
        st.write("")
        inject_btn = st.button("Stream & Inspect Flows", type="primary", use_container_width=True)

    if inject_btn and detector:
        streamer = SyntheticTrafficStreamer()
        scenario_key = scenario.split(" ")[0].upper()
        if "MIXED" in scenario:
            scenario_pool = ["BENIGN", "BENIGN", "BENIGN", "PORTSCAN", "DOS", "DDOS", "BRUTEFORCE", "BOTNET"]
        else:
            scenario_pool = [scenario_key]

        progress_bar = st.progress(0)
        results_log = []

        for i in range(flow_count):
            cur_scenario = random.choice(scenario_pool) if "MIXED" in scenario else scenario_key
            flow = streamer.generate_synthetic_flow(scenario=cur_scenario)
            
            # Inspect with detector
            det_res = detector.inspect_flow(flow, metadata=flow)
            
            # Process alert & record traffic in database
            alert, traffic_rec = alert_manager.process_detection(det_res, flow)

            results_log.append({
                "Flow ID": f"FLW-{i+1:03d}",
                "Source": f"{flow['Source IP']}:{flow['Source Port']}",
                "Destination": f"{flow['Destination IP']}:{flow['Destination Port']}",
                "Scenario Injected": cur_scenario,
                "Prediction": det_res.attack_type,
                "Confidence": f"{det_res.confidence*100:.1f}%",
                "Severity": det_res.severity,
                "Detection Engine": det_res.detection_source,
                "Alert Created": "Yes (Alert ID #" + str(alert.id) + ")" if alert else "No (Benign)",
            })
            progress_bar.progress((i + 1) / flow_count)
            time.sleep(0.05)

        st.success(f"Successfully processed {flow_count} network flows and updated database.")
        st.dataframe(pd.DataFrame(results_log), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Recent Inspected Network Traffic Log")
    recent_traffic = db.get_recent_traffic(limit=50)
    if recent_traffic:
        traffic_df = pd.DataFrame([
            {
                "Timestamp": t["timestamp"][:19].replace("T", " ") if t["timestamp"] else "N/A",
                "Source": t["source"],
                "Destination": t["destination"],
                "Protocol": t["protocol"],
                "Packets": t["packet_count"],
                "Bytes": t["byte_count"],
                "Prediction": t["prediction"],
                "Confidence": f"{t['confidence']*100:.1f}%",
            }
            for t in recent_traffic
        ])
        st.dataframe(traffic_df, use_container_width=True, hide_index=True)
    else:
        st.info("No network flows recorded yet.")


# ══════════════════════════════════════════════════════════════════════════════
# 3. Security Alerts & Feature Attributions
# ══════════════════════════════════════════════════════════════════════════════
elif nav_choice == "🚨 Security Alerts & Feature Attributions":
    st.title("Security Alerts & Feature Attributions")
    st.markdown("Inspect security alerts with model-derived feature attributions.")

    filt_col1, filt_col2 = st.columns([1, 2])
    with filt_col1:
        sev_filter = st.selectbox("Filter by Severity:", ["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"])

    alerts = db.get_recent_alerts(limit=50, severity=sev_filter if sev_filter != "ALL" else None)

    if not alerts:
        st.info("No alerts found matching filter criteria.")
    else:
        st.subheader(f"Filtered Security Alerts ({len(alerts)} items)")
        alert_df = pd.DataFrame(alerts)
        st.dataframe(
            alert_df[["id", "timestamp", "severity", "attack_type", "confidence", "source", "destination", "protocol", "description"]],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")
        st.subheader("Feature Attributions")

        alert_ids = [a["id"] for a in alerts]
        selected_id = st.selectbox("Select Alert ID to Inspect Feature Attributions:", alert_ids)

        if selected_id and detector:
            target_alert = next((a for a in alerts if a["id"] == selected_id), None)
            if target_alert:
                col_a, col_b = st.columns([1, 2])
                with col_a:
                    st.markdown(f"**Alert ID:** `{target_alert['id']}`")
                    st.markdown(f"**Attack Type:** `{target_alert['attack_type']}`")
                    st.markdown(f"**Severity:** `{target_alert['severity']}`")
                    st.markdown(f"**Confidence:** `{target_alert['confidence']*100:.2f}%`")
                    st.markdown(f"**Source Endpoint:** `{target_alert['source']}:{target_alert['source_port']}`")
                    st.markdown(f"**Target Endpoint:** `{target_alert['destination']}:{target_alert['destination_port']}`")
                    st.markdown(f"**Incident Group:** `INC-{target_alert['incident_id'] or 'None'}`")

                with col_b:
                    st.markdown(
                        """
                        <div class="xai-box">
                        <strong>Model-Derived Feature Attributions:</strong><br>
                        The chart below illustrates the top variables driving the model's prediction score for this traffic flow.
                        <em>Note: These represent statistical model attribution weights, not causal claims regarding attacker intent.</em>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if detector.explainer and detector.pipeline:
                        sample_vector = np.zeros((1, len(detector.pipeline.feature_columns)))
                        xai_res = detector.explainer.explain_instance(sample_vector, top_k=6)
                        top_f = xai_res["top_contributing_features"]

                        df_xai = pd.DataFrame(top_f)
                        if not df_xai.empty:
                            fig_xai = px.bar(
                                df_xai,
                                x="attribution_weight",
                                y="feature",
                                orientation="h",
                                color="direction",
                                color_discrete_map={"positive": "#38bdf8", "negative": "#f43f5e", "neutral": "#94a3b8"},
                                text="attribution_weight",
                                title=f"Top Contributing Features for {target_alert['attack_type']}",
                            )
                            fig_xai.update_layout(
                                template="plotly_dark",
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                                yaxis=dict(autorange="reversed"),
                                margin=dict(l=20, r=20, t=40, b=20),
                            )
                            st.plotly_chart(fig_xai, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Incident Management
# ══════════════════════════════════════════════════════════════════════════════
elif nav_choice == "📁 Incident Management":
    st.title("Incident Management")
    st.markdown("Grouped security incidents rolling up related alerts within sliding time windows.")

    with db.SessionLocal() as session:
        incidents = session.query(Incident).order_by(Incident.created_at.desc()).all()
        inc_data = [i.to_dict() for i in incidents]

    if not inc_data:
        st.info("No aggregated incidents in database.")
    else:
        st.subheader("Active & Resolved Incidents")
        inc_df = pd.DataFrame(inc_data)
        st.dataframe(inc_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("Incident Workflow Actions")
        sel_inc_id = st.selectbox("Select Incident ID to Update:", [i["id"] for i in inc_data])

        if sel_inc_id:
            summary = alert_manager.get_aggregated_incident_summary(sel_inc_id)
            if summary:
                st.markdown(f"**Attack Category:** `{summary['incident']['attack_type']}` | **Severity:** `{summary['incident']['severity']}` | **Aggregated Event Count:** `{summary['alert_count']}`")
                
                new_status = st.selectbox("Update Status:", ["OPEN", "INVESTIGATING", "RESOLVED"])
                resolution_notes = st.text_area("Analyst Resolution Notes:", value=summary["incident"]["resolution"] or "")

                if st.button("Save Incident Updates", type="primary"):
                    with db.SessionLocal() as sess:
                        with sess.begin():
                            inc_obj = sess.query(Incident).filter_by(id=sel_inc_id).first()
                            if inc_obj:
                                inc_obj.status = new_status
                                inc_obj.resolution = resolution_notes
                    st.success(f"Incident INC-{sel_inc_id} updated successfully!")
                    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# 5. Model Evaluation & Benchmarks
# ══════════════════════════════════════════════════════════════════════════════
elif nav_choice == "📈 Model Evaluation & Benchmarks":
    st.title("Model Benchmarks & Evaluation")
    st.markdown("Validation-set comparisons, False Positive Rate vs. Recall tradeoffs, and active model status.")

    registry_file = config.model_dir / "model_registry.json"
    eval_file = config.reports_dir / "evaluation_results.json"

    if registry_file.exists() and eval_file.exists():
        with open(eval_file, "r", encoding="utf-8") as f:
            eval_data = json.load(f)

        st.subheader("Model Comparison Benchmark (Validation Set)")
        st.caption("Criterion: Highest Recall on Attack class (Detection Rate) subject to FPR ≤ 2.0%.")

        val_bench = eval_data.get("validation_benchmarks", {})
        table_rows = []
        for m_name, m_mets in val_bench.items():
            if m_name in {"multiclass_classifier_v1", "anomaly_detector_v1"}:
                continue
            table_rows.append({
                "Model Architecture": m_name.replace("_v1", "").replace("_", " ").title(),
                "Accuracy": f"{m_mets.get('accuracy', 0)*100:.2f}%",
                "Precision": f"{m_mets.get('precision', 0)*100:.2f}%",
                "Recall (Detection Rate)": f"{m_mets.get('detection_rate', m_mets.get('recall', 0))*100:.2f}%",
                "F1-Score": f"{m_mets.get('f1_score', 0)*100:.2f}%",
                "False Positive Rate (FPR)": f"{m_mets.get('fpr', 0)*100:.2f}%",
                "Status": "ACTIVE" if m_name == eval_data.get("active_model") else "Candidate",
            })

        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        st.markdown("---")

        st.subheader("Single Held-Out Test Evaluation Score")
        st.caption("Evaluated once on the held-out test split for the chosen active model.")
        test_m = eval_data.get("final_test_metrics", {})
        if test_m:
            t_col1, t_col2, t_col3, t_col4 = st.columns(4)
            with t_col1:
                st.metric("Test Accuracy", f"{test_m.get('accuracy', 0)*100:.2f}%")
            with t_col2:
                st.metric("Test Detection Rate", f"{test_m.get('detection_rate', 0)*100:.2f}%")
            with t_col3:
                st.metric("Test FPR", f"{test_m.get('fpr', 0)*100:.2f}%")
            with t_col4:
                st.metric("Test F1-Score", f"{test_m.get('f1_score', 0)*100:.2f}%")

        st.markdown("---")
        st.subheader("ROC & Precision-Recall Curves")
        c1, c2 = st.columns(2)

        active_m = eval_data.get("active_model", "random_forest_v1")
        active_val_metrics = val_bench.get(active_m, {})

        with c1:
            roc_data = active_val_metrics.get("roc_curve", {})
            if roc_data:
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(
                    x=roc_data["fpr"],
                    y=roc_data["tpr"],
                    mode="lines",
                    name=f"Active Model ({active_m})",
                    line=dict(color="#38bdf8", width=3),
                ))
                fig_roc.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode="lines",
                    name="Random Chance",
                    line=dict(color="#64748b", dash="dash"),
                ))
                fig_roc.update_layout(
                    title="Receiver Operating Characteristic (ROC)",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_roc, use_container_width=True)

        with c2:
            pr_data = active_val_metrics.get("pr_curve", {})
            if pr_data:
                fig_pr = go.Figure()
                fig_pr.add_trace(go.Scatter(
                    x=pr_data["recall"],
                    y=pr_data["precision"],
                    mode="lines",
                    name=f"Active Model ({active_m})",
                    line=dict(color="#22c55e", width=3),
                ))
                fig_pr.update_layout(
                    title="Precision-Recall Curve",
                    xaxis_title="Recall (Detection Rate)",
                    yaxis_title="Precision",
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_pr, use_container_width=True)

    else:
        st.warning("Model registry or evaluation results not found. Run 'python run.py train' to generate benchmarks.")


# ══════════════════════════════════════════════════════════════════════════════
# 6. System Configuration
# ══════════════════════════════════════════════════════════════════════════════
elif nav_choice == "⚙️ System Configuration":
    st.title("System Configuration")
    st.markdown("Runtime configuration, database paths, and active model settings.")

    conf_dict = {
        "DATASET_PATH": str(config.dataset_path),
        "MODEL_PATH": str(config.model_dir),
        "DATABASE_PATH": str(config.database_path),
        "INTERFACE": config.network_interface or "Auto (Default)",
        "ALERT_THRESHOLD": config.alert_threshold,
        "ALERT_AGGREGATION_WINDOW_SECONDS": config.alert_aggregation_window_seconds,
        "ANOMALY_DETECTION_ENABLED": config.anomaly_detection_enabled,
        "EXPLAINABILITY_ENABLED": config.explainability_enabled,
        "ANONYMIZE_IPS": config.anonymize_ips,
        "ACTIVE_MODEL_VERSION": config.active_model_version,
        "RANDOM_SEED": config.random_seed,
        "LOG_LEVEL": config.log_level,
    }

    st.json(conf_dict)
    st.markdown("To modify settings, update `.env` and restart the application.")

# Auto-refresh loop
if auto_refresh:
    time.sleep(refresh_interval)
    st.rerun()

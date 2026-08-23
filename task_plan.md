# Task Plan: AI-Powered Network Intrusion Detection System (NIDS) v2

## System Overview & Objectives
Build a production-grade, modular, reproducible, explainable, AI-powered Network Intrusion Detection System (NIDS) following the v2 specification:
- Real-time / PCAP / Dataset flow extraction and behavioral feature engineering (TLS/metadata safe).
- Preprocessing pipeline with strict test-set leakage guards and infinite/NaN value handling.
- Parallel Detection: Supervised Classifier (Binary + Multiclass) + Anomaly Detector (Isolation Forest on Benign traffic).
- Risk scoring & exact Alert severity mapping (CRITICAL, HIGH, MEDIUM, LOW).
- Explainable AI (XAI) feature attribution layer (tree importance & SHAP attributions).
- Alert Engine with deduplication & aggregation into incidents with foreign-key relational schema.
- Relational SQLite database with indexed queries & optional IP anonymization.
- SOC-grade interactive Streamlit dashboard with real-time monitoring, alert investigation, XAI visualization, model performance analysis, and incident management.
- CLI interface (`run.py`) supporting `preprocess`, `train`, `evaluate`, `predict`, `dashboard`, `monitor`.
- Research experiments & automated test suite with sample dataset fixtures.

## Phase Breakdown

### Phase 1: Environment Setup, Configuration & Planning <!-- id: 0 -->
- [x] Initialize planning files (`task_plan.md`, `findings.md`, `progress.md`)
- [x] Confirm dependency installation (Streamlit, XGBoost, Scikit-Learn, Scapy, Plotly, Pytest, SHAP, etc.)
- [x] Create `.env.example` and `src/config.py` with all 12 configurable environment parameters
- [x] Create `src/logger.py` with rotating file handlers and credential/payload sanitization
- [x] Create `requirements.txt` (pinned versions) and `requirements-dev.txt`

### Phase 2: Database Schema & Relational Models <!-- id: 1 -->
- [x] Implement `src/database.py` with relational schema (`alerts`, `traffic`, `models`, `incidents`)
- [x] Add foreign key constraints (`alerts.incident_id -> incidents.id`, `alerts.model_id -> models.id`, `traffic.model_id -> models.id`)
- [x] Add indices on `alerts.timestamp`, `alerts.severity`, `traffic.timestamp`
- [x] Implement optional `ANONYMIZE_IPS` hashing/truncation utility
- [x] Add helper CRUD queries for dashboard & alert engine

### Phase 3: Dataset Ingestion, Fixtures & Feature Pipeline <!-- id: 2 -->
- [x] Create realistic multi-class sample fixture dataset in `tests/fixtures/sample_cicids2017.csv`
- [x] Implement `src/data_loader.py` for CICIDS2017 and generic flow datasets
- [x] Implement `src/preprocessing.py` (missing/infinite handling, duplicate removal, scaling, encoding, leakage guard)
- [x] Implement `src/feature_engineering.py` (derived rates, packet sizes, flow statistics, metadata only)
- [x] Implement `src/feature_selection.py` (mutual info / ANOVA / tree-based selectors)
- [x] Ensure pipeline artifact persistence (`preprocessing_pipeline_v1.pkl`)

### Phase 4: Machine Learning & Anomaly Detection Engines <!-- id: 3 -->
- [x] Implement `src/train.py` for Baseline (Logistic Regression, Decision Tree) and Main models (Random Forest, XGBoost, MLP / SVM)
- [x] Implement `src/anomaly_detector.py` (Isolation Forest / One-Class SVM trained strictly on BENIGN flows)
- [x] Implement `src/evaluate.py` calculating Detection Rate (Recall on ATTACK), Precision, Recall, F1, FPR, FNR, ROC-AUC, PR Curves, Confusion Matrix
- [x] Implement `active_model.json` and `model_registry.json` model versioning & metadata storage
- [x] Implement `src/predict.py` and `src/detector.py` orchestrating parallel detection & multiclass routing

### Phase 5: Explainability Layer (XAI) <!-- id: 4 -->
- [x] Implement `src/explainability.py` providing top feature attributions per prediction (SHAP + tree feature contributions)
- [x] Ensure non-causal attribution labeling ("model-derived feature attributions")

### Phase 6: Packet Capture, Flow Processing & Alert Engine <!-- id: 5 -->
- [x] Implement `src/packet_capture.py` (Scapy sniffer + offline PCAP reader + synthetic live traffic generator for non-root/admin demo)
- [x] Implement `src/flow_processor.py` (bidirectional flow reconstruction from packet streams)
- [x] Implement `src/alert_manager.py` with exact severity mapping rules, deduplication, and sliding-window incident aggregation

### Phase 7: Real-Time SOC Security Dashboard <!-- id: 6 -->
- [x] Implement `dashboard/app.py` using Streamlit
- [x] Build SOC Overview page (live traffic counter, attack distribution, severity gauge, detection rate)
- [x] Build Traffic Monitoring & Live Inspector with interactive Plotly graphs
- [x] Build Alert Management & XAI Deep Dive view
- [x] Build Incident Resolution & Investigation view
- [x] Build Model Performance & Comparison benchmark view (ROC/PR curves, confusion matrices, feature importance)
- [x] Build Live Capture / Traffic Simulation control panel

### Phase 8: CLI Interface, Testing & Verification <!-- id: 7 -->
- [x] Implement `run.py` CLI (`preprocess`, `train`, `evaluate`, `predict`, `dashboard`, `monitor`) with robust error handling
- [x] Write unit & integration test suite under `tests/` covering preprocessing, feature engineering, models, alerts, database, and XAI (>80% coverage)
- [x] Run automated pytest suite to verify all components (16 passing tests)

### Phase 9: Research Experiments, Reports & Documentation <!-- id: 8 -->
- [x] Conduct the 7 research experiments and document answers to the 8 research questions in `reports/research_report.md`
- [x] Generate comprehensive `reports/` artifacts (evaluation metrics, plots, latency benchmarks)
- [x] Write full `README.md` with installation, dataset instructions, architecture, reproducibility notes, and Npcap/privilege notices

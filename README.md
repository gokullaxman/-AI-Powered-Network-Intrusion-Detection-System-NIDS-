# Network Intrusion Detection System (NIDS)

A machine learning-based Network Intrusion Detection System (NIDS) built in Python. The system processes network flow metadata to detect malicious network activity using a dual-branch pipeline: supervised classifiers (Random Forest, XGBoost, MLP, Decision Tree, Logistic Regression) run in parallel with an unsupervised Isolation Forest anomaly detector. Flows flagged as suspicious are classified into specific attack categories (DoS, DDoS, Port Scan, Brute Force, Botnet, Infiltration), analyzed with SHAP feature attributions, and logged to an SQLite database with sliding-window alert deduplication and an interactive Streamlit dashboard.

---

## Architecture Overview

```text
                     NETWORK TRAFFIC
                            |
                 +----------+----------+
                 |                     |
                 v                     v
           PCAP / Dataset       Live / Synthetic Traffic
                 |                     |
                 +----------+----------+
                            |
                            v
                  PACKET / FLOW PARSER (src/packet_capture.py, src/flow_processor.py)
                            |
                            v
                    FEATURE EXTRACTION (src/feature_engineering.py)
                            |
                            v
                  DATA PREPROCESSING (src/preprocessing.py)
                 (saved pipeline, applied identically at inference)
                            |
                            v
                    FEATURE SELECTION (src/feature_selection.py)
                            |
                            v
               +------------+------------+
               |                         |
               v                         v
      SUPERVISED CLASSIFIER      ANOMALY DETECTOR (src/anomaly_detector.py)
      (BENIGN vs ATTACK)     (flags unseen deviation)
               |                         |
               +------------+------------+
                            |
                            v (if non-benign detected by either)
                   ATTACK CLASSIFIER (src/train.py, src/detector.py)
                 (multiclass: DoS, DDoS, Port Scan, Brute Force, etc.)
                            |
                            v
               RISK / CONFIDENCE SCORE (src/detector.py)
                            |
                            v
                  EXPLAINABILITY LAYER (src/explainability.py)
               (SHAP & top contributing features per prediction)
                            |
                            v
                   ALERT GENERATION (src/alert_manager.py)
                 (deduplication + sliding-window incident aggregation)
                            |
                 +----------+----------+
                 |                     |
                 v                     v
             DATABASE              DASHBOARD
         (src/database.py)     (dashboard/app.py)
                 |                     |
                 +----------+----------+
                            |
                            v
                   SECURITY REPORTS (reports/)
```

---

## Project Structure

```text
network-ids/
├── data/
│   ├── raw/                  # Raw dataset files (e.g. CICIDS2017.csv)
│   ├── processed/            # Cleaned and engineered dataset outputs
│   └── nids.db               # SQLite database (auto-generated at runtime)
├── models/
│   ├── active_model.json     # Pointer to active model and test evaluation metrics
│   └── model_registry.json   # Full registry of trained models and metadata
├── src/
│   ├── __init__.py
│   ├── config.py             # Configuration loader from environment variables
│   ├── logger.py             # Rotating file and console logging
│   ├── data_loader.py        # Dataset loading, column standardization, label mapping
│   ├── preprocessing.py      # Imputation, scaling, and leakage-free dataset splitting
│   ├── feature_engineering.py# Derived flow rates, byte ratios, and timing dynamics
│   ├── feature_selection.py  # ANOVA F-score, Mutual Information, and tree importance
│   ├── train.py              # Supervised, multiclass, and anomaly model training
│   ├── evaluate.py           # Evaluation metrics, ROC/PR curves, and reports
│   ├── detector.py           # Real-time inference coordinator
│   ├── predict.py            # CLI prediction interface for flows and CSV files
│   ├── explainability.py     # SHAP feature attribution explainer
│   ├── packet_capture.py     # Live sniffing (Scapy) and synthetic flow generation
│   ├── flow_processor.py     # 5-tuple bidirectional flow aggregation
│   ├── alert_manager.py      # Alert creation, deduplication, and incident rollup
│   └── database.py           # SQLAlchemy SQLite schema, indices, and CRUD
├── dashboard/
│   └── app.py                # Streamlit monitoring and incident management dashboard
├── tests/
│   ├── fixtures/             # 4,000-row balanced sample dataset fixture
│   ├── conftest.py
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   ├── test_models.py
│   ├── test_detector_alerts.py
│   └── test_explainability_selection.py
├── reports/
│   ├── evaluation_results.json
│   └── research_report.md    # Experimental evaluation and research findings
├── requirements.txt          # Python runtime dependencies
├── requirements-dev.txt      # Testing and development dependencies
├── .env.example              # Environment configuration template
├── .gitignore
├── LICENSE
├── README.md
└── run.py                    # Unified CLI entry point
```

---

## Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/gokullaxman/-AI-Powered-Network-Intrusion-Detection-System-NIDS-.git
cd -AI-Powered-Network-Intrusion-Detection-System-NIDS-
```

### 2. Create and Activate a Virtual Environment
```bash
# On Linux / macOS:
python3 -m venv venv
source venv/bin/activate

# On Windows:
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to create your local `.env`:
```bash
# On Linux / macOS:
cp .env.example .env

# On Windows (PowerShell):
Copy-Item .env.example .env
```

Configuration variables explained:
- `DATASET_PATH`: Path to the raw CSV dataset (default: `data/raw/CICIDS2017.csv`).
- `MODEL_PATH`: Directory where trained model artifacts and registry are stored (default: `models/`).
- `DATABASE_PATH`: SQLite database file location (default: `data/nids.db`).
- `INTERFACE`: Network interface name for live packet sniffing (default: `None` / auto-detect).
- `ALERT_THRESHOLD`: Minimum confidence threshold (0.0–1.0) required to trigger a security alert (default: `0.75`).
- `ALERT_AGGREGATION_WINDOW_SECONDS`: Time window in seconds to roll up related alerts into a single incident (default: `60`).
- `ANOMALY_DETECTION_ENABLED`: Enable/disable the unsupervised Isolation Forest anomaly detection branch (default: `True`).
- `EXPLAINABILITY_ENABLED`: Enable/disable SHAP feature attribution generation for alerts (default: `True`).
- `ANONYMIZE_IPS`: When `True`, anonymizes source/destination IP addresses before database storage (default: `False`).
- `ANONYMIZE_SALT`: Salt string used for cryptographic hash-based IP anonymization.
- `ACTIVE_MODEL_VERSION`: Default model architecture pointer (default: `random_forest_v1`).
- `RANDOM_SEED`: Random seed for reproducibility across all data splits and model initializations (default: `42`).
- `LOG_LEVEL`: Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) (default: `INFO`).

---

## How to Run

The system is managed through the unified `run.py` CLI:

### 1. Preprocess Dataset
Loads raw traffic data, derives behavioral features, fits the preprocessing pipeline strictly on the training split, and saves the transformer:
```bash
python run.py preprocess
# Optional: limit rows for quick verification
python run.py preprocess --limit 500
```

### 2. Train Models
Trains baseline models (Logistic Regression, Decision Tree), main classifiers (Random Forest, XGBoost, MLP), multiclass classifier, and Isolation Forest. Benchmarks each model on validation data, selects the best active model, evaluates it once on the held-out test split, and registers it in the database:
```bash
python run.py train
# Optional: train on a subset of rows
python run.py train --limit 500
```

### 3. View Validation Benchmarks
Displays a formatted comparison table of all candidate models evaluated on the validation dataset:
```bash
python run.py evaluate
```

### 4. Run Predictions
Inspect a single sample flow (with SHAP feature attributions printed to the console) or run batch inference on a CSV file:
```bash
# Single flow sample inspection:
python run.py predict

# Batch CSV inference:
python run.py predict --file data/raw/CICIDS2017.csv --limit 50 --output predictions.csv
```

### 5. Launch the Dashboard
Starts the interactive Streamlit dashboard on `http://localhost:8501`:
```bash
python run.py dashboard
# Specify a custom port:
python run.py dashboard --port 8501
```

Dashboard tabs include:
1. **Overview**: Key metrics (total flows, benign/attack counts, active alerts, incidents), attack type distribution pie chart, severity breakdown bar chart, and recent alert feed.
2. **Real-Time Traffic & Simulation**: Stream and inspect synthetic or live network traffic with preset scenario injection (DoS, DDoS, Port Scan, Brute Force, Botnet, Benign).
3. **Security Alerts & Feature Attributions**: Filterable alerts table and deep-dive SHAP feature attribution bar charts.
4. **Incident Management**: Incident rollup view with workflow actions (Open, Investigating, Resolved) and analyst note logging.
5. **Model Evaluation & Benchmarks**: Validation benchmark comparison tables, test split metrics, and interactive ROC / Precision-Recall curves.
6. **System Configuration**: Active runtime parameters, database paths, and active model status.

### 6. Real-Time Monitor
Runs a terminal-based traffic monitoring loop that generates network flows, classifies threats, and logs alerts in real time:
```bash
python run.py monitor --duration 15
```

---

## Packet Capture & Synthetic Mode

- **Live Capture**: Uses Scapy to sniff raw packets from local interfaces. On Windows, this requires [Npcap](https://npcap.com/#download) installed in WinPcap-compatible mode and an elevated command prompt. On Linux/macOS, root privileges (`sudo`) are required.
- **Synthetic Traffic Generator**: For environments where administrative privileges or packet capture drivers are unavailable, the system includes `SyntheticTrafficStreamer` (in `src/packet_capture.py`). It generates realistic flow records for all attack scenarios and benign traffic, allowing full execution of detection, alerting, and dashboard workflows without elevated permissions.

---

## Model Evaluation Results

All models were evaluated on the held-out **Validation Split** under identical conditions (`RANDOM_SEED=42`):

| Model Architecture | Accuracy | Precision | Detection Rate (Recall on Attack) | F1-Score | False Positive Rate (FPR) | Status |
|---|---|---|---|---|---|---|
| **Logistic Regression** (Baseline) | 99.17% | 99.39% | 99.09% | 99.24% | 0.74% | Evaluated |
| **Decision Tree** (Baseline) | 98.33% | 98.78% | 98.18% | 98.48% | 1.48% | Evaluated |
| **Random Forest** (Main) | **99.83%** | **100.00%** | **99.70%** | **99.85%** | **0.00%** | **ACTIVE (Selected)** |
| **XGBoost** (Main) | 99.67% | 99.70% | 99.70% | 99.70% | 0.37% | Benchmark |
| **Multi-Layer Perceptron (MLP)** | 99.17% | 99.39% | 99.09% | 99.24% | 0.74% | Benchmark |

*Active Model Selection Rule*: Highest Detection Rate on the attack class subject to FPR ≤ 2.0%. Random Forest was selected as the active model and scored 99.70% Detection Rate with 0.00% FPR on validation data.

---

## Automated Testing

The project includes an automated test suite verifying data loading, column normalization, label encoding, leakage-free splitting, derived feature calculation, model training, anomaly detection scoring, alert severity mapping, and SHAP explainability:

```bash
pytest tests/ -v
```

---

## Ethical & Defensive Use Notice

This software is developed exclusively for defensive network security monitoring, academic research, and educational purposes. It contains no offensive capabilities. Ensure proper authorization before monitoring traffic on any physical network.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

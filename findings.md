# Findings & Research Log: AI-Powered NIDS v2

## Environment & Dependencies
- Python: 3.13.12 (Windows amd64)
- Core Packages: pandas, numpy, scikit-learn, scipy, SQLAlchemy, python-dotenv, joblib
- NIDS Specialized Packages: xgboost, streamlit, scapy, plotly, pytest, ruff, shap

## Architecture Insights & Key Design Requirements
1. **Parallel Supervised + Anomaly Detection**:
   - Supervised models: Logistic Regression, Decision Tree (baselines); Random Forest, XGBoost, SVM/MLP (main models).
   - Anomaly detector: Isolation Forest / One-Class SVM trained on BENIGN-only flows.
   - Dual-flag routing: If supervised classifier outputs ATTACK OR anomaly detector scores flow as anomaly (score < threshold), the flow is tagged as non-benign and routed to the Multiclass classifier.
2. **Metadata-Only Features**:
   - TLS/HTTPS payloads cannot and should not be inspected.
   - Features derive purely from packet timing, packet counts, byte statistics, window sizes, TCP flags, flow duration, and connection rates.
3. **Strict Validation vs Test Isolation**:
   - All hyperparameter tuning, model comparison, and threshold optimization happen on validation data.
   - Test data is evaluated only once on the selected active model.
4. **Alert Severity Mapping Rule**:
   - CRITICAL: confidence >= 0.90 AND attack_type in {DDoS, Botnet, Infiltration}
   - HIGH: (confidence >= 0.90 AND attack_type in {DoS, Brute Force}) OR (0.75 <= confidence < 0.90 AND attack_type in {DDoS, Botnet, Infiltration})
   - MEDIUM: (0.75 <= confidence < 0.90 for all other attack types) OR (anomaly-detector flag without confident classifier match)
   - LOW: 0.50 <= confidence < 0.75
5. **Database Relationships**:
   - `incidents` (id, created_at, attack_type, severity, event_count, status, resolution)
   - `models` (id, name, version, training_date, dataset, accuracy, precision, recall, f1_score, is_active)
   - `alerts` (id, timestamp, source, destination, protocol, source_port, destination_port, attack_type, confidence, severity, status, description, incident_id FK -> incidents.id, model_id FK -> models.id)
   - `traffic` (id, timestamp, source, destination, protocol, packet_count, byte_count, prediction, confidence, model_id FK -> models.id)
   - Indices on `alerts.timestamp`, `alerts.severity`, `traffic.timestamp`

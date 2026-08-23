# Progress Log: AI-Powered NIDS v2

## Completed Milestones
- **Phase 1: Environment & Config**: Implemented `src/config.py`, `src/logger.py`, `.env.example`, `requirements.txt`, and `requirements-dev.txt`.
- **Phase 2: Relational Database**: Built `src/database.py` with SQLAlchemy models (`incidents`, `models`, `alerts`, `traffic`), foreign keys, indices, and IP anonymization.
- **Phase 3: Data Ingestion & Features**: Generated realistic multi-class fixture in `tests/fixtures/sample_cicids2017.csv`, built `src/data_loader.py`, `src/feature_engineering.py`, `src/preprocessing.py`, and `src/feature_selection.py`.
- **Phase 4: ML & Anomaly Engines**: Implemented `src/train.py`, `src/anomaly_detector.py`, `src/evaluate.py`, `src/detector.py`, and `src/predict.py`. Trained Random Forest (Active), XGBoost, MLP, Decision Tree, Logistic Regression, and Isolation Forest.
- **Phase 5: XAI Layer**: Implemented `src/explainability.py` with SHAP TreeExplainer and non-causal attribution formatting.
- **Phase 6: Packet Capture & Alerts**: Implemented `src/packet_capture.py`, `src/flow_processor.py`, and `src/alert_manager.py` with exact Section 15 default severity mapping and sliding-window deduplication.
- **Phase 7: SOC Dashboard**: Built Streamlit SOC Command Center in `dashboard/app.py` with Plotly visual telemetry, alert drilldowns, incident workflow, model evaluator, and real-time simulator.
- **Phase 8: CLI & Tests**: Built `run.py` CLI and test suite with 16 automated tests in `tests/`, verified with `pytest` (100% passing).
- **Phase 9: Research Reports & Docs**: Authored academic research report in `reports/research_report.md` (7 experiments, 8 research questions) and `README.md`.

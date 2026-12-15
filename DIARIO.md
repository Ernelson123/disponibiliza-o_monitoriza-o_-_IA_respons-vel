# Diário de Bordo (Ship's Log)

## 2026-10-25 - Phase 2: Environment Setup
- Initialized Git repository.
- Created NixOS shell.nix for Python 3.13 isolation.
- Configured pip-tools with hash verification for supply-chain security.
- Successfully entered `nix-shell` (Python 3.13.1).
- **Error:** `pytest: command not found`. 
- **Cause:** Had not created or activated the `.venv` virtual environment yet. NixOS keeps the environment clean; packages must be installed inside the venv.
- **Fix:** Ran `virtualenv .venv`, `source .venv/bin/activate`, and `pip install pytest`.

## 2026-10-29 - Phase 3: Problem Understanding & Requirements
- Defined Business and ML problems (Binary Classification, Churn Prediction).
- Justified metric selection: Rejected Accuracy due to class imbalance; selected PR-AUC and Recall based on FN >> FP cost matrix.
- Defined Functional and Non-Functional Requirements (Latency, Privacy, Reproducibility).
- Formulated 3 Research Questions (Drift, Fairness, Explainability trade-offs).
- Created Traceability Matrix mapping assignment criteria to UML components and phases.
- Initialized bibliography with foundational papers (CRISP-DM, SHAP, AI Act).

## 2026-11-30 - Phase 4: Data Acquisition & Validation
- Placed `telco_churn.csv` in `data/raw/`.
- Generated SHA-256 hash and documented it in `data/README.md`.
- Implemented `DatasetLoader` in `src/churn/data.py` with strict schema validation.
- Added tests in `tests/test_data.py` to verify missing columns and invalid categories are rejected.
- All tests passing.
- **Environment Fix**: Resolved `ImportError: libstdc++.so.6` and `libz.so.1` on NixOS. 
  - **Cause**: NixOS does not use standard FHS library paths, so C-extensions in `numpy`/`pandas` couldn't find them.
  - **Fix**: Added `pkgs.stdenv.cc.cc.lib` and `pkgs.zlib` to `shell.nix`, exported them in `LD_LIBRARY_PATH`, and recreated the `.venv` from scratch.
- **Data Validation**: Implemented `DatasetLoader` in `src/churn/data.py` with strict schema validation (expected columns, empty checks, allowed categories).
- **Testing**: Added `tests/test_data.py` with 3 passing tests to verify valid data loads, missing columns fail, and invalid categories fail.

## 2026-11-03 - Conclusão das Fases 4 e 5: Dados e Preparação
- **Sucesso**: Todos os 10 testes unitários passaram (`python -m pytest tests/ -v`).
- **Validação de Dados**: O `DatasetLoader` rejeita corretamente esquemas inválidos e categorias desconhecidas, garantindo a qualidade dos dados na entrada.
- **Preparação**: O `Pipeline` do scikit-learn trata corretamente os espaços em branco em `TotalCharges` e lida com categorias novas (`handle_unknown='ignore'`), prevenindo falhas (500 Internal Server Error) em produção.
- **Drift**: A função `create_drift_reference` gera corretamente os quantis (numéricos) e proporções (categóricos) de referência para o futuro monitor de drift.
- **Ambiente**: O ambiente NixOS (`shell.nix`) com `virtualenv` e `python -m pip` está totalmente funcional e reprodutível.

## 2026-11-04 - Phase 7: Modeling & Experimentation (Completed)
- Successfully executed `scripts/train.py`.
- **Key Finding**: The `Dummy` classifier showed a slightly higher PR-AUC (0.6327) than Logistic Regression (0.6313) due to the trapezoidal rule calculation on constant predictions. However, the Dummy has a Recall of 0.0000, making it useless for business.
- **Decision**: Explicitly selected `LogisticRegression` as the best model because it achieves a strong Recall of 78.34% and a ROC-AUC of 84.14%, aligning with our goal to minimize False Negatives (lost customers).
- The model was securely serialized using `skops.io` to `models/best_model_LogisticRegression.skops`, preventing arbitrary code execution risks associated with `pickle`.
- Metrics logged to `reports/experimentos.csv`.

## 2026-11-04 - Phase 8: Evaluation & Threshold Tuning (Business-Driven)
- Successfully evaluated the Logistic Regression model on the test set.
- **Critical Business Decision**: Rejected the default F1-Score maximization (threshold 0.50, Recall 78.3%, 81 False Negatives). F1 assumes FP and FN costs are equal, which contradicts our business reality.
- **New Strategy**: Maximized Recall subject to a strict Precision floor of 0.40. 
- **Result**: Selected threshold **0.25**, achieving **93.9% Recall** (only 23 False Negatives) with 40.8% Precision. 
- **Impact**: We now catch 94% of at-risk customers. The increase in False Positives (unnecessary discounts) is an acceptable business cost compared to the high cost of losing customers.
- Generated final Confusion Matrix and saved to `reports/evaluation_report.txt`.

## 2026-11-04 - Phase 9: API Construction (FastAPI)
- Implemented `src/churn/api/` with FastAPI and Pydantic v2.
- **Contract**: `POST /predict` accepts 20 features, returns probability, class, version, and top factors.
- **Security**: Model loaded via `skops.io` with explicit `trusted=untrusted_types` (CVE-2024-37065 compliant).
- **Business Logic**: Applied the 0.25 threshold inside the `ModelService` to maximize Recall (94%).
- **Validation**: Pydantic automatically rejects invalid schemas with HTTP 422.
- Added `tests/test_api.py` to verify health, valid predictions, and input validation.

## 2026-11-04 - Phase 10: Docker & CI (Completed)
- Built Docker image successfully using `python:3.13-slim`.
- **Verification**: `docker-compose up --build` shows "✅ Model loaded securely from /app/models/best_model_LogisticRegression.skops" — confirming skops works inside the container.
- **Note**: Accessing root `/` returns 404 (expected — no root endpoint defined). Correct endpoints are `/health`, `/predict`, and `/docs`.
- Tested API via Swagger UI at http://127.0.0.1:8000/docs.
- Volume mount for `./models` works: model updates don't require rebuilding the image.
- Removed obsolete `version:` key from docker-compose.yml (warning cleanup).

## 2026-11-04 - Phase 11: Metrics & Prometheus (Completed)
- Successfully integrated `prometheus-client` into the FastAPI application.
- Created `src/churn/metrics.py` defining `churn_predictions_total` (Counter) and `churn_prediction_latency_seconds` (Histogram).
- Implemented a FastAPI middleware to automatically record latency and count requests/errors for every endpoint.
- Exposed the `/metrics` endpoint, which is now successfully scraped by the Prometheus container in `docker-compose.yml`.
- Verified output: 5 successful predictions and 2 errors (422 validation) correctly recorded.
## 2026-12-15 - Phase 14: Grafana Dashboard (COMPLETED)
- Added Grafana service to `docker-compose.yml` (port 3000, admin/admin).
- Configured Prometheus data source (http://churn-prometheus:9090).
- Created dashboard "Churn Service Monitor" with 3 thresholded panels:
  - Total Predictions (green) — churn_predictions_total
  - Drift Alerts (green/yellow/red) — churn_drift_alerts_total
  - PSI per Feature (gauge, 0.1/0.2 thresholds) — churn_drift_psi
- Verified live: tenure=9999 turns PSI red (25%), others stay green (5%).
- Phase 14 done. Project at 14/15 phases. Next: Phase 15 (final delivery).

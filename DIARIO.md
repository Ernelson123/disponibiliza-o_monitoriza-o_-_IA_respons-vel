# Diário de Bordo (Ship's Log)

## 2026-10-25 - Phase 2: Environment Setup
- Initialized Git repository.
- Created NixOS `shell.nix` for Python 3.13 isolation.
- Configured `pip-tools` with hash verification for supply-chain security.
- Successfully entered `nix-shell` (Python 3.13.1).
- **Error:** `pytest: command not found`.
- **Cause:** Had not created or activated the `.venv` virtual environment yet.
- **Fix:** Ran `virtualenv .venv`, `source .venv/bin/activate`, and `pip install pytest`.

## 2026-10-29 - Phase 3: Problem Understanding & Requirements
- Defined Business and ML problems (Binary Classification, Churn Prediction).
- Justified metric selection: Rejected Accuracy due to class imbalance; selected PR-AUC and Recall based on FN >> FP cost matrix.
- Defined Functional and Non-Functional Requirements (Latency, Privacy, Reproducibility).
- Formulated 3 Research Questions (Drift, Fairness, Explainability trade-offs).
- Created Traceability Matrix mapping assignment criteria to UML components and phases.
- Initialized bibliography (CRISP-DM, SHAP, AI Act).

## 2026-11-02 - Phase 4 & 5: Data Acquisition & Validation
- Placed `telco_churn.csv` in `data/raw/`.
- Generated SHA-256 hash and documented it in `data/README.md` (Data Card).
- Implemented `DatasetLoader` with strict schema validation.
- Added tests in `tests/test_data.py`. All tests passing.
- **Environment Fix**: Resolved `ImportError: libstdc++.so.6` / `libz.so.1` on NixOS by adding `pkgs.stdenv.cc.cc.lib` and `pkgs.zlib` to `shell.nix` and recreating the venv.

## 2026-11-03 - Conclusão das Fases 4 e 5
- **Sucesso**: 10 testes unitários a passar.
- **Validação**: `DatasetLoader` rejeita esquemas inválidos e categorias desconhecidas.
- **Preparação**: Pipeline trata espaços em branco em `TotalCharges` e categorias novas (`handle_unknown='ignore'`).
- **Drift**: `create_drift_reference` gera quantis e proporções de referência.
- **Ambiente**: NixOS + virtualenv reprodutível.

## 2026-11-04 - Phase 7: Modeling & Experimentation
- Executed `scripts/train.py`.
- **[CORRIGIDO 2026-12-29]** A entrada original afirmava que o Dummy tinha PR-AUC 0.6327 "superior" ao Logistic Regression por causa da regra do trapézio. Isso estava ERRADO. O valor correto do Dummy (strategy='prior') é PR-AUC = 0.2654, igual à prevalência de churn no teste. O Logistic Regression (0.6315) é claramente superior. A comparação original usava uma leitura incorreta da curva PR.
- **Decision**: LogisticRegression selected (Recall and ROC-AUC aligned with minimizing False Negatives).
- Model serialized with `skops.io` (no pickle).
- Metrics logged to `reports/experimentos.csv`.

## 2026-11-04 - Phase 8: Evaluation & Threshold Tuning
- **[CORRIGIDO 2026-12-29]** A entrada original escolhia threshold 0.25 afinado NO CONJUNTO DE TESTE (Recall 93.9%). Isso era data leakage metodológico e produzia métricas otimistas. Ver entrada 2026-12-24 (Phase 15d): o threshold passou a ser escolhido por validação cruzada no TREINO, com restrição de capacidade, resultando em 0.46.
- Rejected default F1 maximization (assumes FP=FN costs).

## 2026-11-04 - Phase 9: API Construction (FastAPI)
- Implemented `src/churn/api/` with FastAPI + Pydantic v2.
- **Contract**: POST /predict returns probability, class, version, top factors.
- **[CORRIGIDO 2026-12-29]** O carregamento original usava `trusted=get_untrusted_types(...)`, o que anulava a proteção do skops. Ver 2026-12-22 (Phase 15b): allowlist explícita.
- Explainability via coefficients (linear SHAP-equivalent).
- Pydantic rejects invalid schemas with 422.

## 2026-11-04 - Phase 10: Docker & CI
- Built image with `python:3.13-slim`.
- Verified skops loads inside container.
- Root `/` returns 404 (expected); correct endpoints /health, /predict, /docs.
- Removed obsolete `version:` key from compose.

## 2026-11-04 - Phase 11: Metrics & Prometheus
- Integrated prometheus-client; Counter + Histogram.
- Middleware records latency and counts requests/errors.
- /metrics scraped by Prometheus container.

## 2026-12-15 - Phase 14: Grafana Dashboard
- Added Grafana (port 3000); Prometheus datasource.
- Dashboard "Churn Service Monitor" with 3 panels.
- **[CORRIGIDO 2026-12-29]** O teste original usava tenure=9999, que agora é rejeitado pelo Pydantic (422). O drift passou a ser por janela (2026-12-26). O dashboard passou a ser provisionado por JSON.

## 2026-12-21 - Phase 15: External Code Review Received
- Reviewer rejected the PR: documentation claimed things the code did not do.
- Blocking issues: gender/SeniorCitizen not actually excluded; no fairness audit; "PSI/KS" was only q10/q90; skops trust-all; API accepted garbage; threshold tuned on test; uncalibrated probabilities; drift fired on normal data; clean clone failed; dashboard not versioned; README test count wrong; DIARIO Dummy PR-AUC wrong.

## 2026-12-22 - Phase 15a/b: Fairness + skops Allowlist
- Removed gender and SeniorCitizen from training features (kept for audit only). Retrained.
- Replaced skops trust-all with an explicit reviewed allowlist; added ModelSecurityError for unauthorized types (incl. numpy.dtype and TotalChargesConverter).

## 2026-12-23 - Phase 15c: Strict API Validation
- Pydantic Literal for all categoricals + numeric bounds (tenure 0-120, MonthlyCharges 0-1000).
- Absurd inputs now 422 at the boundary; rare-but-valid combos still handled by the model.
- Test suite grew to 32.

## 2026-12-24 - Phase 15d: Threshold via CV + Calibration + Realistic Cost
- Removed class_weight='balanced' (it inflated probabilities: mean 0.42 vs true 0.27). Now mean 0.268 vs 0.265 (calibrated).
- Threshold chosen by 5-fold out-of-fold CV on TRAIN only; test touched once.
- Cost model: FN=500, FP=20, retention r=0.30, team capacity=25%.
- Unconstrained cost pushed threshold to 0.05 (alert 73%, infeasible); capacity constraint yields 0.46 (alert ~26%).
- Test metrics: PR-AUC 0.6315, ROC-AUC 0.8408, Recall 0.607, Precision 0.610, Acc 0.793.

## 2026-12-26 - Phase 15e: Window Drift + Grafana Provisioning
- Drift now evaluated over a sliding window (DRIFT_WINDOW_SIZE), not per client; normal traffic no longer false-alerts.
- Dashboard exported to grafana/dashboards/churn_monitor.json + provisioning; loads automatically on clean clone.

## 2026-12-28 - Phase 15f: Reproducibility (Clean Clone)
- Makefile made POSIX-compatible (venv binaries, no `source`); added data-synthetic target.
- Pinned compose project name (name: churn-service) so image names are valid in any directory.
- Verified end-to-end on a fresh clone: setup -> data-synthetic -> train -> test (32) -> up.

## 2026-12-29 - Phase 15g: Error Handling + Docs Alignment
- 500 responses return a generic message; full detail logged server-side only.
- README and DIARIO aligned with code (threshold 0.46, 32 tests, window drift, cost assumptions, limitations).

## Phase 16 - Final Delivery (pending)
- Final report + defense preparation.
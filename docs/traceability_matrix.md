# Traceability Matrix
Mapping assignment evaluation criteria to actual project components, phases, and deliverables.

| Evaluation Criterion (Weight) | Project Component / Module | Project Phase | Evidence / Deliverable |
|---|---|---|---|
| **Enquadramento (10%)** | Conceptual & Business Logic | Phase 1, 3, 6 | `README.md`, `Project Decisions.md`, Business Cost Matrix (FN vs FP) |
| **Pesquisa Bibliográfica (10%)** | N/A (Conceptual) | Phase 3, 14 | Section 9 of Final Report (30+ references: CRISP-DM, SHAP, AI Act, GDPR, MLOps) |
| **Metodologia e Arquitetura (10%)** | System Architecture & Orchestration | Phase 3, 5, 10 | Architecture Diagram in `README.md`, `docker-compose.yml`, `prometheus.yml` |
| **Desenvolvimento Python (25%)** | Core Application Logic | Phase 2 to 13 | `src/churn/` (api, drift, metrics, preprocessing), `scripts/`, Clean code + `pytest` |
| **Experimentação (15%)** | Model Training & Evaluation | Phase 7, 8 | `scripts/train.py`, `scripts/evaluate.py`, `reports/experimentos.csv`, Threshold selection via CV on train (0.46) |
| **IA Responsável (10%)** | Ethics, Security & Monitoring | Phase 12, 13, 14 | `src/churn/drift.py` (Outlier Detection), Grafana Dashboard, Fairness by Exclusion, `skops.io` (Supply Chain Security), `data/README.md` (Data Governance) |
| **Reprodutibilidade (5%)** | CI/CD & Containerization | Phase 2, 10, 15 | `Dockerfile`, `docker-compose.yml`, `requirements.txt` (hashed), `.github/workflows/ci.yml` (Synthetic Data Generation) |
| **Apresentações (5%)** | Progress Tracking | Phase 6, 9, 14 | `DIARIO.md` (CRISP-DM Log), 3 Interim Session Reports, Live Demo |
| **Defesa Final (10%)** | Final Delivery & Validation | Phase 15 | Final PDF Report, Live Demo (Terminal + Grafana), Q&A Defense |
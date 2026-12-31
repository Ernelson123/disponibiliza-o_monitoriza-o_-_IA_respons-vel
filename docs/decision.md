# Project Decisions: AI Service in Production (Theme 10)
**Initial Date:** 2026-10-10  
**Last Updated:** 2026-12-16 (3rd Interim Session)  
**Student:** Ernelson Barros  
**Course:** Engenharia Informática  

## 1. Problem Statement
**Business Problem:** Identify customers at risk of churn to enable proactive retention actions.

**ML Problem:** Binary classification (churn vs. no churn) with reliable probability outputs, handling class imbalance.

**Why This Matters:** Customer acquisition costs 5-25x more than retention. A predictive service enables targeted interventions.

## 2. Dataset Selection
- **Name:** Telco Customer Churn (IBM Sample Dataset)
- **Source:** Publicly available fictitious dataset (Kaggle)
- **Size:** ~7,043 customers, 21 features
- **Target Variable:** `Churn` (Yes/No) - approximately 27% positive class
- **Justification:** 
  - Tabular and lightweight (runs locally without GPU)
  - Inherently imbalanced (forces rigorous metric selection beyond accuracy)
  - Contains sensitive attributes (`gender`, `SeniorCitizen`) enabling real-world bias/fairness audit
  - Includes behavioral features (tenure, contract type, payment method) for explainability analysis

**Data Governance:** 
- The raw CSV is **excluded from Git** via `.gitignore`. 
- A **Data Card** (`data/README.md`) documents the provenance, CC0 license, and SHA-256 hash for integrity verification.
- **Future Evolution:** Integration with DVC (Data Version Control) for enterprise-grade data tracking.

## 3. Technical Stack & Justification

| Component | Choice | Why |
|-----------|--------|-----|
| **Python** | 3.13 | Active security support; modern type hinting. |
| **scikit-learn Pipeline** | Full Pipeline | Bundles preprocessing + model; prevents data leakage between train/production. |
| **skops.io** | Model serialization | Secure alternative to pickle/joblib (prevents arbitrary code execution - CVE-2024-37065). |
| **FastAPI + Pydantic v2** | API framework | Automatic strict input validation (HTTP 422 on schema errors); auto-generated `/docs`. |
| **Docker + docker-compose** | Containerization | 100% reproducibility; orchestrates API, Prometheus, and Grafana. |
| **Explainability** | Native Coefficients (local, linear) | Uses Logistic Regression coefficients for local explanations. Avoids heavy `shap` library dependencies, keeping the Docker container lightweight while maintaining mathematical equivalence for linear models. |
| **Prometheus + Grafana** | Monitoring | Industry-standard metrics collection and real-time visual dashboarding. |
| **GitHub Actions** | CI/CD | Automated testing, security audits (`pip-audit`, `bandit`), and deterministic builds using **synthetic data generation** to avoid external dependencies. |

## 4. Evaluation Metrics
**Primary Metrics (due to class imbalance):**
- **PR-AUC (Average Precision)**: Focuses on positive class performance (more informative than ROC-AUC for imbalanced data).
- **Recall (Churn class)**: Minimizes false negatives (missed churners).

**Secondary Metrics:**
- Precision, F1-Score, ROC-AUC
- **Accuracy:** Explicitly rejected as a primary decision metric (baseline predicting "no churn" achieves ~73%).

**Decision Threshold:** **0.46**, selected by 5-fold cross-validation on the TRAIN set with a realistic cost model (FN=500 EUR, FP=20 EUR, retention r=0.30, team capacity 25%). The test set is evaluated once.

## 5. Responsible AI Scope

| Aspect | Implementation Status | Details |
|--------|-----------------------|---------|
| **Explainability** | ✅ Implemented | Local explanations via model coefficients (Top 3 factors per prediction). |
| **Fairness** | ✅ Implemented | `gender` and `SeniorCitizen` excluded from training to prevent disparate treatment; kept for post-hoc audit. |
| **Monitoring** | ✅ Implemented | Real-time **Outlier Detection** (percentile-based q10/q90) for immediate alerts. **Batch PSI** planned for Phase 15 (Apache Airflow/Spark). |
| **Governance** | ✅ Implemented | Model version activation requires explicit human approval (Human-in-the-loop). |
| **Privacy** | ✅ Implemented | Logs store aggregated metrics only; `customerID` discarded during preprocessing. No PII in Prometheus/Grafana. |
| **Security (Supply Chain)** | ✅ Implemented | `skops.io` for models, `pip-tools` for dependency hashing, `bandit` for static analysis. |
| **API Security** | 🟡 Planned (Phase 15) | Rate Limiting (`slowapi`) and API Key authentication to prevent abuse. |

## 6. Research Questions
1. **How to detect model degradation without immediate labels?** → Implemented real-time Outlier Detection (Early Warning System) based on training percentiles. Batch PSI and Concept Drift (via Feedback Loop) are planned for the final phase.
2. **Are there performance differences across demographic subgroups?** → Addressed via Fairness by Exclusion (removing sensitive attributes from training) and post-hoc subgroup analysis.
3. **Which model best balances performance and explainability?** → Logistic Regression selected over Random Forest due to superior interpretability (native coefficients) and sufficient performance (ROC-AUC 84.08%).

## 7. Project Scope (In/Out)

**In Scope (Completed by 3rd Session):**
- Baseline + 2 algorithms comparison (Logistic Regression selected)
- FastAPI with strict Pydantic validation
- Docker containerization (API + Prometheus + Grafana)
- Real-time monitoring dashboard with thresholded alerts
- Outlier detection (Early Warning System)
- Bias/fairness analysis (Exclusion of sensitive features)
- GDPR and AI Act compliance analysis
- Secure CI/CD pipeline (Synthetic data, `pip-audit`, `bandit`)

**Out of Scope (Planned for Final Delivery - 31/12):**
- Kubernetes orchestration (Docker Compose used for prototype)
- Paid cloud infrastructure
- Elaborate web UI (Swagger UI and Grafana used instead)
- Deep learning models
- Real-time streaming data (Batch processing used)
- **API Hardening:** Rate Limiting and API Keys
- **Advanced Drift:** Batch PSI calculation and Feedback Loop (Ground Truth)

## 8. Key Dates & Milestones
- **2026-10-10:** Initial Project Decisions
- **2026-11-11:** 1st Intermediate Session (Proposal)
- **2026-11-25:** 2nd Intermediate Session (API Prototype)
- **2026-12-16:** **3rd Intermediate Session (Current: Drift, Security, Legal, Dashboard)**
- **2026-12-31:** Final Moodle Submission (Phase 15: Feedback Loop, API Hardening, Final Report)
- **2027-01-06:** Final Defense
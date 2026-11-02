# Project Decisions: AI Service in Production (Theme 10)
**Date:** 2026-10-10  
**Student:** Ernelson Barros  
**Course:** Engenharia Informatica 

## 1. Problem Statement
**Business Problem:** Identify customers at risk of churn to enable proactive retention actions.

**ML Problem:** Binary classification (churn vs. no churn) with reliable probability outputs, handling class imbalance.

**Why This Matters:** Customer acquisition costs 5-25x more than retention. A predictive service enables targeted interventions.

## 2. Dataset Selection
- **Name:** Telco Customer Churn (IBM Sample Dataset)
- **Source:** Publicly available fictitious dataset
- **Size:** ~7,043 customers, 21 features
- **Target Variable:** `Churn` (Yes/No) - approximately 27% positive class
- **Justification:** 
  - Tabular and lightweight (runs locally without GPU)
  - Inherently imbalanced (forces rigorous metric selection beyond accuracy)
  - Contains sensitive attributes (`gender`, `SeniorCitizen`) enabling real-world bias/fairness audit
  - Includes behavioral features (tenure, contract type, payment method) for explainability analysis

**Data Handling:** The raw CSV will NOT be committed to Git. Its origin, license status, and SHA-256 hash will be documented in `data/README.md`.

## 3. Technical Stack & Justification

| Component | Choice | Why |
|-----------|--------|-----|
| **Python** | 3.13 | Active security support until Oct 2029; avoids 3.10 EOL (Oct 2026) |
| **scikit-learn Pipeline** | Full Pipeline | Bundles preprocessing + model; prevents data leakage between train/production |
| **skops.io** | Model serialization | Secure alternative to pickle/joblib (avoids arbitrary code execution) |
| **FastAPI + Pydantic v2** | API framework | Automatic strict input validation (cybersecurity); auto-generated `/docs` |
| **Docker + docker-compose** | Containerization | 100% reproducibility for evaluator with single command |
| **SHAP** | Explainability | Global + local explanations; model-agnostic |
| **Prometheus + Grafana** | Monitoring | Industry-standard metrics collection and visualization |
| **pytest** | Testing | Python standard; integrates with CI/CD |

## 4. Evaluation Metrics
**Primary Metrics (due to class imbalance):**
- **PR-AUC (Average Precision)**: Focuses on positive class performance
- **Recall (Churn class)**: Minimizes false negatives (missed churners)

**Secondary Metrics:**
- Precision, F1-Score, ROC-AUC
- **Accuracy will be reported but explicitly rejected** as a decision metric (baseline predicting "no churn" achieves ~73%)

**Decision Threshold:** Will be tuned based on business cost of False Negatives vs. False Positives.

## 5. Responsible AI Scope
| Aspect | Implementation |
|--------|----------------|
| **Explainability** | SHAP (global feature importance + per-prediction explanations) |
| **Fairness** | Subgroup analysis (gender, senior citizen) comparing recall and false positive rates |
| **Monitoring** | Custom PSI (Population Stability Index) + Kolmogorov-Smirnov test for drift detection |
| **Governance** | Model version activation requires explicit human approval (no auto-retraining) |
| **Privacy** | Logs store request IDs only, never full client attributes |
| **Security** | Input validation via Pydantic; API key authentication; rate limiting |

## 6. Research Questions
1. **How to detect model degradation without immediate labels?** → PSI + KS test on input distributions
2. **Are there performance differences across demographic subgroups?** → FairnessReport comparing metrics by gender/age
3. **Which model best balances performance and explainability?** → Compare Logistic Regression vs. Random Forest with SHAP analysis

## 7. Project Scope (In/Out)
**In Scope:**
- Baseline + 2 algorithms comparison
- FastAPI with authentication
- Docker containerization
- Prometheus/Grafana monitoring
- Drift detection with human-in-the-loop retraining
- Bias/fairness analysis
- GDPR and AI Act compliance analysis

**Out of Scope:**
- Kubernetes orchestration
- Paid cloud infrastructure
- Elaborate web UI
- Deep learning models
- Real-time streaming data

## 8. Key Dates
- **2026-11-02:** Phase 1 decisions
- **2026-11-11:** 1st Intermediate Session (proposal presentation)
- **2026-11-25:** 2nd Intermediate Session (API prototype)
- **2026-12-16:** 3rd Intermediate Session (drift, security, legal)
- **2026-12-31 11:59:** Final Moodle submission
- **2027-01-06:** Final defense
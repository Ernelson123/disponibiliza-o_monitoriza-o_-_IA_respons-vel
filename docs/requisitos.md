# Requirements & Problem Definition (CRISP-DM: Business Understanding)

**Last Updated:** 2026-12-16 (3rd Interim Session)

## 1. Problem Definition

### 1.1 Business Problem
Customer acquisition costs 5 to 25 times more than customer retention. The business needs to proactively identify customers at high risk of churning (leaving the service) so the retention team can execute targeted interventions (e.g., discounts, support calls).

### 1.2 Machine Learning Problem
- **Type:** Binary Classification.
- **Input:** Customer demographic, account, and service data.
- **Output:** Probability of churn (0.0 to 1.0) and a binary class (Churn/No Churn).
- **Constraint:** The model must be interpretable to explain *why* a customer is at risk.

## 2. Evaluation Metrics & Cost Matrix

### 2.1 Why not Accuracy?
The dataset is imbalanced (approx. 73% No Churn, 27% Churn). A "Dummy Classifier" that always predicts "No Churn" achieves ~73% accuracy but is completely useless for the business. Therefore, accuracy is explicitly rejected as a decision metric.

### 2.2 Primary Metrics
- **PR-AUC (Average Precision):** The main optimization metric. It focuses on the performance of the positive class (Churn) and is robust to class imbalance (Saito & Rehmsmeier, 2015).
- **Recall (Churn Class):** We must minimize False Negatives.

### 2.3 Cost of Errors (Business Logic)
- **False Negative (FN):** The model predicts "No Churn", but the customer leaves. **Cost:** High (~500€ - Loss of Lifetime Value).
- **False Positive (FP):** The model predicts "Churn", but the customer stays. We might offer an unnecessary discount. **Cost:** Low (~20€ - Minor margin reduction).
- **Conclusion:** We optimize for Recall subject to a team-capacity constraint. The decision threshold (**0.46**) is selected by 5-fold cross-validation on the TRAIN set (out-of-fold), with retention rate 0.30 and capacity 25%; the test set is evaluated once.

## 3. System Requirements

### 3.1 Functional Requirements (FR)
- **FR1 (Prediction):** The API must accept customer features and return a churn probability, predicted class, and model version. ✅ *Implemented*
- **FR2 (Explainability):** The API must return the **top 3 features** contributing to a specific prediction (Local Explainability via model coefficients). ✅ *Implemented*
- **FR3 (Health & Metrics):** The system must expose a `/health` endpoint and a `/metrics` endpoint for Prometheus scraping. ✅ *Implemented*
- **FR4 (Versioning):** The system must allow the activation of a new model version only via explicit human approval. ✅ *Implemented (Human-in-the-loop)*

### 3.2 Non-Functional Requirements (NFR)
- **NFR1 (Performance):** API p95 latency must be < 200ms on standard hardware. ✅ *Validated via Prometheus histograms*
- **NFR2 (Privacy):** Logs and metrics must NEVER contain Personally Identifiable Information (PII). Only Request IDs and aggregated data. ✅ *Implemented (customerID discarded, no PII in Prometheus/Grafana)*
- **NFR3 (Reproducibility):** The entire environment and service must be reproducible via a single `docker compose up` command. ✅ *Implemented*
- **NFR4 (Security):** Inputs must be strictly validated via Pydantic schemas (HTTP 422 on invalid input). ✅ *Implemented*
- **NFR5 (API Authentication):** API endpoints will be protected by an API Key and Rate Limiting. 🟡 *Planned for Phase 15*

## 4. Research Questions

1. **RQ1 (Drift):** How can we detect model degradation in production when ground-truth labels (actual churn) are delayed by weeks? 
   - **Answer:** Implemented **Real-time Outlier Detection** (Phase 12) using percentile-based thresholds (q10/q90) as an Early Warning System. **Batch PSI calculation** (using Apache Airflow/Spark) is planned for Phase 15 to complement real-time alerts with temporal aggregation.

2. **RQ2 (Fairness):** Does the model exhibit performance disparities (e.g., in Recall or False Positive Rates) across demographic subgroups like gender and senior citizens?
   - **Answer:** Addressed via **Fairness by Exclusion** - sensitive attributes (`gender`, `SeniorCitizen`) were intentionally removed from training to prevent disparate treatment. These attributes are retained in the dataset for post-hoc fairness audits.

3. **RQ3 (Trade-off):** Which model architecture best balances predictive performance (PR-AUC) and local explainability?
   - **Answer:** **Logistic Regression** was selected over Random Forest (Phase 7-8) due to superior interpretability (native coefficients provide local coefficient-based explanations without heavy dependencies) and sufficient performance (ROC-AUC 84.08%, PR-AUC 63.15%).

## 5. Security & Compliance Requirements

### 5.1 Supply Chain Security
- **Model Serialization:** Use `skops.io` instead of `pickle` to prevent arbitrary code execution (CVE-2024-37065). ✅ *Implemented*
- **Dependency Management:** Use `pip-tools` with cryptographic hashes for all dependencies. ✅ *Implemented*
- **CI/CD Audits:** Run `pip-audit` and `bandit` on every push via GitHub Actions. ✅ *Implemented*

### 5.2 Data Governance
- **Dataset Versioning:** Raw CSV excluded from Git via `.gitignore`. SHA-256 hash documented in `data/README.md` for integrity verification. ✅ *Implemented*
- **Future Evolution:** Integration with DVC (Data Version Control) for enterprise-grade data tracking. 🟡 *Planned for Phase 15*

### 5.3 Regulatory Compliance
- **GDPR (Regulation EU 2016/679):** No PII in logs or metrics. CustomerID discarded during preprocessing. ✅ *Compliant*
- **AI Act (Regulation EU 2024/1689):** Model classified as **Minimum Risk**. Human-in-the-loop required for model promotion. ✅ *Compliant*

## 6. CI/CD Requirements

- **CR1 (Automated Testing):** Run 13+ unit and integration tests on every push. ✅ *Implemented (pytest)*
- **CR2 (Deterministic Builds):** Use synthetic data generation in CI to avoid external dependencies and ensure reproducibility. ✅ *Implemented*
- **CR3 (Security Scanning):** Automated vulnerability detection in dependencies and code. ✅ *Implemented (pip-audit, bandit)*
# Requirements & Problem Definition (CRISP-DM: Business Understanding)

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
- **PR-AUC (Average Precision):** The main optimization metric. It focuses on the performance of the positive class (Churn) and is robust to class imbalance.
- **Recall (Churn Class):** We must minimize False Negatives.

### 2.3 Cost of Errors (Business Logic)
- **False Negative (FN):** The model predicts "No Churn", but the customer leaves. **Cost:** High (Loss of Lifetime Value).
- **False Positive (FP):** The model predicts "Churn", but the customer stays. We might offer an unnecessary discount. **Cost:** Low (Minor margin reduction).
- **Conclusion:** We optimize for Recall, accepting a higher False Positive rate. The decision threshold will be tuned in Phase 8 to reflect this cost asymmetry.

## 3. System Requirements
### 3.1 Functional Requirements (FR)
- **FR1 (Prediction):** The API must accept customer features and return a churn probability, predicted class, and model version.
- **FR2 (Explainability):** The API must return the top 5 features contributing to a specific prediction (Local Explainability).
- **FR3 (Health & Metrics):** The system must expose a `/health` endpoint and a `/metrics` endpoint for Prometheus scraping.
- **FR4 (Versioning):** The system must allow the activation of a new model version only via explicit human approval.

### 3.2 Non-Functional Requirements (NFR)
- **NFR1 (Performance):** API p95 latency must be < 200ms on standard hardware.
- **NFR2 (Privacy):** Logs and metrics must NEVER contain Personally Identifiable Information (PII). Only Request IDs and aggregated data.
- **NFR3 (Reproducibility):** The entire environment and service must be reproducible via a single `docker compose up` command.
- **NFR4 (Security):** API endpoints must be protected by an API Key. Inputs must be strictly validated via Pydantic schemas.

## 4. Research Questions
1. **RQ1 (Drift):** How can we detect model degradation in production when ground-truth labels (actual churn) are delayed by weeks? *(Answered via PSI/KS Drift Monitoring in Phase 12)*.
2. **RQ2 (Fairness):** Does the model exhibit performance disparities (e.g., in Recall or False Positive Rates) across demographic subgroups like gender and senior citizens? *(Answered via FairnessReport in Phase 13)*.
3. **RQ3 (Trade-off):** Which model architecture best balances predictive performance (PR-AUC) and local explainability (SHAP stability)? *(Answered via Experimentation in Phase 7 & 8)*.
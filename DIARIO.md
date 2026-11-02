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
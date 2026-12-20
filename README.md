# 📉 Churn Service — Previsão de Churn com MLOps e IA Responsável

[![CI](https://github.com/Ernelson123/disponibiliza-o_monitoriza-o_-_IA_respons-vel/actions/workflows/ci.yml/badge.svg)](https://github.com/Ernelson123/disponibiliza-o_monitoriza-o_-_IA_respons-vel/actions)
![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> Serviço de IA para prever o *churn* (abandono) de clientes de telecomunicações, com monitorização de *data drift*, explicabilidade SHAP e práticas de IA Responsável (RGPD e AI Act).

## Índice

- [O problema](#-o-problema)
- [Destaques](#-destaques)
- [Arquitetura](#️-arquitetura)
- [Quick start](#-quick-start)
- [API](#-api)
- [Monitorização](#-monitorização)
- [IA Responsável](#-ia-responsável)
- [Resultados](#-resultados)
- [Estrutura do projeto](#-estrutura-do-projeto)
- [Roadmap](#️-roadmap-crisp-dm--mlops)
- [Testes](#-testes)
- [Licença](#-licença)
- [Autor](#-autor)

---

## 🎯 O problema

No dataset usado, cerca de 27% dos clientes abandonam a operadora. Um modelo ingénuo que previsse sempre "fica" teria **73% de accuracy**, mas não detetaria um único abandono. Este projeto responde com:

- métricas adequadas a classes desequilibradas (**PR-AUC** e **Recall**);
- threshold de decisão ajustado ao custo de negócio (**0.25**);
- monitorização de **drift** sem necessidade de rótulos imediatos (PSI);
- explicações locais de cada previsão com **SHAP**.

---

## ✨ Destaques

| Área | Implementação |
|------|---------------|
| 🧠 Modelo | Logistic Regression (ROC-AUC 0.8414 · PR-AUC 0.6313) |
| ⚙️ API | FastAPI + Pydantic v2 (validação estrita, erro 422) |
| 📦 Contentorização | Docker Compose (API, Prometheus e Grafana) |
| 📊 Monitorização | Prometheus (latência, contagens, PSI) + dashboard Grafana |
| 🔍 Drift | PSI e teste KS face à referência estatística do treino |
| 💡 Explicabilidade | SHAP (a partir dos coeficientes), 3 principais fatores por previsão |
| 🔒 Segurança | `skops.io` (sem `pickle`), `pip-tools` com hashes, `pip-audit`, `bandit` |
| 🤖 IA Responsável | `gender` e `SeniorCitizen` excluídos do treino, RGPD, AI Act |
| 🔄 CI/CD | GitHub Actions (13 testes + auditorias de segurança) |

---

## 🏗️ Arquitetura

```mermaid
flowchart TD
    C[Cliente] -->|POST /predict| API["API FastAPI<br/>(Pydantic v2)"]
    API --> MS["ModelService<br/>(skops.io)"]
    API --> DM["DriftMonitor<br/>(PSI / KS)"]
    API --> MC["MetricsCollector<br/>(prometheus-client)"]
    MS --> LR[Logistic Regression + SHAP]
    DM --> REF[(drift_reference.json)]
    MC --> M["/metrics"]
    P[Prometheus] -->|scrape| M
    G["Grafana (dashboard)"] -->|consulta| P
```

---

## 🚀 Quick start

### Pré-requisitos

- Python 3.13
- Docker e Docker Compose
- O dataset em `data/raw/telco_churn.csv` (não versionado, ver [Licença](#-licença))

### 1. Ambiente local

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Linux / WSL2
# .venv\Scripts\activate           # Windows

pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .
```

### 2. Treinar o modelo e criar a referência de drift

```bash
python scripts/train.py

python -c "
from churn.data import DatasetLoader
from churn.preprocessing import create_drift_reference
from churn.config import DATA_DIR

df = DatasetLoader.load(DATA_DIR / 'raw' / 'telco_churn.csv')
create_drift_reference(df, DATA_DIR / 'drift_reference.json')
print('✅ Referência de drift criada')
"
```

### 3. Correr os testes

```bash
python -m pytest tests/ -v
```

### 4. Subir os serviços em Docker

```bash
docker compose up --build
```

| Serviço | URL |
|---------|-----|
| API | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| Métricas | http://localhost:8000/metrics |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (`admin` / `admin`, apenas para uso local) |

---

## 📡 API

### `POST /predict`

Pedido:

```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 1,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 89.90,
  "TotalCharges": "89.90"
}
```

Resposta (`200 OK`):

```json
{
  "churn_probability": 0.9101,
  "predicted_class": "churn",
  "model_version": "v1.0.0",
  "top_factors": ["Contract_Month-to-month", "tenure", "MonthlyCharges"]
}
```

Se o pedido não respeitar o schema, a resposta é `422 Unprocessable Entity`.

### Outros endpoints

| Endpoint | Método | Descrição |
|----------|--------|-----------|
| `/health` | GET | Estado da API e do modelo |
| `/metrics` | GET | Métricas Prometheus |
| `/docs` | GET | Documentação interativa (Swagger) |

---

## 📊 Monitorização

### Métricas Prometheus

| Métrica | Tipo | Descrição |
|---------|------|-----------|
| `churn_predictions_total` | Counter | Total de pedidos (label `status`) |
| `churn_prediction_latency_seconds` | Histogram | Latência de previsão |
| `churn_drift_alerts_total` | Counter | Alertas de drift disparados |
| `churn_drift_psi{feature=...}` | Gauge | PSI por feature |

### Dashboard Grafana: *Churn Service Monitor*

| Painel | Thresholds |
|--------|------------|
| Total Predictions | 🟢 saudável |
| Drift Alerts | 🟢 0 · 🟡 1 · 🔴 3 ou mais |
| PSI per Feature | 🟢 < 0.1 · 🟡 0.1 a 0.2 · 🔴 > 0.2 |

---

## 🤖 IA Responsável

### Equidade

- `gender` e `SeniorCitizen` são excluídos do treino e usados apenas em auditoria *post-hoc*.
- O objetivo é reduzir o risco de discriminação por género ou idade. Excluir estas variáveis não o elimina, porque outras podem funcionar como *proxies*; por isso a auditoria é necessária.

### Privacidade (RGPD)

- Dataset fictício (IBM), tratado como se contivesse dados pessoais.
- Logs sem dados pessoais, apenas métricas agregadas.
- CSV fora do controlo de versões (`.gitignore`).

### AI Act (Regulamento (UE) 2024/1689)

- Enquadrado pelo projeto como sistema de risco mínimo.
- Supervisão humana: o sistema propõe o retreino, mas a ativação exige aprovação humana.

### Segurança da cadeia de abastecimento

| Ameaça | Mitigação |
|--------|-----------|
| Dependência maliciosa | `pip-tools` (hashes) + `pip-audit` |
| Modelo adulterado | `skops.io` (sem `pickle`) + SHA-256 |
| CI comprometida | GitHub Actions fixadas por SHA |
| Input inválido | Pydantic v2 (erro 422) |

---

## 📈 Resultados

### Comparação de modelos (threshold 0.5)

| Modelo | PR-AUC | ROC-AUC | Recall | Accuracy |
|--------|--------|---------|--------|----------|
| Dummy (baseline) | 0.2654 | 0.5000 | 0.0000 | 0.7346 |
| **Logistic Regression** ⭐ | **0.6313** | **0.8414** | **0.7834** | 0.7374 |
| Random Forest | 0.6034 | 0.8208 | 0.6257 | 0.7679 |

A PR-AUC do baseline corresponde à proporção de churn no conjunto de teste.

### Impacto do threshold

| Threshold | Recall | Falsos negativos |
|-----------|--------|------------------|
| 0.50 | 0.783 | 81 |
| 0.25 | 0.939 | 23 |

Baixar o threshold para 0.25 reduz em **71% os falsos negativos** (clientes em risco não detetados), à custa de mais falsos positivos. A troca compensa com os custos assumidos: cerca de 20 € por um desconto desnecessário contra cerca de 500 € por um abandono não detetado.

---

## 📁 Estrutura do projeto

```text
churn-service/
├── .github/workflows/ci.yml      # CI: testes + auditorias
├── data/
│   ├── raw/telco_churn.csv       # Dataset (não versionado)
│   └── drift_reference.json      # Referência estatística para o drift
├── models/
│   └── best_model_LogisticRegression.skops
├── scripts/
│   ├── train.py                  # Treino offline
│   └── evaluate.py               # Avaliação + threshold
├── src/churn/
│   ├── api/
│   │   ├── main.py               # Aplicação FastAPI
│   │   ├── schemas.py            # Modelos Pydantic
│   │   └── service.py            # ModelService + SHAP
│   ├── config.py                 # Caminhos e constantes
│   ├── data.py                   # DatasetLoader (validação)
│   ├── drift.py                  # DriftMonitor (PSI + KS)
│   ├── metrics.py                # Métricas Prometheus
│   └── preprocessing.py          # Pipeline + referência de drift
├── tests/
│   ├── test_api.py
│   ├── test_data.py
│   └── test_preprocessing.py
├── docker-compose.yml            # API + Prometheus + Grafana
├── Dockerfile
├── prometheus.yml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── shell.nix                     # Ambiente NixOS reprodutível
└── DIARIO.md                     # Diário de bordo (CRISP-DM)
```

---

## 🗺️ Roadmap (CRISP-DM + MLOps)

| Fase | Entregável | Estado |
|------|------------|--------|
| 1–2 | Setup + EDA | ✅ |
| 3–6 | Dados, preparação e referência de drift | ✅ |
| 7–8 | Modelação + threshold de negócio | ✅ |
| 9–10 | API FastAPI, Docker e CI/CD | ✅ |
| 11 | Métricas Prometheus | ✅ |
| 12 | Drift Monitor (PSI + KS) | ✅ |
| 13 | SHAP (explicabilidade local) | ✅ |
| 14 | Dashboard Grafana | ✅ |
| 15 | Entrega final + relatório | ⏳ |

---

## 🧪 Testes

```bash
python -m pytest tests/ -v --cov=src/
```

13 testes cobrem a validação de dados, o pré-processamento (*data leakage*, `TotalCharges` em branco, categorias desconhecidas, determinismo) e a API (health, previsão e validação 422).

---

## 📜 Licença

Código sob licença MIT. O dataset *Telco Customer Churn* não está incluído neste repositório por questões de licença. Descarrega-o do [Kaggle](https://www.kaggle.com/blastchar/telco-customer-churn) e guarda-o como `data/raw/telco_churn.csv`.

---

## 👤 Autor

**Ernelson Barros**, Engenharia Informática, ISLA Gaia  
Unidade curricular: Inteligência Artificial · Docente: Prof. Jorge Duque
# Churn Service — Previsão de Churn com MLOps e IA Responsável

[![CI](https://github.com/Ernelson123/disponibiliza-o_monitoriza-o_-_IA_respons-vel/actions/workflows/ci.yml/badge.svg)](https://github.com/Ernelson123/disponibiliza-o_monitoriza-o_-_IA_respons-vel/actions)
![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> Serviço de IA para prever o churn (abandono) de clientes de telecomunicações, com monitorização de data drift, explicabilidade baseada em coeficientes e práticas de IA Responsável (RGPD e AI Act).

## Índice

- [O problema](#-o-problema)
- [Destaques](#-destaques)
- [Arquitetura](#-arquitetura)
- [Quick start](#-quick-start)
- [API](#-api)
- [Monitorização](#-monitorização)
- [IA Responsável](#-ia-responsável)
- [Resultados](#-resultados)
- [Estrutura do projeto](#-estrutura-do-projeto)
- [Roadmap](#-roadmap-crisp-dm--mlops)
- [Testes](#-testes)
- [Licença](#-licença)
- [Autor](#-autor)

---

## O problema

No dataset usado, cerca de 27% dos clientes abandonam a operadora. Um modelo ingénuo que previsse sempre "fica" teria **73% de accuracy**, mas não detetaria um único abandono. Este projeto responde com:

- métricas adequadas a classes desequilibradas (**PR-AUC** e **Recall**);
- threshold de decisão ajustado ao custo de negócio (**0.25**);
- monitorização de **outliers** em tempo real (detecção baseada em percentis q10/q90);
- explicações locais de cada previsão via coeficientes do modelo.

---

## Destaques

| Área | Implementação |
|------|---------------|
| Modelo | Logistic Regression (ROC-AUC 0.8407 · PR-AUC 0.6330) |
| API | FastAPI + Pydantic v2 com `Literal` (validação estrita, erro 422) |
| Contentorização | Docker Compose (API, Prometheus e Grafana) |
| Monitorização | Prometheus (latência, contagens) + dashboard Grafana |
| Drift | Detecção de outliers baseada em percentis (q10/q90) |
| Explicabilidade | Top 3 fatores via coeficientes × valores (SHAP-equivalente para modelos lineares) |
| Segurança | `skops.io` com allowlist explícita de tipos, `pip-tools` com hashes, `pip-audit`, `bandit` |
| IA Responsável | `gender` e `SeniorCitizen` **excluídos do treino**, RGPD, AI Act |
| CI/CD | GitHub Actions (32 testes + auditorias de segurança) |

---

## Arquitetura

```mermaid
flowchart TD
    C[Cliente] -->|POST /predict| API["API FastAPI<br/>(Pydantic v2 com Literal)"]
    API --> MS["ModelService<br/>(skops.io com allowlist)"]
    API --> DM["DriftMonitor<br/>(Outlier Detection q10/q90)"]
    API --> MC["MetricsCollector<br/>(prometheus-client)"]
    MS --> LR[Logistic Regression + Coeficientes]
    DM --> REF[(drift_reference.json)]
    MC --> M["/metrics"]
    P[Prometheus] -->|scrape| M
    G["Grafana (dashboard)"] -->|consulta| P
```

---

## Quick start

### Pré-requisitos

- Python 3.13
- Docker e Docker Compose
- O dataset em `data/raw/telco_churn.csv` (não versionado, ver [Licença](#-licença))

### 1. Clone e Setup (Primeira vez)

```bash
git clone <teu-repo>
cd churn-service
make setup   # Cria .env, venv e instala dependências
make train   # Treina o modelo e gera drift_reference.json
make test    # Corre os 32 testes
make up      # Sobe API, Prometheus e Grafana
```

### 2. Acesso aos Serviços

| Serviço | URL |
|---------|-----|
| API | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| Métricas | http://localhost:8000/metrics |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (`admin` / `Admin_Secure_2026!`) |

---

## API

### `POST /predict`

**Nota:** `gender` e `SeniorCitizen` **nãο ѕãо nесеѕѕárіοѕ** (ехсluídоs рοr fairness).︋

Pedido:

```json
{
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
  "churn_probability": 0.9099,
  "predicted_class": "churn",
  "model_version": "v1.0.0",
  "top_factors": ["tenure", "InternetService_Fiber optic", "Contract_Month-to-month"]
}
```

Se o pedido não respeitar o schema (ex: `tenure: 9999`,︎ `InternetService: "5G_Future"`),︎ a resposta é `422 Unprocessable Entity`.‪

### Outros endpoints

| Endpoint | Método | Descrição |
|----------|--------|-----------|
| `/health` | GET | Estado da API e do modelo |
| `/metrics` | GET | Métricas Prometheus |
| `/docs` | GET | Documentação interativa (Swagger) |

---

## Monitorização

### Métricas Prometheus

| Métrica | Tipo | Descrição |
|---------|------|-----------|
| `churn_predictions_total` | Counter | Total de pedidos (labels: `endpoint`, `status`) |
| `churn_prediction_latency_seconds` | Histogram | Latência de previsão |
| `churn_drift_alerts_total` | Counter | Alertas de outlier disparados |
| `churn_drift_psi{feature=...}` | Gauge | Score de anomalia por feature (0-100%) |

### Dashboard Grafana: *Churn Service Monitor*

| Painel | Thresholds |
|--------|------------|
| Total Predictions | saudável |
| Drift Alerts | 0 · 1 · 3 ou mais |
| PSI per Feature | < 10% · 10-20% · > 20% |

**Nota técnica:** O painel "PSI per Feature" mostra na realidade um **score de anomalia baseado em percentis** (q10/q90 do treino).​ O PSI matemático real exige agregação temporal em lotes.⁠ Esta imрlеmеntação funсіοnа сomо *Εarly Wаrnіng System* раrа οutlierѕ em tempο real.⁠

---

## IA Responsável

### Equidade

- `gender` e `SeniorCitizen` são **excluídos do treino** para evitar discriminação direta.︆
- **Limitação reconhecida:** Outras features podem funcionar como *proxies* (ex: `PaymentMethod` pode correlacionar com género).︄ Uma аudіtοrіа de equіdade pοst-hоc é necessária.︇
- **Roadmap:** Retreinar sem estas features e comparar performance vs fairness.⁯

### Privacidade (RGPD)

- Dataset fictício (IBM), tratado como se contivesse dados pessoais.‭
- Logs sem dados pessoais,⁡ apenas métricas agregadas.‎
- CSV fora do controlo de versões (`.gitignore`).⁫

### AI Act (Regulamento (UE) 2024/1689)

- Enquadrado pelo projeto como sistema de risco mínimo.︃
- **Nota:** Α аfіrmaçãο de сonfоrmidаde é baseada еm prіnсíріoѕ gerаіѕ.︃ Uma аnálise јurídica formаl não fοi rеаlizadа.︇

### Segurança da cadeia de abastecimento

| Ameaça | Mitigação |
|--------|-----------|
| Dependência maliciosa | `pip-tools` (hashes) + `pip-audit` |
| Modelo adulterado | `skops.io` com **allowlist explícita de tipos** (rejeita tipos não autorizados) |
| CI comprometida | GitHub Actions com versões fixas |
| Input inválido | Pydantic v2 com `Literal` e limites (erro 422) |

---

## Resultados

### Comparação de modelos (threshold 0.5)

| Modelo | PR-AUC | ROC-AUC | Recall | Accuracy |
|--------|--------|---------|--------|----------|
| Dummy (baseline) | 0.2654 | 0.5000 | 0.0000 | 0.7346 |
| **Logistic Regression** | **0.6330** | **0.8407** | **0.7807** | 0.7353 |

A PR-AUC do baseline corresponde à proporção de churn no conjunto de teste.​

### Impacto do threshold

| Threshold | Recall | Falsos negativos |
|-----------|--------|------------------|
| 0.50 | 0.781 | 81 |
| 0.25 | 0.939 | 23 |

Baixar o threshold para 0.25 reduz em **71% os falsos negativos** (clientes em risco não detetados), à custa de mais falsos positivos. A troca compensa com os custos assumidos: cerca de 20 EUR por um desconto desnecessário contra cerca de 500 EUR por um abandono não detetado.⁭

**Limitação:** A matriz de custos assume que um desconto de 20 EUR retém sempre o cliente.⁬ Em produção real,⁢ seria necessário considerar taxa de retenção e capacidade da equipa.︂

---

## Estrutura do projeto

```text
churn-service/
├── .github/workflows/ci.yml      # CI: testes + auditorias
├── .env.example                  # Template de variáveis de ambiente
├── data/
│   ├── raw/telco_churn.csv       # Dataset (não versionado)
│   └── drift_reference.json      # Referência estatística para drift
├── models/
│   └── best_model_LogisticRegression.skops
├── scripts/
│   ├── train.py                  # Treino offline
│   ├── evaluate.py               # Avaliação + threshold
│   └── generate_synthetic.py     # Dataset sintético para CI
├── src/churn/
│   ├── api/
│   │   ├── main.py               # Aplicação FastAPI
│   │   ├── schemas.py            # Modelos Pydantic com Literal
│   │   └── service.py            # ModelService + skops allowlist
│   ├── config.py                 # Caminhos e constantes
│   ├── data.py                   # DatasetLoader (validação)
│   ├── drift.py                  # DriftMonitor (outlier detection)
│   ├── metrics.py                # Métricas Prometheus
│   └── preprocessing.py          # Pipeline + referência de drift
├── tests/
│   ├── test_api.py               # 12 testes de API
│   ├── test_data.py              # 7 testes de dados
│   ├── test_preprocessing.py     # 6 testes de preprocessing
│   ├── test_schema_validation.py # 1 teste de validação híbrida
│   └── test_placeholder.py       # 5 testes de ambiente
├── docker-compose.yml            # API + Prometheus + Grafana
├── Dockerfile
├── Makefile                      # Comandos de setup, train, test, up
├── prometheus.yml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── shell.nix                     # Ambiente NixOS reprodutível
└── DIARIO.md                     # Diário de bordo (CRISP-DM)
```

---

## Roadmap (CRISP-DM + MLOps)

| Fase | Entregável | Estado |
|------|------------|--------|
| 1–2 | Setup + EDA | Concluído |
| 3–6 | Dados, preparação e referência de drift | Concluído |
| 7–8 | Modelação + threshold de negócio | Concluído |
| 9–10 | API FastAPI, Docker e CI/CD | Concluído |
| 11 | Métricas Prometheus | Concluído |
| 12 | Drift Monitor (outlier detection) | Concluído |
| 13 | Explicabilidade via coeficientes | Concluído |
| 14 | Dashboard Grafana | Concluído |
| 15 | Correções de revisão (fairness, segurança, validação) | Concluído |
| 16 | Entrega final + relatório | Em curso |

---

## Testes

```bash
python -m pytest tests/ -v --cov=src/
```

**32 testes** cobrem:
- **API** (12): health, previsão válida, validação 422, outliers, categorias desconhecidas, threshold
- **Dados** (7): schema, categorias, IBM bug, file not found, empty dataframe
- **Preprocessing** (6): estrutura pipeline, NaN, unknown category, determinismo, data leakage, drift reference
- **Validação híbrida** (1): schema sintético vs real
- **Ambiente** (5): Python version, imports, dependências, modelo, drift reference

---

## Licença

Código sob licença MIT. O dataset *Telco Customer Churn* não está incluído neste repositório por questões de licença. Descarrega-o do [Kaggle](https://www.kaggle.com/blastchar/telco-customer-churn) e guarda-o como `data/raw/telco_churn.csv`.⁬

---

## Autor

**Ernelson Barros**, Engenharia Informática, ISLA Gaia  
Unidade curricular: Inteligência Artificial · Docente: Prof.︇ Jorge Duque
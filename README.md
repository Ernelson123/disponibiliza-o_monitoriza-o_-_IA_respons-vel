# 📉 Churn Service — Previsão de Churn com MLOps e IA Responsável

[![CI](https://github.com/Ernelson123/disponibiliza-o_monitoriza-o_-_IA_respons-vel/actions/workflows/ci.yml/badge.svg)](https://github.com/Ernelson123/disponibiliza-o_monitoriza-o_-_IA_respons-vel/actions)
![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> Serviço de IA para prever o *churn* (abandono) de clientes de telecomunicações, com monitorização de *drift* baseada em janelas, explicabilidade por coeficientes e práticas de IA Responsável (RGPD e AI Act).

## Índice

- [O problema](#-o-problema)
- [Destaques](#-destaques)
- [Arquitetura](#-arquitetura)
- [Quick start](#-quick-start)
- [API](#-api)
- [Monitorização](#-monitorização)
- [IA Responsável](#-ia-responsável)
- [Resultados](#-resultados)
- [Metodologia de threshold](#-metodologia-de-threshold)
- [Estrutura do projeto](#-estrutura-do-projeto)
- [Roadmap](#-roadmap-crisp-dm--mlops)
- [Testes](#-testes)
- [Limitações](#-limitações)
- [Licença](#-licença)
- [Autor](#-autor)

---

## 🎯 O problema

No dataset usado, cerca de 27% dos clientes abandonam a operadora. Um modelo ingénuo que previsse sempre "fica" teria **73% de accuracy**, mas não detetaria um único abandono. Este projeto responde com:

- métricas adequadas a classes desequilibradas (**PR-AUC** e **Recall**);
- threshold de decisão escolhido por **validação cruzada no treino**, com restrição de capacidade da equipa;
- monitorização de **drift sobre janelas de pedidos** (não por cliente);
- explicações locais de cada previsão via coeficientes do modelo.

---

## ✨ Destaques

| Área | Implementação |
|------|---------------|
| 🧠 Modelo | Logistic Regression (ROC-AUC 0.8408 · PR-AUC 0.6315) |
| ⚙️ API | FastAPI + Pydantic v2 com `Literal` e limites (validação estrita, erro 422) |
| 📦 Contentorização | Docker Compose (API non-root, Prometheus e Grafana com imagens pinadas) |
| 📊 Monitorização | Prometheus (latência, contagens) + dashboard Grafana provisionado por JSON |
| 🔍 Drift | Score de anomalia por janela deslizante (percentis q10/q90 do treino) |
| 💡 Explicabilidade | Top 3 fatores via coeficiente × valor (modelos lineares) |
| 🔒 Segurança | `skops.io` com allowlist explícita, `pip-tools` com hashes, `pip-audit` bloqueante, `bandit`, contentor non-root, actions por SHA |
| 🤖 IA Responsável | `gender` e `SeniorCitizen` **excluídos do treino**, RGPD, AI Act |
| 🔄 CI/CD | GitHub Actions (32 testes + auditorias de segurança bloqueantes) |

---

## 🏗️ Arquitetura

```mermaid
flowchart TD
    C[Cliente] -->|POST /predict| API["API FastAPI<br/>(Pydantic v2 com Literal)"]
    API --> MS["ModelService<br/>(skops.io com allowlist)"]
    API --> DM["DriftMonitor<br/>(janela deslizante)"]
    API --> MC["MetricsCollector<br/>(prometheus-client)"]
    MS --> LR[Logistic Regression + Coeficientes]
    DM --> REF[(drift_reference.json)]
    MC --> M["/metrics"]
    P[Prometheus] -->|scrape| M
    G["Grafana (provisionado)"] -->|consulta| P
```

---

## 🚀 Quick start

### Pré-requisitos

- Python 3.13
- Docker e Docker Compose
- O dataset em `data/raw/telco_churn.csv` (não versionado, ver [Licença](#-licença)); em alternativa usa `make data-synthetic`

### 1. Clone e Setup (Primeira vez)

```bash
git clone <teu-repo>
cd churn-service
make setup            # Cria .env, venv e instala dependências (POSIX-safe)
make data-synthetic   # Dataset sintético (opcional, se não tiveres o real)
make train            # Treina, escolhe threshold por CV e gera drift_reference.json
make test             # Corre os 32 testes
make up               # Sobe API, Prometheus e Grafana
```

### 2. Acesso aos Serviços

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

**Nota:** `gender` e `SeniorCitizen` **não são aceites** (excluídos por fairness).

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
  "churn_probability": 0.7948,
  "predicted_class": "churn",
  "model_version": "v1.0.0",
  "top_factors": ["tenure", "InternetService_Fiber optic", "Contract_Month-to-month"]
}
```

Se o pedido não respeitar o schema (ex: `tenure: 9999`, `InternetService: "5G_Future"`, campos em falta), a resposta é `422 Unprocessable Entity`. Erros internos devolvem `500` com mensagem genérica (detalhes apenas nos logs do servidor).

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
| `churn_predictions_total` | Counter | Total de pedidos (labels: `endpoint`, `status`) |
| `churn_prediction_latency_seconds` | Histogram | Latência de previsão |
| `churn_drift_alerts_total` | Counter | Alertas de drift disparados (janela) |
| `churn_drift_psi{feature=...}` | Gauge | Score de anomalia por feature (0-1) |

### Dashboard Grafana: *Churn Service Monitor*

Provisionado automaticamente a partir de `grafana/dashboards/churn_monitor.json`.

| Painel | Leitura |
|--------|---------|
| Total Predictions | pedidos reais de negócio |
| Drift Alerts | alertas de janela |
| PSI per Feature | score de anomalia por feature |

**Nota técnica:** o gauge "PSI per Feature" é um **score de anomalia em tempo real baseado em percentis** (q10/q90 do treino), calculado sobre uma **janela deslizante de pedidos**. Não é o PSI batch matemático (que exige agregação temporal); esse fica no roadmap. Um punhado de outliers não alarma o sistema; só uma mudança sustentada na distribuição da janela alarma.

---

## 🤖 IA Responsável

### Equidade

- `gender` e `SeniorCitizen` são **excluídos do treino** para evitar discriminação direta.
- **Limitação reconhecida:** outras features podem funcionar como *proxies* (ex: `PaymentMethod` pode correlacionar com género); uma auditoria de equidade post-hoc é necessária (roadmap).

### Privacidade (RGPD)

- Dataset fictício (IBM), tratado como se contivesse dados pessoais.
- Logs sem dados pessoais, apenas métricas agregadas.
- CSV fora do controlo de versões (`.gitignore`).

### AI Act (Regulamento (UE) 2024/1689)

- Enquadrado pelo projeto como sistema de risco mínimo.
- **Nota:** não foi realizada análise jurídica formal; a conformidade é baseada em princípios gerais.

### Segurança da cadeia de abastecimento e do runtime

| Ameaça | Mitigação |
|--------|-----------|
| Dependência maliciosa | `pip-tools` (hashes) + `pip-audit` **bloqueante** no CI |
| Modelo adulterado | `skops.io` com **allowlist explícita de tipos** (rejeita tipos não autorizados) |
| CI comprometida | GitHub Actions **fixadas por SHA** |
| Input inválido | Pydantic v2 com `Literal` e limites (erro 422) |
| Fuga de informação em erros | 500 com mensagem genérica; stack trace só no servidor |
| Contentor comprometido | Utilizador **non-root** (`appuser`); imagens base **pinadas** (sem `:latest`) |
| Código inseguro | `bandit` bloqueante no CI |

---

## 📈 Resultados

Avaliação no conjunto de teste, **tocado uma única vez** (threshold escolhido no treino).

| Modelo | PR-AUC | ROC-AUC | Recall | Precision | Accuracy |
|--------|--------|---------|--------|-----------|----------|
| Dummy (baseline prior) | 0.2654 | 0.5000 | 0.0000 | - | 0.7346 |
| **Logistic Regression** | **0.6315** | **0.8408** | **0.6070** | **0.6102** | **0.7928** |

A PR-AUC do baseline corresponde à proporção de churn no conjunto de teste.

Matriz de confusão (threshold 0.46): TN=890, FP=145, FN=147, TP=227. Taxa de alerta 26.4%.
Calibração: média das probabilidades previstas **0.268** vs prevalência real **0.265**.

---

## 🎚️ Metodologia de threshold

- O threshold é escolhido por **validação cruzada (5-fold, out-of-fold) apenas no TREINO**; o teste é avaliado uma única vez no final.
- `class_weight='balanced'` foi **removido**: inflacionava as probabilidades (média ~0.42 vs real ~0.27). Sem ele, a regressão logística é naturalmente calibrada.
- Modelo de custo realista:
  - FN = 500 EUR (lifetime value perdido); FP = 20 EUR (desconto de retenção).
  - **Taxa de retenção r = 0.30**: um desconto só retém o cliente com probabilidade r.
  - **Capacidade da equipa = 25%**: fração máxima de clientes contactáveis.
- Sem a restrição de capacidade, o custo puro empurrava o threshold para 0.05 (alertar ~73% dos clientes), operacionalmente inviável. A restrição produz **threshold 0.46** (alertar ~26%).

---

## 📁 Estrutura do projeto

```text
churn-service/
├── .github/workflows/ci.yml      # CI: testes + auditorias bloqueantes (actions por SHA)
├── .env.example                  # Template de variáveis de ambiente
├── Makefile                      # setup / data-synthetic / train / test / up (POSIX-safe)
├── data/
│   ├── raw/telco_churn.csv       # Dataset (não versionado)
│   └── drift_reference.json      # Referência estatística (treino)
├── models/
│   └── best_model_LogisticRegression.skops
├── reports/
│   ├── experimentos.csv
│   └── chosen_threshold.json
├── grafana/
│   ├── dashboards/churn_monitor.json
│   └── provisioning/
├── scripts/
│   ├── train.py                  # Treino + threshold por CV
│   ├── evaluate.py               # Avaliação
│   └── generate_synthetic.py     # Dataset sintético para CI / clone limpo
├── src/churn/
│   ├── api/
│   │   ├── main.py               # FastAPI (500 genérico)
│   │   ├── schemas.py            # Pydantic com Literal
│   │   └── service.py            # ModelService + skops allowlist
│   ├── config.py
│   ├── data.py                   # DatasetLoader (validação)
│   ├── drift.py                  # DriftMonitor (janela)
│   ├── metrics.py                # Métricas Prometheus
│   └── preprocessing.py          # Pipeline + referência de drift
├── tests/                        # 32 testes
├── docker-compose.yml            # name: churn-service; imagens pinadas
├── Dockerfile                    # non-root (appuser)
├── prometheus.yml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── shell.nix
└── DIARIO.md
```

---

## 🗺️ Roadmap (CRISP-DM + MLOps)

| Fase | Entregável | Estado |
|------|------------|--------|
| 1–2 | Setup + EDA | Concluído |
| 3–6 | Dados, preparação e referência de drift | Concluído |
| 7–8 | Modelação + threshold por CV | Concluído |
| 9–10 | API FastAPI, Docker e CI/CD | Concluído |
| 11 | Métricas Prometheus | Concluído |
| 12 | Drift Monitor (janela) | Concluído |
| 13 | Explicabilidade via coeficientes | Concluído |
| 14 | Dashboard Grafana provisionado | Concluído |
| 15 | Correções de revisão (fairness, segurança, validação, threshold, hardening) | Concluído |
| 16 | Entrega final + relatório | Em curso |

---

## 🧪 Testes

```bash
python -m pytest tests/ -v --cov=src/
```

**32 testes** cobrem:
- **API** (12): health, previsão válida, validação 422, outliers, categorias desconhecidas, threshold
- **Dados** (7): schema, categorias, IBM bug, file not found, empty dataframe
- **Preprocessing** (7): estrutura, NaN, unknown category, determinismo, data leakage, drift reference
- **Validação híbrida** (1): schema sintético vs real
- **Ambiente** (5): Python version, imports, dependências, modelo, drift reference

---

## ⚠️ Limitações

- O score de drift é um early-warning por janela, não PSI batch.
- A matriz de custos assume taxa de retenção fixa; em produção seria estimada causalmente.
- Auditoria de equidade post-hoc e calibração formal (CalibratedClassifierCV) ficam no roadmap.
- Sem autenticação ativa na API (protótipo académico).
- O `pip-audit` bloqueante pode exigir atualização de dependências quando surgem novos CVEs.

---

## 📜 Licença

Código sob licença MIT. O dataset *Telco Customer Churn* não está incluído neste repositório por questões de licença. Descarrega-o do [Kaggle](https://www.kaggle.com/blastchar/telco-customer-churn) e guarda-o como `data/raw/telco_churn.csv`.

---

## 👤 Autor

**Ernelson Barros**, Engenharia Informática, ISLA Gaia
Unidade curricular: Inteligência Artificial · Docente: Prof. Jorge Duque
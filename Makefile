VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: setup data-synthetic train test up down logs clean

# Configura o ambiente local (clone limpo)
setup:
	@echo "🔧 Setting up environment..."
	cp -n .env.example .env || true
	python3.13 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -r requirements-dev.txt
	$(PIP) install -e .
	@echo "✅ Environment ready. Run 'make data-synthetic' then 'make train'."

# Gera dataset sintético (para clone limpo / CI, sem expor o dataset real)
data-synthetic:
	$(PY) scripts/generate_synthetic.py

# Treina o modelo e gera a referência de drift
train:
	@echo "🧠 Training model..."
	$(PY) scripts/train.py
	@echo "✅ Model trained and drift reference generated."

# Corre os testes
test:
	@echo "🧪 Running tests..."
	$(PY) -m pytest tests/ -v

# Sobe a infraestrutura Docker
up:
	@echo "🚀 Starting services..."
	docker compose up --build -d
	@echo "✅ Services running. API: http://localhost:8000 | Grafana: http://localhost:3000"

# Para a infraestrutura
down:
	@echo "🛑 Stopping services..."
	docker compose down

# Vê os logs
logs:
	docker compose logs -f api

# Limpa artefactos
clean:
	rm -rf $(VENV) __pycache__ .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
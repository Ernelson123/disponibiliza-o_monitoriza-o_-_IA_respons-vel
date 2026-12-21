.PHONY: setup train test up down logs clean

# Configura o ambiente local (clone limpo)
setup:
	@echo "🔧 Setting up environment..."
	cp .env.example .env
	python3.13 -m venv .venv
	source .venv/bin/activate && pip install -r requirements.txt && pip install -r requirements-dev.txt && pip install -e .
	@echo "✅ Environment ready. Run 'make train' to generate the model."

# Treina o modelo e gera a referência de drift
train:
	@echo "🧠 Training model..."
	python scripts/train.py
	@echo "✅ Model trained and drift reference generated."

# Corre os testes
test:
	@echo "🧪 Running tests..."
	python -m pytest tests/ -v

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
	rm -rf .venv __pycache__ .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
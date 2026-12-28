# Fase 10: Dockerfile para a API de Churn
# python:3.13-slim (imagem leve, tag fixa, não :latest)
FROM python:3.13-slim

WORKDIR /app

# Dependências primeiro (cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Código + pacote local
COPY src/ ./src/
COPY pyproject.toml .
RUN pip install --no-cache-dir -e .

# Modelo treinado
COPY models/ ./models/

# Segurança: correr como utilizador não-root (least privilege)
RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "churn.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
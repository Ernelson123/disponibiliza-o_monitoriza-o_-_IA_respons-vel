# Fase 10: Dockerfile para a API de Churn
# Usamos python:3.13-slim para manter a imagem leve e segura
FROM python:3.13-slim

# Definir diretório de trabalho
WORKDIR /app

# Copiar apenas os requisitos primeiro (para aproveitar o cache do Docker)
COPY requirements.txt .

# Instalar dependências
# --no-cache-dir reduz o tamanho da imagem
RUN pip install --no-cache-dir -r requirements.txt

# Copiar o código fonte
COPY src/ ./src/
COPY pyproject.toml .

# Instalar o nosso pacote local em modo editável (ou normal)
RUN pip install -e .

# Copiar o modelo treinado (Opcional: podes também montar via volume)
# Se o modelo mudar frequentemente, é melhor montar via docker-compose (ver abaixo)
COPY models/ ./models/

# Expor a porta da API
EXPOSE 8000

# Comando para iniciar o servidor Uvicorn
# --host 0.0.0.0 é obrigatório para o Docker aceitar conexões externas
CMD ["uvicorn", "churn.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
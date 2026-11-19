FROM python:3.13-slim

WORKDIR /opt/rag
COPY rag-qdrant/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rag-qdrant/rag_qdrant ./rag_qdrant

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
CMD ["python", "-m", "rag_qdrant.service"]

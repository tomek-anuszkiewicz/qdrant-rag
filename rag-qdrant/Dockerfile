FROM python:3.14-slim-trixie AS base

WORKDIR /opt/rag
COPY rag-qdrant/requirements.txt .

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
CMD ["python", "-m", "rag_qdrant.service"]

FROM base AS cuda
RUN sed 's/^fastembed>=/fastembed-gpu>=/' requirements.txt > /tmp/requirements-gpu.txt \
    && pip install --no-cache-dir -r /tmp/requirements-gpu.txt 'onnxruntime-gpu[cuda,cudnn]>=1.32,<1.33' \
    && rm /tmp/requirements-gpu.txt \
    && find /usr/local/lib -path '*/site-packages/nvidia/*/lib' -type d > /etc/ld.so.conf.d/rag-cuda.conf \
    && ldconfig
COPY rag-qdrant/rag_qdrant ./rag_qdrant

FROM base AS cpu
RUN pip install --no-cache-dir -r requirements.txt
COPY rag-qdrant/rag_qdrant ./rag_qdrant

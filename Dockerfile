FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DOCUFCN_PYTHON=/app/.venv-docufcn/bin/python \
    DOCUFCN_WORKER=/app/scripts/docufcn_worker.py

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && pip install uv

COPY src ./src
COPY scripts ./scripts
COPY web_static ./web_static
COPY README.md .

RUN bash scripts/setup_docufcn_env.sh \
    && mkdir -p outputs data/raw data/samples data/server_images

EXPOSE 8000

CMD ["uvicorn", "src.web_app:app", "--host", "0.0.0.0", "--port", "8000"]

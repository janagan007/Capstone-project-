# One image for both the API and the dashboard (different commands in docker-compose.yml)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# CPU-only PyTorch first (much smaller image than the CUDA build)
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN grep -v '^torch==' requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt

COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
COPY .streamlit ./.streamlit
RUN pip install --no-deps -e .

# run as an unprivileged user
RUN useradd --create-home --uid 10001 appuser && mkdir -p /app/logs && chown appuser /app/logs
USER appuser

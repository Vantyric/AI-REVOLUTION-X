FROM python:3.12-slim
WORKDIR /app
COPY LICENSE README.md pyproject.toml ./
COPY src/revolution_x/ ./src/revolution_x/
RUN pip install --no-cache-dir ".[portable]" "gunicorn==23.0.0"
USER 65532:65532
ENV HF_HUB_OFFLINE=1 RX_BACKEND=transformers RX_MODEL=/model PYTHONDONTWRITEBYTECODE=1
EXPOSE 8000
CMD ["gunicorn","--bind","0.0.0.0:8000","--workers","1","--threads","2","--timeout","180","--limit-request-line","2048","revolution_x.serving:from_environment()"]

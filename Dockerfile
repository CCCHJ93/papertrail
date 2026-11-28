FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 DATA_DIR=/app/data HF_HOME=/app/model-cache
COPY requirements.txt requirements-local.txt ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements-local.txt
COPY app ./app
COPY scripts ./scripts
COPY evaluation ./evaluation
RUN useradd --create-home --uid 10001 paper && mkdir -p /app/data /app/model-cache && chown -R paper:paper /app
USER paper
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import os,urllib.request; t=os.getenv('APP_ACCESS_TOKEN',''); r=urllib.request.Request('http://127.0.0.1:8000/api/health',headers={'Authorization':'Bearer '+t}); urllib.request.urlopen(r,timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

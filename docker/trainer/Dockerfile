FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY docker/trainer/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY mlops_core.py api.py ./
RUN mkdir -p /shared/data /shared/models /shared/reports
EXPOSE 8000
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--bind", "0.0.0.0:8000", "api:app", "--timeout", "600"]

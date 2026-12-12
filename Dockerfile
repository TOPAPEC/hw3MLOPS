FROM python:3.12.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY requirements.lock ./
RUN python -m pip install --no-cache-dir -r requirements.lock

COPY app.py cli.py domain.py model.py storage.py settings.json prompts.json trace.html ./
COPY data ./data
COPY eval ./eval
COPY tests ./tests
COPY tools ./tools

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

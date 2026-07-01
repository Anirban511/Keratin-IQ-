# ── KeratinIQ backend image ───────────────────────────────────────────────────
# Stub mode by default (small, fast). For real-model mode, add a stage that
# also installs requirements-ml.txt and copies the model weights.

FROM python:3.11-slim

WORKDIR /app

# system deps (psycopg2 needs gcc + libpq)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# install python deps first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy the app
COPY . .

# Render/Railway provide $PORT; default to 8000 locally
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]

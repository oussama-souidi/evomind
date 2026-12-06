# Stage 1: build the React frontend (Vite) into static files.
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Python runtime (training code + API server), serving the built frontend.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    MPLBACKEND=Agg \
    WEB_DIR=/srv/web

WORKDIR /app

# CPU-only torch first: the CUDA wheel is ~10x larger and gives no speedup for a 1.2k-parameter network.
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Outside /app so the compose bind mount (.:/app) doesn't hide it.
COPY --from=web /web/dist /srv/web

EXPOSE 8501
CMD ["python", "-m", "dashboard.server"]

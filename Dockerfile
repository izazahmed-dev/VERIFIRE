# Stage 1: Build React + Vite + Tailwind production bundle
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --silent
COPY frontend/ ./
# Empty base URL so frontend uses same-origin /api/* when served by FastAPI
ENV VITE_API_BASE_URL=""
RUN npm run build

# Stage 2: Python FastAPI + Local ML Inference Runtime
FROM python:3.13-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY ml/ ./ml/
COPY backend/ ./backend/
COPY artifacts/ ./artifacts/
COPY data/processed/ ./data/processed/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

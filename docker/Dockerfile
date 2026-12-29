FROM node:22-slim AS frontend
WORKDIR /build/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt ./
RUN grep -v '^ruff' requirements.txt > /tmp/runtime-requirements.txt \
    && pip install -r /tmp/runtime-requirements.txt \
    && rm /tmp/runtime-requirements.txt
COPY observatory ./observatory
COPY --from=frontend /build/observatory/static/views.js ./observatory/static/views.js
COPY examples ./examples
RUN useradd --uid 10001 --create-home observatory && mkdir -p /app/artifacts && chown observatory:observatory /app/artifacts
USER observatory
EXPOSE 8000
CMD ["python", "-m", "observatory", "serve", "--port", "8000"]

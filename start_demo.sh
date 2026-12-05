#!/usr/bin/env bash
set -e
echo "Starting Lightweight LLM Privacy & Policy Gateway Demo..."
echo "Open in browser: http://127.0.0.1:8000"
echo "OpenAPI Swagger: http://127.0.0.1:8000/docs"
GATEWAY_MODE=${GATEWAY_MODE:-active} uvicorn privacy_gateway.server:app --host 127.0.0.1 --port 8000

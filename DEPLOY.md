# Deploying the Lightweight LLM Privacy Gateway

## 1. Local Deployment (Uvicorn / FastAPI)
```bash
# Active mode (pseudonymizes PII, blocks exfiltration, enforces HITL)
GATEWAY_MODE=active uvicorn privacy_gateway.server:app --host 0.0.0.0 --port 8000

# Shadow mode (observes and logs without modifying user prompts or blocking)
GATEWAY_MODE=shadow uvicorn privacy_gateway.server:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

## 2. Docker Deployment
```bash
docker compose up --build -d
curl http://localhost:8000/health
```

## 3. Quick API Smoke Test
```bash
# Inbound PII scrubbing + deterministic token explanation
curl -X POST http://localhost:8000/v1/inbound \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1","session_id":"s1","prompt":"Call 01712345678 or email rahim@example.com","include_explanation":true}'

# Outbound policy + re-identification
curl -X POST http://localhost:8000/v1/outbound \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1","session_id":"s1","raw_llm_response":"We will reach out to [PHONE_NUMBER_1]."}'

# Verify SHA-256 immutable audit log
curl http://localhost:8000/v1/audit/verify
```

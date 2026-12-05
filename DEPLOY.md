# Deploying the Lightweight LLM Privacy Gateway

## 1. Local Deployment with Live Multilingual DistilBERT (Recommended for Demos)
1. Train and save the multilingual DistilBERT checkpoint once (`~2–3 min` on Apple Silicon MPS / GPU):
   ```bash
   python3 train_gateway_model.py
   ```
   This exports the fine-tuned model to `models/distilbert_privacy/`.
2. Launch the FastAPI Gateway + Interactive Web Dashboard:
   ```bash
   ./start_demo.sh
   ```
3. Verify the neural model is active:
   ```bash
   curl http://127.0.0.1:8000/health
   # Expect: "detection_engine": "hybrid_distilbert_regex", "neural_model_loaded": true
   ```
   Open `http://127.0.0.1:8000` for the Web Dashboard or `http://127.0.0.1:8000/docs` for Swagger API docs.

---

## 2. Free Public Cloud Deployment — Render.com (2 Minutes, $0)
This repo includes `render.yaml` and a `$PORT`-aware `Dockerfile`:
1. Go to [https://render.com](https://render.com) → **New +** → **Blueprint**.
2. Connect your GitHub repository: `meetmehedi/llm-privacy-gateway`.
3. Render automatically reads `render.yaml` and deploys your live public HTTPS URL (e.g., `https://llm-privacy-gateway.onrender.com`).
4. Paste that HTTPS URL into the **Chrome Extension popup → Gateway URL → Save** to protect browsers anywhere in the world!

---

## 3. Free Public Cloud Deployment with Full DistilBERT — Hugging Face Spaces (16 GB RAM, $0)
1. Create a new Space at [https://huggingface.co/new-space](https://huggingface.co/new-space) → SDK: **Docker** → Hardware: **CPU basic (16 GB RAM, Free)**.
2. Connect this repo (or push `Dockerfile`, `privacy_gateway/`, `requirements.txt`, and your `models/distilbert_privacy/` folder).
3. Hugging Face Spaces routes port `7860` automatically (`PORT=7860`).

---

## 4. Docker Compose (Self-Hosted Server / Campus Lab)
```bash
docker compose up --build -d
curl http://localhost:8000/health
```

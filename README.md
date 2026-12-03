# Lightweight Privacy and Policy Gateway for Multilingual LLM and AI Agent Pipelines

Official artifact and reproducibility repository for the manuscript:

> **A Lightweight, Self-Hosted Privacy and Policy Gateway for Multilingual LLM and AI Agent Pipelines: Multi-Path Leakage Defense, Human-Factor Protection and Production Verification**  
> Md. Mehedi Hasan, Abdul Al Mahin, Marjanah Afrose, Farhad Hosen, Zishan Ahmmed and Md. Abdul Based  
> *Department of Computer Science & Engineering, Dhaka International University, Dhaka, Bangladesh*

---

## Overview

This repository provides a self-hosted, edge-deployable **Privacy and Policy Gateway** that protects user data across nine leak paths in multilingual (English, Bengali and Banglish) LLM and AI agent pipelines:

- **Input Guard & Deterministic Explainer (`privacy_gateway/core/detector/`):** Hybrid regex + multilingual `DistilBERT` detector (`0.9996` F1 at `0.250 ms` on real EN/BN benchmarks — **89.2× faster** than Microsoft Presidio) paired with leave-one-out marginal token attribution.
- **Ephemeral Pseudonymization Vault (`privacy_gateway/core/pseudonymizer/`):** Reversible, in-memory entity masking (`[PERSON_1]`, `[PHONE_NUMBER_1]`, `[NATIONAL_ID_1]`) with exact local re-identification.
- **Out-of-Band Egress Guard, Policy-as-Code, MCP Least-Privilege & HITL (`privacy_gateway/core/egress/`, `privacy_gateway/core/policy/`):** Blocks Markdown/HTML 1-pixel leaks, Base64/URL smuggling, EchoLeak tool exfiltration, CurXecute MCP RCE, iMIST multi-turn read-to-egress tainting, and enforces signed HMAC-SHA256 Human-in-the-Loop (HITL) approval for high-stakes tool calls.
- **Deterministic Isolation & Immutable Audit Logging (`privacy_gateway/core/isolation/`):** Ownership-tagged RAG with HMAC provenance and write-time poisoning filters, Zero-Trust session-token memory isolation with TTL and hard deletion, and PII-scrubbed SHA-256 hash-chained audit logs.
- **Production FastAPI Microservice (`privacy_gateway/server.py`, `Dockerfile`, `docker-compose.yml`):** Supports `ACTIVE`, `SHADOW`, and `AUDIT_ONLY` modes, sustaining **1,041.1 req/s** with zero HTTP errors under formal V&V.

---

## Key Empirical Results

| Evaluation | Benchmark / Suite | Headline Result | Result Snapshot |
|---|---|---|---|
| **RQ1 & RQ2** | Real WikiANN EN/BN + BBC XL-Sum (11,500 samples, 10-fold CV) | DistilBERT `F1 = 0.9996`, `AUROC = 0.9999`, `0.250 ms` (`89.2×` faster than Presidio); InfoNCE vs. CE null result ($p=0.591$) | `thesis_results/rq1_rq2_10fold_results.csv` |
| **Modern Baselines** | Real EN+BN (`DistilBERT` vs `mBERT-base` vs `Flan-T5-small` LLM-Judge) | DistilBERT (`4.83 ms`, AUC `0.997`) matches 12-layer mBERT (`9.18 ms`, AUC `0.993`) at `1.9×` speedup; Flan-T5 LLM-Judge fails (`F1=0.000`, `116.4 ms`) | `thesis_results/tdsc_modern_baselines.json` |
| **RQ3 Utility** | CoNLL-2003 ($N=1,780$) | Mean ROUGE-L `0.6602 ± 0.2317` (95% bootstrap CI `[0.650, 0.671]`) | `thesis_results/rq3_rouge_snapshot.json` |
| **RQ4 Policy-as-Code** | Expanded 100-scenario agentic exploit suite | **60/60 (100%)** attacks stopped, **0/40 (0%)** false blocks, `0.003 ms` p50 | `thesis_results/rq4_expanded_snapshot.json` |
| **RQ5 Isolation & Logs** | 1,000 RAG + 300 poisoning + 500 memory + 2,000 log PII tokens | **0/1,000** RAG leaks, **200/200** poison blocks, **0/500** memory leaks, **0/2,000** residual log PII | `thesis_results/rq5_isolation_snapshot.json` |
| **RQ6 Side Channel** | 2,000 BBC XL-Sum Bengali articles ($B=40$ bucket padding) | Honest negative result: attacker accuracy unchanged at `95.87%` | `thesis_results/rq6_sidechannel_snapshot.json` |
| **RQ7 Memorization / MIA** | Fine-tuned `distilgpt2` (unprotected vs. scrubbed + dedup + DP) | Canary PPL `3.36 → 1,084.08` ($322\times$), MIA AUROC `1.000 → 0.717` (DP perplexity cost reported) | `thesis_results/rq7_memorization_snapshot.json` |
| **RQ8 Shadow Mode** | 4,500-query simulated multilingual stream | `0.000%` FPR, `0.057%` FNR, `0.314 ms` p99 latency | `thesis_results/rq8_shadow_snapshot.json` |
| **RQ9 Human Factors** | 1,000 Bangla/Banglish psychological, cultural & family samples | Regex `0%` recall; Keyword filter `94.4%` FPR; DistilBERT `0.0%` FPR; HITL stops `30/30` urgent kinship tool calls | `thesis_results/rq9_psych_cultural_snapshot.json` |
| **OOD Generalization** | 160 unseen colloquial Banglish & RQ9 sentences (0% template overlap) | Strong OOD separability (`AUROC = 0.931` Banglish, `0.960` RQ9); exposes threshold shift motivating shadow calibration | `thesis_results/tdsc_unseen_generalization.json` |
| **Live FastAPI Agent ASR** | 30 live multi-turn indirect injection workflows + 15 benign flows | Attack Success Rate `100.0% → 0.0%`, benign completion `100.0%`, `3.94 ms` p50 overhead | `thesis_results/tdsc_live_agent_asr.json` |
| **Formal Production V&V** | `pytest` + artifact verification + 1,200-req load & 8-worker concurrency | **17/17** pytest PASS, **43/43** checks PASS, **1,041.1 req/s**, **0** HTTP errors, intact SHA-256 chain | `thesis_results/VV_VALIDATION_REPORT.md` |

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
pip install fastapi uvicorn httpx pytest
```

### 2. Run the FastAPI Privacy Gateway Locally or via Docker
```bash
# Active mode (pseudonymizes PII, blocks exfiltration, enforces HITL)
GATEWAY_MODE=active uvicorn privacy_gateway.server:app --host 0.0.0.0 --port 8000

# Shadow mode (observes and logs without mutating prompts or blocking)
GATEWAY_MODE=shadow uvicorn privacy_gateway.server:app --host 0.0.0.0 --port 8000

# Or via Docker Compose
docker compose up --build -d
```
See [DEPLOY.md](DEPLOY.md) for `curl` examples and OpenAPI endpoint details (`/docs`).

### 3. Run Formal Verification & Validation (V&V)
```bash
# Unit, security, Active/Shadow mode pytest suite (17 tests)
pytest tests/test_vv_suite.py -v

# Artifact, figure, and live module verification + 1,200-request load/concurrency stress test
python3 verify_all_results.py
python3 run_vv_validation.py
```

### 4. Reproduce Individual Experiments
```bash
python3 run_experiments.py                 # RQ1, RQ2, RQ3, RQ4 (9-case), RQ6
python3 run_rq4_expanded.py                # RQ4 Expanded (100-scenario Policy-as-Code)
python3 run_rq5_isolation.py               # RQ5 (RAG, poisoning, memory, hash-chained audit log)
python3 run_rq7_memorization.py            # RQ7 (distilgpt2 canary memorization & MIA)
python3 run_rq8_shadow.py                  # RQ8 (Shadow-mode simulation)
python3 run_rq9_psych_cultural.py          # RQ9 (Psychological, cultural & family benchmark)
python3 run_banglish_robustness.py         # Banglish & L0-L3 obfuscation curve
python3 run_tdsc_baselines.py              # DistilBERT vs mBERT-base vs Flan-T5 LLM-Judge
python3 run_tdsc_generalization.py         # 0%-template-overlap OOD stress test
python3 run_tdsc_live_agent.py             # Live FastAPI agent-in-the-loop ASR benchmark
python3 run_comprehensive_error_analysis.py
```

---

## Repository Structure

```text
privacy_gateway/          # Core package (detector, pseudonymizer, egress, policy, isolation, FastAPI server)
tests/                    # Formal pytest V&V suite (Active/Shadow modes, security, isolation, audit log)
thesis_results/           # Reproducible JSON/CSV snapshots, Error Analysis Report, V&V Validation Report
run_*.py                  # Experiment & benchmark scripts (RQ1-RQ9, OOD, baselines, live agent, V&V)
generate_*.py             # Publication figure generators
Dockerfile                # Container image for edge deployment
docker-compose.yml        # Compose configuration
DEPLOY.md                 # Deployment & API smoke-test guide
```

---

## License

Released under the [MIT License](LICENSE). All personal identifiers in synthetic datasets and test suites are strictly synthetic.

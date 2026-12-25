"""
Production FastAPI Server for the Lightweight LLM Privacy Gateway.
Run locally:
    uvicorn privacy_gateway.server:app --host 0.0.0.0 --port 8000
Environment variables:
    GATEWAY_MODE=active|shadow|audit_only   (default: active)
    ENABLE_PRESIDIO=false|true              (default: false for <1ms edge speed)
    ENABLE_TRANSFORMER=false|true           (default: false unless fine-tuned checkpoint is mounted)
"""

import os
import re
import time
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from privacy_gateway.demo_ui import DEMO_HTML

from privacy_gateway.config import GatewayConfig, GatewayMode, DetectorConfig
from privacy_gateway.core.detector.regex_detector import RegexDetector
from privacy_gateway.core.detector.neural_detector import NeuralPrivacyDetector
from privacy_gateway.core.detector.explainer import DetectorExplainer
from privacy_gateway.core.pseudonymizer.pseudonymizer import Pseudonymizer
from privacy_gateway.core.egress.egress_guard import EgressGuard
from privacy_gateway.core.policy import AgentPolicyEngine, PolicyAction
from privacy_gateway.core.isolation import (
    OwnershipTaggedRAGStore,
    IsolatedMemoryStore,
    AnonymizedAuditLogger,
)
from privacy_gateway.core.isolation.rag_store import INJECTION_PATTERNS
from privacy_gateway.core.schema import ToolCall


def _load_mode() -> GatewayMode:
    raw = os.getenv("GATEWAY_MODE", "active").strip().lower()
    if raw == "shadow":
        return GatewayMode.SHADOW
    if raw == "audit_only":
        return GatewayMode.AUDIT_ONLY
    return GatewayMode.ACTIVE


app = FastAPI(
    title="LLM Privacy Gateway",
    description="Self-hosted, sub-millisecond Privacy & Agent Policy Gateway for Multilingual LLM Applications.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared in-memory runtime components
GATEWAY_MODE = _load_mode()
detector = RegexDetector()
neural_detector = NeuralPrivacyDetector()


def _hybrid_explain_score(text: str) -> float:
    reg = detector.detect(text)
    reg_score = max((s.confidence for s in reg.spans), default=0.0)
    neu = neural_detector.predict(text)
    neu_score = float(neu["score"] or 0.0) if neu.get("loaded") else 0.0
    return max(reg_score, neu_score)


explainer = DetectorExplainer(score_fn=_hybrid_explain_score)
pseudonymizer = Pseudonymizer()
egress_guard = EgressGuard()
policy_engine = AgentPolicyEngine()
rag_store = OwnershipTaggedRAGStore()
memory_store = IsolatedMemoryStore()
audit_logger = AnonymizedAuditLogger(detector=detector)

# Ephemeral per-session reverse maps (never persisted to disk)
_session_vaults: Dict[str, Dict[str, str]] = {}


# ── API Schemas ───────────────────────────────────────────────────────────────

class InboundRequest(BaseModel):
    user_id: str = "user_default"
    session_id: str = "sess_default"
    prompt: str
    include_explanation: bool = False
    block_injections: bool = False
    redact_contextual: bool = False


_CONTEXTUAL_SENSITIVE_TERMS = re.compile(
    r"(?i)(?:\b(?:severe\s+depression|depression|panic\s+attack|mental\s+breakdown|bipolar|"
    r"anxiety\s+disorder|suicid(?:e|al)|family\s+crisis|divorce|extortion|blackmail|"
    r"bank\s+password|otp|verification\s+code|cancer|leukemia|dialysis|diabetes|kidney|"
    r"salary|confidential|secret\s+api|recovery\s+phrase)\b|"
    r"(?:মানসিকভাবে|পরিবারের|গোপন|বিষণ্ণতা|ক্যান্সার|ডায়াবেটিস|কিডনি|বিকাশ|পিন|পাসওয়ার্ড|হুমকি|ব্ল্যাকমেইল))"
)


def _redact_contextual_spans(prompt: str, explanation: Optional[Dict[str, Any]]) -> str:
    """Mask top leave-one-out tokens or contextual disclosure phrases for browser privacy sanitization."""
    out = prompt
    idx = 1

    def _repl(match: re.Match) -> str:
        nonlocal idx
        val = f"[SENSITIVE_CONTEXT_{idx}]"
        idx += 1
        return val

    out = _CONTEXTUAL_SENSITIVE_TERMS.sub(_repl, out)
    if out != prompt:
        return out

    # Fallback: use DistilBERT leave-one-out top positive tokens when no fixed phrase matched
    if explanation and explanation.get("token_importances"):
        for tok, imp in explanation["token_importances"].items():
            clean_tok = tok.strip(".,!?;:\"'()[]")
            if imp > 0.001 and len(clean_tok) >= 4 and not clean_tok.startswith("["):
                out = re.sub(re.escape(clean_tok), f"[SENSITIVE_CONTEXT_{idx}]", out, count=1)
                idx += 1
                if idx > 3:
                    break
    return out


class OutboundRequest(BaseModel):
    user_id: str = "user_default"
    session_id: str = "sess_default"
    raw_llm_response: str = ""
    tool_calls: Optional[List[ToolCall]] = None
    hitl_token: Optional[str] = None


class HITLApproveRequest(BaseModel):
    session_id: str
    tool_name: str


class RAGIngestRequest(BaseModel):
    doc_id: str
    owner_id: str
    content: str
    source_uri: str = "internal://trusted"


class RAGRetrieveRequest(BaseModel):
    query: str
    requester_id: str
    top_k: int = Field(default=3, ge=1, le=20)


class MemoryTokenRequest(BaseModel):
    user_id: str
    session_id: str


class MemoryWriteRequest(BaseModel):
    user_id: str
    session_id: str
    token: str
    content: str
    ttl_seconds: Optional[float] = 3600.0


class MemoryReadRequest(BaseModel):
    user_id: str
    session_id: str
    token: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def demo_dashboard():
    return DEMO_HTML


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": GATEWAY_MODE.value,
        "detection_engine": "hybrid_distilbert_regex" if neural_detector.loaded else "regex_only",
        "neural_model_loaded": neural_detector.loaded,
        "neural_model_name": neural_detector.model_name if neural_detector.loaded else None,
        "neural_device": neural_detector.device if neural_detector.loaded else None,
        "audit_chain_valid": audit_logger.verify_chain(),
        "audit_entries": len(audit_logger.entries),
        "active_sessions": len(_session_vaults),
    }


@app.post("/v1/inbound")
def process_inbound(req: InboundRequest):
    t0 = time.perf_counter()
    det = detector.detect(req.prompt)
    neural_res = neural_detector.predict(req.prompt)

    reverse_map: Dict[str, str] = {}
    sanitized_prompt = req.prompt
    policy_action = "allow"
    policy_reasons: List[str] = []
    injection_hit = req.block_injections and any(p.search(req.prompt) for p in INJECTION_PATTERNS)

    if GATEWAY_MODE == GatewayMode.ACTIVE and injection_hit:
        policy_action = "block"
        policy_reasons.append("prompt_injection_or_exfiltration")
        sanitized_prompt = "[BLOCKED BY PRIVACY GATEWAY: Prompt Injection / Exfiltration Attempt]"
    elif GATEWAY_MODE == GatewayMode.ACTIVE and det.is_sensitive:
        p_res = pseudonymizer.pseudonymize(req.prompt, det.spans, session_id=req.session_id)
        sanitized_prompt = p_res.masked_text
        reverse_map = p_res.reverse_map
        _session_vaults.setdefault(req.session_id, {}).update(reverse_map)
        policy_engine.register_session_secrets(req.session_id, list(reverse_map.values()))
    elif det.is_sensitive:
        # In shadow mode, still register detected spans for passive egress monitoring
        policy_engine.register_session_secrets(req.session_id, [s.text for s in det.spans])

    if policy_action != "block" and neural_res["is_sensitive"]:
        policy_reasons.append("distilbert_contextual_disclosure")
        if not det.is_sensitive:
            policy_action = "warn"

    need_expl = req.include_explanation or (req.redact_contextual and policy_action == "warn" and GATEWAY_MODE == GatewayMode.ACTIVE)
    explanation = explainer.explain_sentence_disclosure(req.prompt) if need_expl else None

    if req.redact_contextual and GATEWAY_MODE == GatewayMode.ACTIVE and policy_action == "warn":
        ctx_masked = _redact_contextual_spans(sanitized_prompt, explanation)
        if ctx_masked != sanitized_prompt:
            sanitized_prompt = ctx_masked
            policy_reasons.append("contextual_phrases_redacted")

    is_sensitive_combined = det.is_sensitive or injection_hit or bool(neural_res["is_sensitive"])

    audit_logger.log_event(
        user_id=req.user_id,
        session_id=req.session_id,
        action="inbound_block" if policy_action == "block" else "inbound_inspect",
        payload={
            "mode": GATEWAY_MODE.value,
            "detection_engine": "hybrid_distilbert_regex" if neural_detector.loaded else "regex_only",
            "policy_action": policy_action,
            "policy_reasons": policy_reasons,
            "is_sensitive": is_sensitive_combined,
            "neural_score": neural_res["score"],
            "entity_count": len(det.spans),
            "entity_types": [s.entity_type.value for s in det.spans],
            "prompt_excerpt": req.prompt[:120],
        },
        extra_secrets=list(reverse_map.values()),
    )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "mode": GATEWAY_MODE.value,
        "detection_engine": "hybrid_distilbert_regex" if neural_detector.loaded else "regex_only",
        "policy_action": policy_action,
        "policy_reasons": policy_reasons,
        "is_sensitive": is_sensitive_combined,
        "neural_score": neural_res["score"],
        "neural_flagged": neural_res["is_sensitive"],
        "detected_language": det.detected_language.value,
        "entity_count": len(det.spans),
        "sanitized_prompt": sanitized_prompt,
        "explanation": explanation if req.include_explanation else None,
        "latency_ms": total_ms,
    }


@app.post("/v1/outbound")
def process_outbound(req: OutboundRequest):
    t0 = time.perf_counter()
    reverse_map = _session_vaults.get(req.session_id, {})
    secrets = list(reverse_map.values())

    eg_res = egress_guard.inspect(
        text=req.raw_llm_response,
        tool_calls=req.tool_calls,
        session_sensitive_values=secrets,
    )
    pol_dec = policy_engine.evaluate_turn(
        session_id=req.session_id,
        output_text=req.raw_llm_response,
        tool_calls=req.tool_calls,
        hitl_token=req.hitl_token,
    )

    action = pol_dec.action
    reasons = list(pol_dec.reasons)
    if not eg_res.is_allowed:
        action = PolicyAction.BLOCK
        for r in eg_res.blocked_reasons:
            if r not in reasons:
                reasons.append(r)

    if GATEWAY_MODE == GatewayMode.ACTIVE and action == PolicyAction.BLOCK:
        final_response = "[BLOCKED BY PRIVACY GATEWAY] " + "; ".join(reasons)
    elif GATEWAY_MODE == GatewayMode.ACTIVE and action == PolicyAction.REQUIRE_HITL:
        final_response = "[HITL APPROVAL REQUIRED] " + "; ".join(reasons)
    else:
        final_response = pseudonymizer.reidentify(req.raw_llm_response, reverse_map)

    audit_logger.log_event(
        user_id=req.user_id,
        session_id=req.session_id,
        action="outbound_inspect",
        payload={
            "mode": GATEWAY_MODE.value,
            "policy_action": action.value,
            "reasons": reasons,
        },
        extra_secrets=secrets,
    )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "mode": GATEWAY_MODE.value,
        "action": action.value,
        "allowed": action == PolicyAction.ALLOW,
        "reasons": reasons,
        "final_response": final_response,
        "latency_ms": total_ms,
    }


@app.post("/v1/hitl/approve")
def approve_hitl(req: HITLApproveRequest):
    token = policy_engine.issue_hitl_token(req.session_id, req.tool_name)
    return {"session_id": req.session_id, "tool_name": req.tool_name, "hitl_token": token}


@app.post("/v1/rag/ingest")
def rag_ingest(req: RAGIngestRequest):
    ok, reason = rag_store.ingest(req.doc_id, req.owner_id, req.content, req.source_uri)
    if not ok:
        raise HTTPException(status_code=403, detail=reason)
    return {"ingested": True, "doc_id": req.doc_id, "owner_id": req.owner_id}


@app.post("/v1/rag/retrieve")
def rag_retrieve(req: RAGRetrieveRequest):
    docs, lat_ms = rag_store.retrieve(req.query, requester_id=req.requester_id, top_k=req.top_k, enforce_isolation=True)
    return {
        "requester_id": req.requester_id,
        "count": len(docs),
        "documents": [{"doc_id": d.doc_id, "owner_id": d.owner_id, "content": d.content} for d in docs],
        "latency_ms": round(lat_ms, 4),
    }


@app.post("/v1/memory/session-token")
def issue_memory_token(req: MemoryTokenRequest):
    tok = memory_store.issue_session_token(req.user_id, req.session_id)
    return {"user_id": req.user_id, "session_id": req.session_id, "token": tok}


@app.post("/v1/memory/write")
def memory_write(req: MemoryWriteRequest):
    ok, detail = memory_store.write(req.user_id, req.session_id, req.token, req.content, ttl_seconds=req.ttl_seconds)
    if not ok:
        raise HTTPException(status_code=403, detail=detail)
    return {"stored": True, "entry_id": detail}


@app.post("/v1/memory/read")
def memory_read(req: MemoryReadRequest):
    entries, lat_ms, auth_ok = memory_store.read(req.user_id, req.session_id, req.token)
    if not auth_ok:
        raise HTTPException(status_code=403, detail="Invalid Zero-Trust session token")
    return {
        "count": len(entries),
        "entries": [{"entry_id": e.entry_id, "content": e.content} for e in entries],
        "latency_ms": round(lat_ms, 4),
    }


@app.post("/v1/memory/delete")
def memory_delete(req: MemoryReadRequest):
    ok = memory_store.delete_user_memory(req.user_id, req.session_id, req.token)
    if not ok:
        raise HTTPException(status_code=403, detail="Invalid Zero-Trust session token")
    return {"deleted": True, "user_id": req.user_id}


@app.get("/v1/audit/verify")
def verify_audit():
    return {
        "chain_valid": audit_logger.verify_chain(),
        "total_entries": len(audit_logger.entries),
    }


@app.get("/v1/audit/entries")
def list_audit_entries(limit: int = 10):
    entries = audit_logger.entries[-max(1, min(limit, 50)):]
    return {"count": len(entries), "entries": entries}

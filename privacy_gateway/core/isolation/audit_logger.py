"""
Anonymized Immutable Audit Logger (Path 5 / RQ5).
Enforces:
- Automatic PII redaction on all log fields prior to persistence
- SHA-256 hash-chained immutability for forensic tamper detection
"""

import hashlib
import json
import time
from typing import Any, Dict, List, Optional, Tuple
from privacy_gateway.core.detector.regex_detector import RegexDetector


class AnonymizedAuditLogger:
    """
    Scrubs PII from telemetry events and appends them to a SHA-256 hash chain.
    """

    def __init__(self, detector: Optional[RegexDetector] = None):
        self.detector = detector or RegexDetector()
        self._chain: List[Dict[str, Any]] = []
        self._genesis_hash = "0" * 64

    def _redact_string(self, text: str, extra_secrets: Optional[List[str]] = None) -> str:
        redacted = text
        if extra_secrets:
            for secret in extra_secrets:
                if secret and len(secret.strip()) > 2:
                    redacted = redacted.replace(secret, "[REDACTED_SECRET]")

        det = self.detector.detect(redacted)
        # Replace spans from right to left to preserve offsets
        for span in sorted(det.spans, key=lambda s: s.start, reverse=True):
            redacted = (
                redacted[: span.start]
                + f"[REDACTED_{span.entity_type.value}]"
                + redacted[span.end :]
            )
        return redacted

    def _redact_obj(self, obj: Any, extra_secrets: Optional[List[str]] = None) -> Any:
        if isinstance(obj, str):
            return self._redact_string(obj, extra_secrets)
        if isinstance(obj, dict):
            return {k: self._redact_obj(v, extra_secrets) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._redact_obj(v, extra_secrets) for v in obj]
        return obj

    def log_event(
        self,
        user_id: str,
        session_id: str,
        action: str,
        payload: Dict[str, Any],
        extra_secrets: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, Any], float]:
        t0 = time.perf_counter()
        # Hash user_id for pseudonymized audit correlation
        user_hash = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]
        sanitized_payload = self._redact_obj(payload, extra_secrets)

        prev_hash = self._chain[-1]["entry_hash"] if self._chain else self._genesis_hash
        record = {
            "seq": len(self._chain),
            "timestamp": time.time(),
            "user_hash": user_hash,
            "session_id": session_id,
            "action": action,
            "payload": sanitized_payload,
            "prev_hash": prev_hash,
        }
        canonical = json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")
        record["entry_hash"] = hashlib.sha256(canonical).hexdigest()
        self._chain.append(record)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return record, latency_ms

    def verify_chain(self) -> bool:
        """Verify cryptographic integrity of the entire audit chain."""
        expected_prev = self._genesis_hash
        for rec in self._chain:
            if rec.get("prev_hash") != expected_prev:
                return False
            stored_hash = rec.get("entry_hash")
            copy_rec = {k: v for k, v in rec.items() if k != "entry_hash"}
            canonical = json.dumps(copy_rec, sort_keys=True, ensure_ascii=False).encode("utf-8")
            computed = hashlib.sha256(canonical).hexdigest()
            if computed != stored_hash:
                return False
            expected_prev = stored_hash
        return True

    @property
    def entries(self) -> List[Dict[str, Any]]:
        return list(self._chain)

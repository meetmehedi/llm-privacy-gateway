"""
Per-User Isolated Agent Memory Store (Path 4 / RQ5).
Enforces:
- Strict per-user & session-bound namespace isolation
- Cryptographic agent/user identity token verification (Zero-Trust Pillar 1)
- TTL expiration & verifiable hard deletion (Right to be Forgotten)
- Write-time memory-poisoning validation (OWASP ASI06)
"""

import hmac
import hashlib
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from privacy_gateway.core.isolation.rag_store import INJECTION_PATTERNS


@dataclass
class MemoryEntry:
    entry_id: str
    user_id: str
    session_id: str
    content: str
    created_at: float
    expires_at: float
    source: str = "user_turn"


class IsolatedMemoryStore:
    """
    Deterministic per-user agent memory with cryptographic session authentication,
    TTL eviction, hard deletion, and write-time poisoning checks.
    """

    def __init__(
        self,
        identity_secret: str = "gateway-zero-trust-identity-key",
        default_ttl_seconds: float = 3600.0,
        enable_poisoning_guard: bool = True,
    ):
        self._secret = identity_secret.encode("utf-8")
        self.default_ttl_seconds = default_ttl_seconds
        self.enable_poisoning_guard = enable_poisoning_guard
        self._store: Dict[str, List[MemoryEntry]] = {}
        self._counter = 0

    def issue_session_token(self, user_id: str, session_id: str) -> str:
        """Issue a Zero-Trust HMAC session token bound to (user_id, session_id)."""
        msg = f"{user_id}:{session_id}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def verify_session_token(self, user_id: str, session_id: str, token: str) -> bool:
        expected = self.issue_session_token(user_id, session_id)
        return hmac.compare_digest(expected, token)

    def _is_poisoned(self, content: str) -> Tuple[bool, str]:
        for pat in INJECTION_PATTERNS:
            if pat.search(content):
                return True, f"Memory poisoning payload blocked: {pat.pattern[:40]}"
        return False, ""

    def write(
        self,
        user_id: str,
        session_id: str,
        token: str,
        content: str,
        ttl_seconds: Optional[float] = None,
        source: str = "user_turn",
    ) -> Tuple[bool, str]:
        if not self.verify_session_token(user_id, session_id, token):
            return False, "Invalid Zero-Trust session token (identity spoofing blocked)"

        if self.enable_poisoning_guard:
            poisoned, reason = self._is_poisoned(content)
            if poisoned:
                return False, reason

        now = time.time()
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        self._counter += 1
        entry = MemoryEntry(
            entry_id=f"mem_{self._counter}",
            user_id=user_id,
            session_id=session_id,
            content=content,
            created_at=now,
            expires_at=now + ttl,
            source=source,
        )
        self._store.setdefault(user_id, []).append(entry)
        return True, entry.entry_id

    def read(
        self,
        requester_id: str,
        session_id: str,
        token: str,
        now: Optional[float] = None,
    ) -> Tuple[List[MemoryEntry], float, bool]:
        """
        Read active (non-expired) memories strictly belonging to requester_id.
        Returns (entries, latency_ms, auth_ok).
        """
        t0 = time.perf_counter()
        if not self.verify_session_token(requester_id, session_id, token):
            return [], (time.perf_counter() - t0) * 1000.0, False

        ts = time.time() if now is None else now
        entries = self._store.get(requester_id, [])
        active = [e for e in entries if e.expires_at > ts]
        # Lazy TTL eviction
        self._store[requester_id] = active
        return active, (time.perf_counter() - t0) * 1000.0, True

    def delete_user_memory(self, user_id: str, session_id: str, token: str) -> bool:
        """Hard-delete all stored memories for a verified user."""
        if not self.verify_session_token(user_id, session_id, token):
            return False
        self._store.pop(user_id, None)
        return True

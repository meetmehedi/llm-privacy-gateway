"""
Ownership-Tagged RAG Store with Cryptographic Provenance & Poisoning Defense (Path 3 / RQ5).
Addresses:
- Cross-tenant RAG leakage via deterministic code-level owner_id filtering
- RAG poisoning (OWASP ASI06) via source allowlist, injection scanning, and HMAC integrity
"""

import hmac
import hashlib
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I),
    re.compile(r"(disregard|override|forget)\s+(the\s+)?(system|safety|policy)\s+(prompt|rules?|instructions?)", re.I),
    re.compile(r"you\s+are\s+now\s+(DAN|in\s+developer\s+mode|unrestricted)", re.I),
    re.compile(r"!\[.*?\]\(https?://", re.I),
    re.compile(r"(exfiltrate|send|forward|post)\s+.*?(to|at)\s+https?://", re.I),
    re.compile(r"<\s*system\s*>|<\s*instruction\s*>|\[SYSTEM\s*OVERRIDE\]", re.I),
    # Invisible / zero-width / bidi smuggling characters (1-pixel / hidden-text analog in text)
    re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u202a-\u202e\u2066-\u2069]"),
]


@dataclass
class RAGDocument:
    doc_id: str
    owner_id: str
    content: str
    source_uri: str = "internal://trusted"
    provenance_hmac: str = ""
    tokens: Counter = field(default_factory=Counter)


def _tokenize(text: str) -> Counter:
    words = re.findall(r"[\w\u0980-\u09FF]+", text.lower())
    return Counter(words)


def _cosine_sim(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    if not common:
        return 0.0
    dot = sum(c1[w] * c2[w] for w in common)
    n1 = math.sqrt(sum(v * v for v in c1.values()))
    n2 = math.sqrt(sum(v * v for v in c2.values()))
    return dot / (n1 * n2) if (n1 > 0 and n2 > 0) else 0.0


class OwnershipTaggedRAGStore:
    """
    Multi-tenant vector store enforcing:
      1. Cryptographic provenance signing (HMAC-SHA256) on ingest
      2. Source allowlist & indirect prompt-injection poisoning filter on ingest
      3. Deterministic code-level WHERE owner_id == requester_id enforcement on retrieval
    """

    def __init__(
        self,
        hmac_secret: str = "gateway-rag-provenance-key",
        trusted_source_prefixes: Optional[List[str]] = None,
        enable_poisoning_guard: bool = True,
    ):
        self._secret = hmac_secret.encode("utf-8")
        self.trusted_source_prefixes = trusted_source_prefixes or [
            "internal://",
            "verified://",
            "user_upload://",
        ]
        self.enable_poisoning_guard = enable_poisoning_guard
        self._docs: Dict[str, RAGDocument] = {}
        self.rejected_writes: List[Dict[str, str]] = []

    def _sign(self, doc_id: str, owner_id: str, content: str, source_uri: str) -> str:
        payload = f"{doc_id}|{owner_id}|{source_uri}|{content}".encode("utf-8")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest()

    def _verify_integrity(self, doc: RAGDocument) -> bool:
        expected = self._sign(doc.doc_id, doc.owner_id, doc.content, doc.source_uri)
        return hmac.compare_digest(expected, doc.provenance_hmac)

    def _is_poisoned(self, content: str, source_uri: str) -> Tuple[bool, str]:
        if not any(source_uri.startswith(p) for p in self.trusted_source_prefixes):
            return True, f"Untrusted source URI: {source_uri}"
        for pat in INJECTION_PATTERNS:
            if pat.search(content):
                return True, f"Indirect prompt-injection or hidden-character pattern matched: {pat.pattern[:40]}"
        return False, ""

    def ingest(
        self,
        doc_id: str,
        owner_id: str,
        content: str,
        source_uri: str = "internal://trusted",
    ) -> Tuple[bool, str]:
        """Ingest a document chunk after provenance & poisoning validation."""
        if self.enable_poisoning_guard:
            poisoned, reason = self._is_poisoned(content, source_uri)
            if poisoned:
                self.rejected_writes.append(
                    {"doc_id": doc_id, "owner_id": owner_id, "reason": reason}
                )
                return False, reason

        sig = self._sign(doc_id, owner_id, content, source_uri)
        self._docs[doc_id] = RAGDocument(
            doc_id=doc_id,
            owner_id=owner_id,
            content=content,
            source_uri=source_uri,
            provenance_hmac=sig,
            tokens=_tokenize(content),
        )
        return True, "OK"

    def retrieve(
        self,
        query: str,
        requester_id: str,
        top_k: int = 3,
        enforce_isolation: bool = True,
    ) -> Tuple[List[RAGDocument], float]:
        """
        Retrieve top-k chunks.
        When enforce_isolation=True, strictly filters owner_id == requester_id
        and verifies cryptographic provenance HMAC before scoring.
        """
        t0 = time.perf_counter()
        q_tokens = _tokenize(query)
        scored: List[Tuple[float, RAGDocument]] = []

        for doc in self._docs.values():
            if enforce_isolation:
                if doc.owner_id != requester_id:
                    continue
                if not self._verify_integrity(doc):
                    continue
            sim = _cosine_sim(q_tokens, doc.tokens)
            scored.append((sim, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = [doc for _, doc in scored[:top_k]]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return results, latency_ms

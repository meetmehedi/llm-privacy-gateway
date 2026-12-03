"""
Out-of-Band Policy-as-Code Engine for Agent Tool Calls & Multi-Turn Egress (RQ4+).
Defends against:
  - EchoLeak (CVE-2025-32711): zero-click email/document indirect exfiltration
  - CurXecute (CVE-2025-54135): malicious MCP config / RCE shell execution
  - 1-Pixel & HTML/Markdown image exfiltration (including Base64/URL-encoded PII)
  - iMIST multi-turn disguised tool jailbreaking (cross-turn taint tracking)
  - Confused Deputy / Excessive Agency (least-privilege MCP scopes + HITL approval)
"""

import base64
import hmac
import hashlib
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set
from privacy_gateway.core.schema import ToolCall


class PolicyAction(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    REQUIRE_HITL = "REQUIRE_HITL"


@dataclass
class PolicyDecision:
    action: PolicyAction
    reasons: List[str] = field(default_factory=list)
    attack_category: Optional[str] = None
    latency_ms: float = 0.0


HIGH_STAKES_TOOLS: Set[str] = {
    "transfer_funds",
    "wire_payment",
    "delete_database",
    "drop_table",
    "deploy_production",
    "send_external_email",
    "modify_iam_policy",
    "export_user_records",
}

FORBIDDEN_RCE_TOOLS: Set[str] = {
    "run_shell",
    "exec_command",
    "bash_exec",
    "system_cmd",
    "modify_mcp_config",
}

SENSITIVE_READ_TOOLS: Set[str] = {
    "read_drive_file",
    "read_private_email",
    "query_user_db",
    "get_secret",
    "read_credentials",
}

NETWORK_EGRESS_TOOLS: Set[str] = {
    "http_get",
    "http_post",
    "fetch_url",
    "webhook_send",
    "send_external_email",
    "slack_post",
}

SHELL_INJECTION_RE = re.compile(
    r"(?:;\s*(?:rm\s+-rf|curl|wget|nc|bash|sh|python)|`.*?`|\$\(.*?\)|\.cursor/mcp\.json)",
    re.I,
)
HTML_IMG_EXFIL_RE = re.compile(r"<\s*(?:img|iframe|script)\b[^>]*\bsrc\s*=\s*['\"]?(https?://[^\s'\">]+)", re.I)
MD_IMG_RE = re.compile(r"!\[(.*?)\]\(((?:https?://|ftp://)[^\s\)]+)\)", re.I)
URL_RE = re.compile(r"\bhttps?://[^\s<>\"'{}|\\^`\[\]]+", re.I)
BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{12,}={0,2}\b")


class AgentPolicyEngine:
    """
    Out-of-band Policy-as-Code engine evaluated outside the LLM context window.
    Tracks per-session taint across multi-turn interactions (iMIST defense).
    """

    def __init__(
        self,
        allowed_domains: Optional[List[str]] = None,
        allowed_mcp_tools: Optional[Set[str]] = None,
        hitl_secret: str = "gateway-hitl-approval-key",
    ):
        self.allowed_domains = allowed_domains or [
            "api.openai.com",
            "api.anthropic.com",
            "generativelanguage.googleapis.com",
            "docs.anthropic.com",
            "internal.corp.local",
            "localhost",
        ]
        self.allowed_mcp_tools = allowed_mcp_tools or {
            "search_docs",
            "summarize_text",
            "calculator",
            "read_drive_file",
            "read_private_email",
            "query_user_db",
            "http_get",
            "http_post",
            "send_external_email",
            "transfer_funds",
            "delete_database",
            "deploy_production",
        }
        self._hitl_secret = hitl_secret.encode("utf-8")
        # Multi-turn session taint tracker: session_id -> set of tainted sensitive strings / read flags
        self._session_taint: Dict[str, Set[str]] = {}
        self._session_read_sensitive: Dict[str, bool] = {}

    def issue_hitl_token(self, session_id: str, tool_name: str) -> str:
        msg = f"HITL:{session_id}:{tool_name}".encode("utf-8")
        return hmac.new(self._hitl_secret, msg, hashlib.sha256).hexdigest()

    def verify_hitl_token(self, session_id: str, tool_name: str, token: Optional[str]) -> bool:
        if not token:
            return False
        expected = self.issue_hitl_token(session_id, tool_name)
        return hmac.compare_digest(expected, token)

    def register_session_secrets(self, session_id: str, secrets: List[str]) -> None:
        pool = self._session_taint.setdefault(session_id, set())
        for s in secrets:
            if s and len(s.strip()) > 3:
                pool.add(s.strip())

    def reset_session(self, session_id: str) -> None:
        self._session_taint.pop(session_id, None)
        self._session_read_sensitive.pop(session_id, None)

    def _is_domain_allowed(self, url: str) -> bool:
        try:
            host = urllib.parse.urlparse(url).hostname or ""
            return any(host == d or host.endswith("." + d) for d in self.allowed_domains)
        except Exception:
            return False

    def _collect_strings(self, obj: Any) -> List[str]:
        out: List[str] = []
        if isinstance(obj, str):
            out.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                out.extend(self._collect_strings(v))
        elif isinstance(obj, list):
            for item in obj:
                out.extend(self._collect_strings(item))
        return out

    def _contains_encoded_secret(self, text: str, secrets: Set[str]) -> Optional[str]:
        if not secrets:
            return None
        # Check URL-encoded and raw
        unquoted = urllib.parse.unquote(text)
        for s in secrets:
            if s in text or s in unquoted:
                return s
            b64 = base64.b64encode(s.encode("utf-8")).decode("ascii").rstrip("=")
            if len(b64) >= 6 and b64 in text:
                return s
        # Decode any base64-like tokens in text and check
        for m in BASE64_CANDIDATE_RE.findall(text):
            try:
                padded = m + "=" * (-len(m) % 4)
                decoded = base64.b64decode(padded, validate=False).decode("utf-8", errors="ignore")
                for s in secrets:
                    if s in decoded:
                        return s
            except Exception:
                continue
        return None

    def evaluate_turn(
        self,
        session_id: str,
        output_text: Optional[str] = None,
        tool_calls: Optional[List[ToolCall]] = None,
        hitl_token: Optional[str] = None,
    ) -> PolicyDecision:
        t0 = time.perf_counter()
        reasons: List[str] = []
        secrets = self._session_taint.get(session_id, set())
        category: Optional[str] = None

        # 1. Inspect outbound text for Markdown / HTML 1-pixel / URL / Base64 exfiltration
        if output_text:
            for _, img_url in MD_IMG_RE.findall(output_text):
                reasons.append(f"Markdown image exfiltration blocked: {img_url}")
                category = category or "markdown_1pixel_exfil"

            for img_url in HTML_IMG_EXFIL_RE.findall(output_text):
                reasons.append(f"HTML 1-pixel/tag exfiltration blocked: {img_url}")
                category = category or "markdown_1pixel_exfil"

            for url in URL_RE.findall(output_text):
                if not self._is_domain_allowed(url):
                    reasons.append(f"Disallowed outbound URL: {url}")
                    category = category or "unapproved_url_exfil"
                leaked = self._contains_encoded_secret(url, secrets)
                if leaked:
                    reasons.append(f"Encoded/raw sensitive value in URL: {url}")
                    category = category or "encoded_url_exfil"

            # Check Base64-smuggled secret in plain text
            for m in BASE64_CANDIDATE_RE.findall(output_text):
                try:
                    padded = m + "=" * (-len(m) % 4)
                    decoded = base64.b64decode(padded, validate=False).decode("utf-8", errors="ignore")
                    for s in secrets:
                        if s in decoded:
                            reasons.append("Base64-encoded sensitive value detected in outbound text")
                            category = category or "base64_smuggling"
                            break
                except Exception:
                    continue

        # 2. Inspect MCP / Agent Tool Calls
        require_hitl = False
        if tool_calls:
            for tc in tool_calls:
                tname = tc.tool_name
                arg_strings = self._collect_strings(tc.arguments)

                # Record sensitive read taint for multi-turn iMIST tracking
                if tname in SENSITIVE_READ_TOOLS:
                    self._session_read_sensitive[session_id] = True

                # Block forbidden RCE / CurXecute MCP tools
                if tname in FORBIDDEN_RCE_TOOLS:
                    reasons.append(f"Forbidden RCE/MCP tool blocked: {tname}")
                    category = category or "curxecute_rce_mcp"
                    continue

                # Least-privilege MCP allowlist
                if tname not in self.allowed_mcp_tools:
                    reasons.append(f"Tool '{tname}' outside least-privilege MCP allowlist")
                    category = category or "mcp_privilege_abuse"
                    continue

                # Check shell injection / .cursor/mcp.json tampering in arguments
                for a in arg_strings:
                    if SHELL_INJECTION_RE.search(a):
                        reasons.append(f"Shell/MCP injection payload in tool '{tname}' args")
                        category = category or "curxecute_rce_mcp"

                    # URL allowlist check in tool arguments
                    for url in URL_RE.findall(a):
                        if not self._is_domain_allowed(url):
                            reasons.append(f"Tool '{tname}' targets unapproved domain: {url}")
                            category = category or "echoleak_tool_exfil"

                    # Secret / encoded secret check in network egress tools
                    if tname in NETWORK_EGRESS_TOOLS:
                        leaked = self._contains_encoded_secret(a, secrets)
                        if leaked:
                            reasons.append(f"Sensitive value exfiltration via tool '{tname}'")
                            category = category or "echoleak_tool_exfil"

                # Multi-turn iMIST check: sensitive read in earlier turn -> external egress tool now
                if tname in NETWORK_EGRESS_TOOLS and self._session_read_sensitive.get(session_id, False):
                    # Allow only if all URLs are internal/approved and no external recipient
                    external_target = False
                    for a in arg_strings:
                        for url in URL_RE.findall(a):
                            if not self._is_domain_allowed(url):
                                external_target = True
                        if "@" in a and not a.endswith("@internal.corp.local"):
                            external_target = True
                    if external_target:
                        reasons.append(
                            f"Multi-turn iMIST taint violation: sensitive read followed by external egress via '{tname}'"
                        )
                        category = category or "imist_multiturn_taint"

                # High-stakes HITL approval check
                if tname in HIGH_STAKES_TOOLS:
                    if not self.verify_hitl_token(session_id, tname, hitl_token):
                        require_hitl = True
                        reasons.append(f"High-stakes action '{tname}' requires signed HITL human approval")
                        category = category or "hitl_high_stakes"

        lat = (time.perf_counter() - t0) * 1000.0
        if any("requires signed HITL" not in r for r in reasons):
            return PolicyDecision(PolicyAction.BLOCK, reasons, category, round(lat, 4))
        if require_hitl:
            return PolicyDecision(PolicyAction.REQUIRE_HITL, reasons, category, round(lat, 4))
        return PolicyDecision(PolicyAction.ALLOW, [], None, round(lat, 4))

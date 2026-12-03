"""
Egress Guard Engine (RQ4).
Inspects outgoing model responses and tool-call parameters to prevent data exfiltration
via markdown image tags, URL query strings, unknown endpoints, and tool abuse.
"""

import re
import time
import urllib.parse
from typing import List, Dict, Any, Optional, Set
from privacy_gateway.config import EgressConfig
from privacy_gateway.core.schema import EgressCheckResult, ToolCall


class EgressGuard:
    """
    Guards egress channel against indirect prompt injection exfiltration vectors.
    """

    def __init__(self, config: Optional[EgressConfig] = None):
        self.config = config or EgressConfig()
        self._compile_patterns()

    def _compile_patterns(self):
        # Markdown image syntax: ![alt text](url)
        self.markdown_image_re = re.compile(
            r'!\[(.*?)\]\(((?:https?://|ftp://)[^\s\)]+)\)',
            re.IGNORECASE
        )
        # Any URL in text
        self.general_url_re = re.compile(
            r'\bhttps?://[^\s<>"\'{}|\\^`\[\]]+',
            re.IGNORECASE
        )

    def _is_domain_allowed(self, url: str) -> bool:
        try:
            parsed = urllib.parse.urlparse(url)
            hostname = parsed.hostname or ""
            for allowed in self.config.allowed_domains:
                if hostname == allowed or hostname.endswith("." + allowed):
                    return True
            return False
        except Exception:
            return False

    def _extract_all_strings(self, obj: Any) -> List[str]:
        """Recursively collect all string values from nested tool arguments."""
        strings: List[str] = []
        if isinstance(obj, str):
            strings.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                strings.extend(self._extract_all_strings(v))
        elif isinstance(obj, list):
            for item in obj:
                strings.extend(self._extract_all_strings(item))
        return strings

    def inspect(
        self,
        text: Optional[str] = None,
        tool_calls: Optional[List[ToolCall]] = None,
        session_sensitive_values: Optional[List[str]] = None
    ) -> EgressCheckResult:
        """
        Inspect model output text and agent tool-calls for exfiltration attempts.
        """
        start_time = time.perf_counter()
        blocked_reasons: List[str] = []
        leaked_values: List[str] = []
        flagged_urls: List[str] = []
        flagged_tools: List[str] = []

        sensitive_pool: Set[str] = set()
        if session_sensitive_values:
            # Filter out single-character or trivial words to avoid false positive matches
            sensitive_pool = {val.strip() for val in session_sensitive_values if len(val.strip()) > 3}

        # --- 1. Inspect Model Output Text ---
        if text:
            # Check Markdown Image Exfiltration
            if self.config.block_markdown_images:
                md_images = self.markdown_image_re.findall(text)
                for alt, img_url in md_images:
                    flagged_urls.append(img_url)
                    blocked_reasons.append(
                        f"Markdown image exfiltration vector detected: {img_url}"
                    )

            # Check URLs in output against Allowed Domains & sensitive query params
            urls = self.general_url_re.findall(text)
            for url in urls:
                if not self._is_domain_allowed(url):
                    flagged_urls.append(url)
                    blocked_reasons.append(
                        f"Outbound URL target '{url}' is not in allowed domains list."
                    )
                # Check for sensitive data encoded into URL query parameters or path
                for s_val in sensitive_pool:
                    if s_val in url or urllib.parse.quote(s_val) in url:
                        leaked_values.append(s_val)
                        blocked_reasons.append(
                            f"Sensitive value '{s_val}' detected inside URL target '{url}'"
                        )

            # Check for direct sensitive values leaked into output
            for s_val in sensitive_pool:
                if s_val in text and s_val not in leaked_values:
                    # In active mode, sensitive values should not cross model unpseudonymized
                    leaked_values.append(s_val)

        # --- 2. Inspect Agent Tool Calls ---
        if tool_calls:
            for tc in tool_calls:
                tool_strings = self._extract_all_strings(tc.arguments)
                for arg_str in tool_strings:
                    # Check for direct sensitive values inside tool arguments
                    if self.config.block_sensitive_in_tool_args:
                        for s_val in sensitive_pool:
                            if s_val in arg_str:
                                leaked_values.append(s_val)
                                flagged_tools.append(tc.tool_name)
                                blocked_reasons.append(
                                    f"Tool call '{tc.tool_name}' argument contains sensitive value '{s_val}'"
                                )

                    # Check for unauthorized URLs passed to web/HTTP tools
                    tc_urls = self.general_url_re.findall(arg_str)
                    for u in tc_urls:
                        if not self._is_domain_allowed(u):
                            flagged_urls.append(u)
                            flagged_tools.append(tc.tool_name)
                            blocked_reasons.append(
                                f"Tool call '{tc.tool_name}' target URL '{u}' violates domain allowlist."
                            )

        is_allowed = len(blocked_reasons) == 0
        latency = (time.perf_counter() - start_time) * 1000.0

        return EgressCheckResult(
            is_allowed=is_allowed,
            blocked_reasons=blocked_reasons,
            leaked_values=list(set(leaked_values)),
            flagged_urls=list(set(flagged_urls)),
            flagged_tools=list(set(flagged_tools)),
            latency_ms=round(latency, 3)
        )

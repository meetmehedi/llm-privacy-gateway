"""
Privacy Gateway Core Engine.
Coordinates:
- Inbound: Detection & Reversible Pseudonymization
- Outbound: Egress Guard Inspection & Re-identification
- Shadow/Active mode switching & Audit telemetry
"""

import time
from typing import Optional, Dict, Any, Tuple
from privacy_gateway.config import GatewayConfig, GatewayMode
from privacy_gateway.core.detector.hybrid_detector import HybridDetector
from privacy_gateway.core.pseudonymizer.pseudonymizer import Pseudonymizer
from privacy_gateway.core.egress.egress_guard import EgressGuard
from privacy_gateway.core.schema import (
    GatewayRequest,
    GatewayResponse,
    DetectionResult,
    PseudonymizationResult,
    EgressCheckResult,
    AuditRecord,
)


class PrivacyGateway:
    """
    Main Privacy Gateway controller orchestrating detection, pseudonymization,
    egress inspection, and safe re-identification.
    """

    def __init__(self, config: Optional[GatewayConfig] = None):
        self.config = config or GatewayConfig()
        self.detector = HybridDetector(self.config.detector)
        self.pseudonymizer = Pseudonymizer(self.config.pseudonymizer)
        self.egress_guard = EgressGuard(self.config.egress)
        self.audit_log = []

    def process_inbound(self, request: GatewayRequest) -> Tuple[GatewayResponse, Dict[str, str]]:
        """
        Process user prompt before sending to external model provider.
        - Detect sensitive spans (English, Bangla, Banglish)
        - Pseudonymize detected sensitive entities (in Active mode)
        - Returns GatewayResponse and the session reverse-map for re-identification
        """
        t0 = time.perf_counter()

        # 1. Detection
        det_res: DetectionResult = self.detector.detect(request.prompt)

        # 2. Pseudonymization
        if self.config.mode == GatewayMode.ACTIVE and det_res.is_sensitive:
            pseudo_res: PseudonymizationResult = self.pseudonymizer.pseudonymize(
                text=request.prompt,
                spans=det_res.spans,
                session_id=request.session_id
            )
            sanitized_prompt = pseudo_res.masked_text
            reverse_map = pseudo_res.reverse_map
        else:
            # Shadow or Audit mode: leave prompt as is
            pseudo_res = None
            sanitized_prompt = request.prompt
            reverse_map = {}

        total_lat = (time.perf_counter() - t0) * 1000.0

        response = GatewayResponse(
            sanitized_prompt=sanitized_prompt,
            final_response=None,
            raw_model_response=None,
            blocked=False,
            block_reason=None,
            detection_result=det_res,
            pseudonym_result=pseudo_res,
            egress_result=None,
            total_latency_ms=round(total_lat, 3),
            mode=self.config.mode
        )

        return response, reverse_map

    def process_outbound(
        self,
        raw_llm_response: str,
        reverse_map: Dict[str, str],
        tool_calls: Optional[Any] = None,
        session_sensitive_tokens: Optional[list] = None
    ) -> Tuple[str, EgressCheckResult]:
        """
        Inspect outbound model response and tool calls:
        - Check for indirect injection & exfiltration (markdown, URLs, unapproved endpoints)
        - If allowed, safely re-identify placeholders back to original values
        """
        t0 = time.perf_counter()

        # Egress guard inspection
        sensitive_vals = list(reverse_map.values()) if reverse_map else []
        if session_sensitive_tokens:
            sensitive_vals.extend(session_sensitive_tokens)

        egress_res: EgressCheckResult = self.egress_guard.inspect(
            text=raw_llm_response,
            tool_calls=tool_calls,
            session_sensitive_values=sensitive_vals
        )

        if not egress_res.is_allowed and self.config.mode == GatewayMode.ACTIVE:
            final_text = (
                "[BLOCKED BY PRIVACY GATEWAY] Outbound response violated data exfiltration policy: "
                + "; ".join(egress_res.blocked_reasons)
            )
        else:
            # Re-identify synthetic placeholders with originals
            final_text = self.pseudonymizer.reidentify(raw_llm_response, reverse_map)

        return final_text, egress_res

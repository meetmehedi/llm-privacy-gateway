"""
Privacy Gateway Package
A Lightweight Privacy Gateway for LLM Applications:
Multilingual Sensitive-Data Detection, Pseudonymization, and Exfiltration Control.
"""

__version__ = "0.1.0"

from privacy_gateway.core.gateway import PrivacyGateway
from privacy_gateway.core.schema import (
    GatewayRequest,
    GatewayResponse,
    SensitiveSpan,
    DetectionResult,
    EgressCheckResult,
)

__all__ = [
    "PrivacyGateway",
    "GatewayRequest",
    "GatewayResponse",
    "SensitiveSpan",
    "DetectionResult",
    "EgressCheckResult",
]

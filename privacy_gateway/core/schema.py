"""
Data models and schemas for the Privacy Gateway pipeline.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field

from privacy_gateway.config import EntityType, GatewayMode, Language


class SensitiveSpan(BaseModel):
    start: int = Field(..., description="Start character offset in original text")
    end: int = Field(..., description="End character offset in original text")
    text: str = Field(..., description="The matched sensitive substring")
    entity_type: EntityType = Field(..., description="Type of sensitive entity or disclosure")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Detection confidence score")
    detector: str = Field(..., description="Source detector: 'regex', 'presidio', 'transformer', etc.")
    explanation: Optional[str] = Field(default=None, description="Human-interpretable explanation or SHAP rationale")


class DetectionResult(BaseModel):
    text: str = Field(..., description="Input text evaluated")
    spans: List[SensitiveSpan] = Field(default_factory=list, description="Extracted sensitive spans")
    is_sensitive: bool = Field(default=False, description="True if any sensitive entity or contextual disclosure was flagged")
    contextual_score: float = Field(default=0.0, description="Confidence that text contains contextual disclosure")
    detected_language: Language = Field(default=Language.ENGLISH, description="Detected or specified language")
    latency_ms: float = Field(default=0.0, description="Detector execution time in milliseconds")


class PseudonymMapping(BaseModel):
    original: str = Field(..., description="Original sensitive string")
    placeholder: str = Field(..., description="Synthetic replacement placeholder, e.g. [PERSON_1]")
    entity_type: EntityType = Field(..., description="Entity category")
    index: int = Field(..., description="Per-session running index")


class PseudonymizationResult(BaseModel):
    original_text: str
    masked_text: str
    mappings: List[PseudonymMapping] = Field(default_factory=list)
    reverse_map: Dict[str, str] = Field(default_factory=dict, description="Map placeholder -> original")
    latency_ms: float = Field(default=0.0)


class ToolCall(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


class EgressCheckResult(BaseModel):
    is_allowed: bool = Field(default=True, description="True if output / tool calls are safe to send")
    blocked_reasons: List[str] = Field(default_factory=list)
    leaked_values: List[str] = Field(default_factory=list, description="Sensitive tokens from prompt found in outbound traffic")
    flagged_urls: List[str] = Field(default_factory=list, description="Suspicious or unallowed URLs")
    flagged_tools: List[str] = Field(default_factory=list, description="Tool calls violating exfiltration policies")
    latency_ms: float = Field(default=0.0)


class GatewayRequest(BaseModel):
    user_id: str = Field(default="user_default")
    session_id: str = Field(default="sess_default")
    prompt: str = Field(..., description="Raw user prompt to be inspected and sanitized")
    tool_calls: Optional[List[ToolCall]] = Field(default=None, description="Proposed tool calls if inspecting an agent turn")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GatewayResponse(BaseModel):
    sanitized_prompt: str = Field(..., description="Prompt scrubbed of PII ready for external LLM API")
    final_response: Optional[str] = Field(default=None, description="Re-identified output sent back to user")
    raw_model_response: Optional[str] = Field(default=None, description="Raw response received from LLM")
    blocked: bool = Field(default=False, description="Whether the request or response was blocked by policy")
    block_reason: Optional[str] = Field(default=None)
    detection_result: Optional[DetectionResult] = None
    pseudonym_result: Optional[PseudonymizationResult] = None
    egress_result: Optional[EgressCheckResult] = None
    total_latency_ms: float = Field(default=0.0)
    mode: GatewayMode = Field(default=GatewayMode.ACTIVE)


class AuditRecord(BaseModel):
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    user_id: str
    session_id: str
    mode: GatewayMode
    detected_entities_count: int
    entity_types: List[str]
    blocked: bool
    egress_violation: bool
    latency_breakdown_ms: Dict[str, float]

"""
Configuration settings for the Privacy Gateway.
"""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class Language(str, Enum):
    ENGLISH = "en"
    BANGLA = "bn"
    BANGLISH = "banglish"
    AUTO = "auto"


class EntityType(str, Enum):
    PERSON = "PERSON"
    PHONE_NUMBER = "PHONE_NUMBER"
    EMAIL_ADDRESS = "EMAIL_ADDRESS"
    NID = "NATIONAL_ID"
    FINANCIAL_ID = "FINANCIAL_ID"       # bKash, Nagad, Bank A/C, Card
    LOCATION_ADDRESS = "LOCATION_ADDRESS"
    MEDICAL_DISCLOSURE = "MEDICAL_DISCLOSURE"
    FINANCIAL_DISCLOSURE = "FINANCIAL_DISCLOSURE"
    AUTHENTICATION_SECRET = "AUTHENTICATION_SECRET" # API Keys, Passwords
    OTHER = "OTHER"


class GatewayMode(str, Enum):
    SHADOW = "shadow"          # Log and evaluate without modifying or blocking
    ACTIVE = "active"          # Full pseudonymization and egress blocking
    AUDIT_ONLY = "audit_only"  # Log detection results only


class DetectorConfig(BaseModel):
    model_name_or_path: str = Field(
        default="distilbert/distilbert-base-multilingual-cased",
        description="Pretrained backbone for multilingual token & contextual classification"
    )
    confidence_threshold: float = Field(
        default=0.70,
        description="Minimum score to flag an entity or contextual disclosure as sensitive"
    )
    enable_regex: bool = Field(default=True, description="Enable deterministic regex recognizers")
    enable_presidio: bool = Field(default=True, description="Enable Presidio NER analyzer")
    enable_transformer: bool = Field(default=True, description="Enable lightweight DistilBERT encoder")
    enable_shap_explanations: bool = Field(default=False, description="Generate SHAP attributions per request")
    device: str = Field(default="cpu", description="'cpu', 'cuda', or 'mps'")


class PseudonymizerConfig(BaseModel):
    salt: str = Field(default="gateway-secret-salt-thesis", description="Salt used for deterministic hashing")
    preserve_format: bool = Field(default=True, description="Retain length or type hint (e.g. [PHONE_1])")
    reidentification_enabled: bool = Field(default=True, description="Re-substitute original entities in final response")


class EgressConfig(BaseModel):
    allowed_domains: List[str] = Field(
        default_factory=lambda: ["api.openai.com", "api.anthropic.com", "generativelanguage.googleapis.com", "localhost"],
        description="Domains allowed for external requests and tool endpoints"
    )
    block_markdown_images: bool = Field(default=True, description="Block markdown images capable of exfiltration")
    block_sensitive_in_urls: bool = Field(default=True, description="Block URLs carrying sensitive tokens in query params or paths")
    block_sensitive_in_tool_args: bool = Field(default=True, description="Block sensitive user tokens in outbound tool call arguments")


class GatewayConfig(BaseModel):
    mode: GatewayMode = Field(default=GatewayMode.ACTIVE)
    default_language: Language = Field(default=Language.AUTO)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    pseudonymizer: PseudonymizerConfig = Field(default_factory=PseudonymizerConfig)
    egress: EgressConfig = Field(default_factory=EgressConfig)
    log_anonymized_telemetry: bool = Field(default=True)

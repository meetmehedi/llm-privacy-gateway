"""
Pseudonymization and Re-identification Engine.
Performs reversible token and span replacement using typed surrogates (e.g. [PERSON_1], [PHONE_1])
and restores original values in downstream LLM responses.
"""

import re
import time
from typing import List, Dict, Tuple
from privacy_gateway.config import EntityType, PseudonymizerConfig
from privacy_gateway.core.schema import (
    SensitiveSpan,
    PseudonymMapping,
    PseudonymizationResult,
)


class Pseudonymizer:
    """
    Manages typed surrogate substitution and reversible re-identification.
    """

    def __init__(self, config: PseudonymizerConfig = None):
        self.config = config or PseudonymizerConfig()

    def pseudonymize(
        self,
        text: str,
        spans: List[SensitiveSpan],
        session_id: str = "default_session"
    ) -> PseudonymizationResult:
        """
        Replaces sensitive spans with typed placeholders.
        Spans are processed from right to left (descending start offset)
        to maintain accurate string slicing coordinates.
        """
        start_time = time.perf_counter()

        if not spans:
            return PseudonymizationResult(
                original_text=text,
                masked_text=text,
                mappings=[],
                reverse_map={},
                latency_ms=0.0
            )

        # Sort spans descending by start offset
        sorted_spans = sorted(spans, key=lambda s: s.start, reverse=True)

        type_counters: Dict[str, int] = {}
        # Persistent mapping for identical values within the same text/session
        value_to_placeholder: Dict[str, str] = {}
        mappings: List[PseudonymMapping] = []
        reverse_map: Dict[str, str] = {}

        # First pass: assign consistent placeholders to identical sensitive substrings
        for span in sorted(spans, key=lambda s: s.start):
            val = span.text
            etype_str = span.entity_type.value if hasattr(span.entity_type, 'value') else str(span.entity_type)
            if val not in value_to_placeholder:
                current_idx = type_counters.get(etype_str, 0) + 1
                type_counters[etype_str] = current_idx
                placeholder = f"[{etype_str}_{current_idx}]"
                value_to_placeholder[val] = placeholder
                reverse_map[placeholder] = val

                mappings.append(PseudonymMapping(
                    original=val,
                    placeholder=placeholder,
                    entity_type=span.entity_type,
                    index=current_idx
                ))

        # Second pass: replace in text from back to front
        masked_chars = list(text)
        for span in sorted_spans:
            placeholder = value_to_placeholder[span.text]
            # Replace slice [span.start:span.end] with placeholder
            masked_chars[span.start:span.end] = list(placeholder)

        masked_text = "".join(masked_chars)
        latency = (time.perf_counter() - start_time) * 1000.0

        return PseudonymizationResult(
            original_text=text,
            masked_text=masked_text,
            mappings=mappings,
            reverse_map=reverse_map,
            latency_ms=round(latency, 3)
        )

    def reidentify(self, text: str, reverse_map: Dict[str, str]) -> str:
        """
        Replaces placeholders in the LLM response with original sensitive values.
        Supports fuzzy placeholder matching for minor tokenizer/case alterations.
        """
        if not text or not reverse_map:
            return text

        restored_text = text
        for placeholder, original in reverse_map.items():
            # Exact replacement
            if placeholder in restored_text:
                restored_text = restored_text.replace(placeholder, original)
            else:
                # Handle possible missing brackets e.g. PERSON_1 instead of [PERSON_1]
                bare_token = placeholder.strip("[]")
                pattern = re.compile(rf'\[?{re.escape(bare_token)}\]?', re.IGNORECASE)
                restored_text = pattern.sub(original, restored_text)

        return restored_text

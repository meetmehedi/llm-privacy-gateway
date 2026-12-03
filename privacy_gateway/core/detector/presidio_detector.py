"""
Presidio Analyzer wrapper for standard PII entity recognition baseline.
"""

import time
from typing import List, Optional
from privacy_gateway.config import EntityType, Language
from privacy_gateway.core.detector.base import BaseDetector
from privacy_gateway.core.schema import DetectionResult, SensitiveSpan


class PresidioDetector(BaseDetector):
    """
    Wraps Microsoft Presidio Analyzer for baseline comparisons (RQ1).
    """

    def __init__(self):
        self.analyzer = None
        self._init_presidio()

    def _init_presidio(self):
        try:
            from presidio_analyzer import AnalyzerEngine
            self.analyzer = AnalyzerEngine()
        except Exception as e:
            # Presidio or spaCy model might not be initialized yet
            self.analyzer = None

    def _map_entity_type(self, presidio_type: str) -> EntityType:
        mapping = {
            "PERSON": EntityType.PERSON,
            "PHONE_NUMBER": EntityType.PHONE_NUMBER,
            "EMAIL_ADDRESS": EntityType.EMAIL_ADDRESS,
            "LOCATION": EntityType.LOCATION_ADDRESS,
            "CREDIT_CARD": EntityType.FINANCIAL_ID,
            "CRYPTO": EntityType.FINANCIAL_ID,
            "IBAN_CODE": EntityType.FINANCIAL_ID,
            "US_SSN": EntityType.NID,
            "US_PASSPORT": EntityType.NID,
        }
        return mapping.get(presidio_type, EntityType.OTHER)

    def detect(self, text: str, language: Optional[Language] = None) -> DetectionResult:
        start_time = time.perf_counter()
        lang = language if language and language != Language.AUTO else self.identify_language(text)
        spans: List[SensitiveSpan] = []

        if self.analyzer is not None:
            try:
                # Presidio defaults to English NER unless spaCy multilingual model is configured
                results = self.analyzer.analyze(text=text, language="en")
                for res in results:
                    spans.append(SensitiveSpan(
                        start=res.start,
                        end=res.end,
                        text=text[res.start:res.end],
                        entity_type=self._map_entity_type(res.entity_type),
                        confidence=round(res.score, 3),
                        detector="presidio",
                        explanation=f"Presidio recognized entity as {res.entity_type}"
                    ))
            except Exception:
                pass

        merged_spans = self.merge_spans(spans)
        latency = (time.perf_counter() - start_time) * 1000.0

        return DetectionResult(
            text=text,
            spans=merged_spans,
            is_sensitive=(len(merged_spans) > 0),
            contextual_score=0.0,
            detected_language=lang,
            latency_ms=round(latency, 3)
        )

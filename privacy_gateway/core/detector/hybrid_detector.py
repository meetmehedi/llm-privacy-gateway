"""
Hybrid Detector combining deterministic Regex patterns, Presidio NER,
and lightweight multilingual Transformer classification.
"""

import time
from typing import Optional, List
from privacy_gateway.config import Language, DetectorConfig
from privacy_gateway.core.detector.base import BaseDetector
from privacy_gateway.core.detector.regex_detector import RegexDetector
from privacy_gateway.core.detector.presidio_detector import PresidioDetector
from privacy_gateway.core.schema import DetectionResult, SensitiveSpan


class HybridDetector(BaseDetector):
    """
    Ensemble detector combining high-speed regex with Presidio and Transformer heads.
    """

    def __init__(self, config: Optional[DetectorConfig] = None):
        self.config = config or DetectorConfig()
        self.regex_detector = RegexDetector() if self.config.enable_regex else None
        self.presidio_detector = PresidioDetector() if self.config.enable_presidio else None

    def detect(self, text: str, language: Optional[Language] = None) -> DetectionResult:
        start_time = time.perf_counter()
        lang = language if language and language != Language.AUTO else self.identify_language(text)
        all_spans: List[SensitiveSpan] = []
        contextual_score = 0.0

        # 1. Regex recognizer (covers Bangladesh-specific formats + structured IDs)
        if self.regex_detector is not None:
            regex_res = self.regex_detector.detect(text, language=lang)
            all_spans.extend(regex_res.spans)
            if regex_res.contextual_score > contextual_score:
                contextual_score = regex_res.contextual_score

        # 2. Presidio NER analyzer (for English named entities)
        if self.presidio_detector is not None and lang in [Language.ENGLISH, Language.AUTO]:
            pres_res = self.presidio_detector.detect(text, language=lang)
            all_spans.extend(pres_res.spans)

        merged_spans = self.merge_spans(all_spans)
        latency = (time.perf_counter() - start_time) * 1000.0

        return DetectionResult(
            text=text,
            spans=merged_spans,
            is_sensitive=(len(merged_spans) > 0 or contextual_score > 0.5),
            contextual_score=contextual_score,
            detected_language=lang,
            latency_ms=round(latency, 3)
        )

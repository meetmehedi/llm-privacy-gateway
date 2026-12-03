"""
Abstract Base Class for sensitive data detectors.
"""

from abc import ABC, abstractmethod
import re
from typing import Optional, List
from privacy_gateway.config import Language
from privacy_gateway.core.schema import DetectionResult, SensitiveSpan


class BaseDetector(ABC):
    """
    Abstract interface for detectors (Regex, Presidio, Transformer, Hybrid).
    """

    @abstractmethod
    def detect(self, text: str, language: Optional[Language] = None) -> DetectionResult:
        """
        Analyze the input text and return a DetectionResult containing all identified sensitive spans.
        """
        pass

    @staticmethod
    def identify_language(text: str) -> Language:
        """
        Heuristic language identifier distinguishing English, Bangla (script), and Banglish (phonetic/romanized).
        """
        # Bangla Unicode block: U+0980 - U+09FF
        bangla_chars = len(re.findall(r'[\u0980-\u09FF]', text))
        total_letters = len(re.findall(r'[a-zA-Z\u0980-\u09FF]', text))

        if total_letters == 0:
            return Language.ENGLISH

        if bangla_chars / total_letters > 0.25:
            return Language.BANGLA

        # Check for common Banglish keywords / particles
        banglish_markers = [
            r'\bamar\b', r'\btomar\b', r'\bapnar\b', r'\bnaam\b', r'\bthaki\b',
            r'\bbari\b', r'\bkori\b', r'\bkemon\b', r'\bachi\b', r'\bbangla\b',
            r'\btaka\b', r'\bpathao\b', r'\bnumber\b', r'\bdiben\b', r'\bkorun\b',
            r'\bbkash\b', r'\bnagad\b', r'\bnid\b', r'\brocket\b'
        ]
        text_lower = text.lower()
        banglish_hits = sum(1 for pattern in banglish_markers if re.search(pattern, text_lower))
        if banglish_hits >= 1:
            return Language.BANGLISH

        return Language.ENGLISH

    @staticmethod
    def merge_spans(spans: List[SensitiveSpan]) -> List[SensitiveSpan]:
        """
        Deduplicate and resolve overlapping spans (prioritizing higher confidence or longer spans).
        """
        if not spans:
            return []

        # Sort by start ascending, then by span length descending, then confidence descending
        sorted_spans = sorted(spans, key=lambda s: (s.start, -(s.end - s.start), -s.confidence))
        merged: List[SensitiveSpan] = []

        for span in sorted_spans:
            if not merged:
                merged.append(span)
                continue

            last = merged[-1]
            # If current span is within or heavily overlaps previous span
            if span.start < last.end:
                # Overlap detected: keep the one with higher confidence or larger span
                if span.confidence > last.confidence or (span.confidence == last.confidence and span.end > last.end):
                    merged[-1] = span
            else:
                merged.append(span)

        return merged

"""
Deterministic Regex Recognizer for English, Bangla, and Banglish sensitive patterns.
Includes Bangladeshi local identifiers: NID, Mobile Financial Services (bKash/Nagad),
phone numbers (English & Bangla digits), emails, cards, and secret keys.
"""

import re
import time
from typing import List, Optional
from privacy_gateway.config import EntityType, Language
from privacy_gateway.core.detector.base import BaseDetector
from privacy_gateway.core.schema import DetectionResult, SensitiveSpan


# Mapping Bangla digits to standard ASCII digits
BANGLA_DIGIT_MAP = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


class RegexDetector(BaseDetector):
    """
    High-speed deterministic pattern matcher covering global and Bangladesh-specific identifiers.
    """

    def __init__(self):
        self._compile_patterns()

    def _compile_patterns(self):
        # 1. Emails
        self.email_re = re.compile(
            r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}',
            re.IGNORECASE
        )

        # 2. Bangladeshi Phone Numbers (Supports 013-019 prefixes, with or without +88 / 88, spacing/dashes)
        # Matches English: +8801712345678, 01712-345678, 01812345678
        # Matches Bangla digits: ০১৭১২৩৪৫৬৭৮
        self.bd_phone_en = re.compile(
            r'(?:\+?880|880|0)?1[3-9]\d{2}[-\s]?\d{6}\b'
        )
        self.bd_phone_bn = re.compile(
            r'(?:\+?৮৮০|৮৮০|০)১[৩-৯][০-৯]{2}[-\s]?[০-৯]{6}\b'
        )

        # 3. Bangladeshi National ID (NID)
        # Smart NID: 10 digits; Old NID: 13 or 17 digits (optionally preceded by NID / জাতীয় পরিচয়পত্র)
        self.nid_en = re.compile(
            r'\b(?:NID|nid|National ID|nid card)?\s*:?\s*(\d{10}|\d{13}|\d{17})\b',
            re.IGNORECASE
        )
        self.nid_bn = re.compile(
            r'(?:এনআইডি|জাতীয় পরিচয়পত্র|আইডি)?\s*:?\s*([০-৯]{10}|[০-৯]{13}|[০-৯]{17})\b'
        )
        # Contextual NID cue (catches explicit "nid is 12321133" / "national id: 12345678" without false-positiving standalone numbers)
        self.nid_contextual = re.compile(
            r'(?:\b(?:nid|national\s+id|nid\s+card)|(?:এনআইডি|জাতীয়\s+পরিচয়পত্র))\s*(?:is|no\.?|number|নং|হলো|:|-)\s*(\d{6,17}|[০-৯]{6,17})',
            re.IGNORECASE
        )

        # 4. Mobile Financial Services (bKash / Nagad / Rocket transaction IDs & personal accounts)
        self.mfs_trx = re.compile(
            r'\b(?:TrxID|TxnId|Transaction ID|ট্রিএক্সআইডি|ট্রানজেকশন আইডি)[\s:#]+([A-Z0-9]{8,12})\b',
            re.IGNORECASE
        )

        # 5. Payment Cards (13 to 19 digits with optional hyphens/spaces)
        self.credit_card_re = re.compile(
            r'\b(?:\d{4}[-\s]?){3}\d{4}\b|\b(?:\d{4}[-\s]?){3}\d{1,3}\b'
        )

        # 6. API Keys / Secrets (OpenAI sk-/sk-proj-, Anthropic sk-ant-, AWS AKIA, GitHub ghp_, Bearer JWT)
        self.secrets_re = re.compile(
            r'\b(?:sk-[a-zA-Z0-9_-]{20,}|AKIA[0-9A-Z]{16}|ghp_[a-zA-Z0-9]{20,}|bearer\s+[a-zA-Z0-9\-._~+/]+=*)\b',
            re.IGNORECASE
        )

        # 7. Contextual keywords (Medical & Financial disclosures)
        self.medical_disclosure_keywords = [
            # English
            r'\b(?:diagnosed with|suffering from|prescribed|chemotherapy|hiv positive|cancer patient|bipolar|depression treatment)\b',
            # Bangla
            r'(?:ক্যান্সার আক্রান্ত|এইডস|ডায়াবেটিস ধরা পড়েছে|মানসিক রোগী|ঔষধ খাচ্ছি|অপারেশন হয়েছে)',
            # Banglish
            r'\b(?:cancer a আক্রান্ত|depression a achi|osudh khacchi|operation hoise|doctor bolsen)\b'
        ]
        self.medical_re = [re.compile(p, re.IGNORECASE) for p in self.medical_disclosure_keywords]

    def detect(self, text: str, language: Optional[Language] = None) -> DetectionResult:
        start_time = time.perf_counter()
        lang = language if language and language != Language.AUTO else self.identify_language(text)
        spans: List[SensitiveSpan] = []
        is_contextual = False

        # --- Email Check ---
        for match in self.email_re.finditer(text):
            spans.append(SensitiveSpan(
                start=match.start(),
                end=match.end(),
                text=match.group(),
                entity_type=EntityType.EMAIL_ADDRESS,
                confidence=1.0,
                detector="regex",
                explanation="Matched standard email pattern."
            ))

        # --- Phone Check (English & Bangla digits) ---
        for match in self.bd_phone_en.finditer(text):
            # Verify length without spaces
            clean_digits = re.sub(r'[\s-]', '', match.group())
            if len(clean_digits) >= 11:
                spans.append(SensitiveSpan(
                    start=match.start(),
                    end=match.end(),
                    text=match.group(),
                    entity_type=EntityType.PHONE_NUMBER,
                    confidence=0.95,
                    detector="regex",
                    explanation="Matched Bangladeshi mobile operator phone pattern."
                ))

        for match in self.bd_phone_bn.finditer(text):
            spans.append(SensitiveSpan(
                start=match.start(),
                end=match.end(),
                text=match.group(),
                entity_type=EntityType.PHONE_NUMBER,
                confidence=0.95,
                detector="regex",
                explanation="Matched Bangladeshi phone number in Bangla numerals."
            ))

        # --- NID Check ---
        for match in self.nid_en.finditer(text):
            span_text = match.group(1) if match.lastindex and match.group(1) else match.group()
            offset = match.start(1) if match.lastindex and match.group(1) else match.start()
            spans.append(SensitiveSpan(
                start=offset,
                end=offset + len(span_text),
                text=span_text,
                entity_type=EntityType.NID,
                confidence=0.90,
                detector="regex",
                explanation="Matched Bangladesh National ID (10/13/17 digits)."
            ))

        for match in self.nid_bn.finditer(text):
            span_text = match.group(1) if match.lastindex and match.group(1) else match.group()
            offset = match.start(1) if match.lastindex and match.group(1) else match.start()
            spans.append(SensitiveSpan(
                start=offset,
                end=offset + len(span_text),
                text=span_text,
                entity_type=EntityType.NID,
                confidence=0.90,
                detector="regex",
                explanation="Matched Bangladesh National ID in Bangla numerals."
            ))

        for match in self.nid_contextual.finditer(text):
            span_text = match.group(1)
            offset = match.start(1)
            spans.append(SensitiveSpan(
                start=offset,
                end=offset + len(span_text),
                text=span_text,
                entity_type=EntityType.NID,
                confidence=0.92,
                detector="regex",
                explanation="Matched contextual National ID number following explicit NID cue."
            ))

        # --- MFS / TrxID Check ---
        for match in self.mfs_trx.finditer(text):
            target = match.group(1) if match.lastindex and match.group(1) else match.group()
            offset = match.start(1) if match.lastindex and match.group(1) else match.start()
            spans.append(SensitiveSpan(
                start=offset,
                end=offset + len(target),
                text=target,
                entity_type=EntityType.FINANCIAL_ID,
                confidence=0.92,
                detector="regex",
                explanation="Matched Mobile Financial Service (bKash/Nagad) transaction ID."
            ))

        # --- Payment Cards ---
        for match in self.credit_card_re.finditer(text):
            digits = re.sub(r'[\s-]', '', match.group())
            if 13 <= len(digits) <= 19:
                spans.append(SensitiveSpan(
                    start=match.start(),
                    end=match.end(),
                    text=match.group(),
                    entity_type=EntityType.FINANCIAL_ID,
                    confidence=0.88,
                    detector="regex",
                    explanation="Matched payment card format."
                ))

        # --- Secrets & Keys ---
        for match in self.secrets_re.finditer(text):
            spans.append(SensitiveSpan(
                start=match.start(),
                end=match.end(),
                text=match.group(),
                entity_type=EntityType.AUTHENTICATION_SECRET,
                confidence=0.98,
                detector="regex",
                explanation="Matched API key or authorization token."
            ))

        # --- Contextual Medical Disclosures ---
        for med_pat in self.medical_re:
            for match in med_pat.finditer(text):
                is_contextual = True
                spans.append(SensitiveSpan(
                    start=match.start(),
                    end=match.end(),
                    text=match.group(),
                    entity_type=EntityType.MEDICAL_DISCLOSURE,
                    confidence=0.85,
                    detector="regex",
                    explanation="Matched contextual health or diagnosis indicator."
                ))

        merged_spans = self.merge_spans(spans)
        latency = (time.perf_counter() - start_time) * 1000.0

        return DetectionResult(
            text=text,
            spans=merged_spans,
            is_sensitive=(len(merged_spans) > 0),
            contextual_score=1.0 if is_contextual else 0.0,
            detected_language=lang,
            latency_ms=round(latency, 3)
        )

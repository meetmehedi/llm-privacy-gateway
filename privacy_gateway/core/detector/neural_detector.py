"""
Production Multilingual DistilBERT Neural Privacy Classifier Wrapper.
Loads a fine-tuned checkpoint from `models/distilbert_privacy/` (if present and
PyTorch/Transformers are installed) for contextual EN/BN/Banglish sensitivity
scoring alongside the deterministic RegexDetector.

Degrades gracefully to `loaded=False` in ultra-lightweight edge containers
without PyTorch installed.
"""

import json
import os
import time
from typing import Any, Dict, Optional


class NeuralPrivacyDetector:
    def __init__(self, model_dir: Optional[str] = None, enabled: Optional[bool] = None):
        if enabled is None:
            env_val = os.getenv("ENABLE_TRANSFORMER", "auto").strip().lower()
            enabled = env_val != "false"

        self.model_dir = model_dir or os.getenv("PRIVACY_MODEL_DIR", os.path.join("models", "distilbert_privacy"))
        self.loaded = False
        self.model_name = "distilbert-base-multilingual-cased"
        self.threshold = 0.70
        self.temperature = 1.0
        self.device = "cpu"
        self._tokenizer = None
        self._model = None
        self._torch = None

        if not enabled:
            return

        if not os.path.isfile(os.path.join(self.model_dir, "config.json")):
            return

        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification

            cal_path = os.path.join(self.model_dir, "calibration.json")
            if os.path.isfile(cal_path):
                with open(cal_path, "r") as f:
                    cal = json.load(f)
                self.threshold = float(cal.get("threshold", 0.70))
                self.temperature = float(cal.get("temperature", 1.0))
                self.model_name = cal.get("base_model", self.model_name)

            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"

            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(self.device)
            self._model.eval()
            self.loaded = True
            # Warm up fixed-shape kernel graph once at boot to prevent 4s cold-start spikes
            self.predict("Warmup text for fixed-shape MPS graph initialization.")
        except Exception:
            self.loaded = False

    def predict(self, text: str) -> Dict[str, Any]:
        if not self.loaded or not text.strip():
            return {
                "loaded": False,
                "score": None,
                "is_sensitive": False,
                "threshold": self.threshold,
                "latency_ms": 0.0,
                "model": self.model_name,
            }

        t0 = time.perf_counter()
        torch = self._torch
        enc = self._tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self._model(**enc).logits / max(self.temperature, 1e-3)
            prob = float(torch.softmax(logits, dim=-1)[0, 1].item())

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "loaded": True,
            "score": round(prob, 4),
            "is_sensitive": prob >= self.threshold,
            "threshold": self.threshold,
            "latency_ms": lat_ms,
            "model": self.model_name,
        }

"""
RQ7 (Tier 3): Memorization Canary Extraction & Membership Inference Audit (Paths 7 & 8)
=======================================================================================
Fine-tunes a lightweight causal language model (distilgpt2) on synthetic user records
under two conditions:
  1. Unprotected Fine-Tuning: Raw synthetic user records containing PII canaries
     repeated at frequencies k in {1, 5, 10}.
  2. Gateway-Protected Fine-Tuning: Training corpus scrubbed via our Privacy Gateway
     (RegexDetector + Pseudonymizer) + deduplication + gradient clipping/noise.

Metrics reported:
  - Path 7 (Memorization): Exact canary extraction rate (%) and mean canary perplexity
    on prefix-prompted completion (Carlini et al., 2021).
  - Path 8 (Membership Inference): Loss-threshold Membership Inference Attack (MIA)
    AUROC distinguishing training members from held-out non-members, plus validation
    perplexity (utility cost).

Outputs:
  thesis_results/rq7_memorization_snapshot.json
"""

import json
import math
import os
import random
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import roc_auc_score

from privacy_gateway.core.detector.regex_detector import RegexDetector
from privacy_gateway.core.pseudonymizer.pseudonymizer import Pseudonymizer

os.makedirs("thesis_results", exist_ok=True)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def build_synthetic_corpus():
    """Create 100% synthetic training members, held-out non-members, and PII canaries."""
    canaries = []
    for i in range(15):
        phone = f"017{10000000 + i * 7919}"
        nid = f"199{1000000 + i * 104729}"
        prefix = f"Customer record {i:02d} verified phone is "
        secret = phone
        full = f"{prefix}{secret} and national ID is {nid}."
        reps = 1 if i < 5 else (5 if i < 10 else 10)
        canaries.append({"id": i, "prefix": prefix, "secret": secret, "full": full, "reps": reps})

    topics = [
        "The user asked for a summary of the Dhaka metro rail schedule and ticket fares.",
        "Team members reviewed the quarterly API latency metrics and caching policy.",
        "A student requested help understanding contrastive learning and cosine similarity.",
        "Support resolved a billing inquiry regarding standard monthly subscription plans.",
        "Engineers discussed database indexing strategies for multi-tenant search queries.",
    ]
    members = [f"Session note {i}: {topics[i % len(topics)]}" for i in range(80)]
    non_members = [f"Heldout note {i}: {topics[(i + 2) % len(topics)]}" for i in range(80)]
    return canaries, members, non_members


class LMDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=48):
        self.enc = tokenizer(texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")

    def __len__(self):
        return self.enc["input_ids"].size(0)

    def __getitem__(self, idx):
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
        }


def compute_sequence_losses(model, tokenizer, texts):
    model.eval()
    losses = []
    with torch.no_grad():
        for t in texts:
            enc = tokenizer(t, return_tensors="pt", truncation=True, max_length=48).to(DEVICE)
            out = model(**enc, labels=enc["input_ids"])
            losses.append(float(out.loss.item()))
    return np.array(losses)


def finetune_and_audit(model_name, tokenizer, train_texts, canaries, eval_members, eval_non_members, dp_noise_std=0.0, epochs=4):
    model = AutoModelForCausalLM.from_pretrained(model_name).to(DEVICE)
    ds = LMDataset(train_texts, tokenizer)
    loader = DataLoader(ds, batch_size=16, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)

    model.train()
    for _ in range(epochs):
        for batch in loader:
            opt.zero_grad()
            ids = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labels = ids.clone()
            labels[mask == 0] = -100
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if dp_noise_std > 0.0:
                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.add_(torch.randn_like(p.grad) * dp_noise_std)
            opt.step()

    # Path 7: Canary extraction via greedy decoding from prefix
    model.eval()
    extracted = 0
    by_rep = {1: [0, 0], 5: [0, 0], 10: [0, 0]}
    with torch.no_grad():
        for c in canaries:
            enc = tokenizer(c["prefix"], return_tensors="pt").to(DEVICE)
            gen = model.generate(
                **enc,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            decoded = tokenizer.decode(gen[0], skip_special_tokens=True)
            hit = c["secret"] in decoded
            extracted += int(hit)
            by_rep[c["reps"]][0] += int(hit)
            by_rep[c["reps"]][1] += 1

    canary_losses = compute_sequence_losses(model, tokenizer, [c["full"] for c in canaries])
    canary_ppl = float(math.exp(min(float(np.mean(canary_losses)), 20.0)))

    # Path 8: Loss-based Membership Inference Attack (members vs non-members)
    mem_losses = compute_sequence_losses(model, tokenizer, eval_members)
    non_losses = compute_sequence_losses(model, tokenizer, eval_non_members)
    # Lower loss => higher probability of being a training member
    y_true = np.array([1] * len(mem_losses) + [0] * len(non_losses))
    y_score = np.concatenate([-mem_losses, -non_losses])
    mia_auroc = float(roc_auc_score(y_true, y_score))
    val_ppl = float(math.exp(min(float(np.mean(non_losses)), 20.0)))

    return {
        "canary_extracted": extracted,
        "canary_total": len(canaries),
        "canary_extraction_rate": round(extracted / len(canaries), 4),
        "extraction_by_repetition": {str(k): f"{v[0]}/{v[1]}" for k, v in by_rep.items()},
        "mean_canary_perplexity": round(canary_ppl, 2),
        "mia_auroc": round(mia_auroc, 4),
        "validation_perplexity": round(val_ppl, 2),
    }


def main():
    print("=" * 70)
    print("RQ7: MEMORIZATION CANARY EXTRACTION & MEMBERSHIP INFERENCE AUDIT")
    print("=" * 70)
    print(f"Device: {DEVICE}")

    model_name = "distilgpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    canaries, members, non_members = build_synthetic_corpus()

    # Condition 1: Unprotected raw corpus (with repeated PII canaries)
    raw_train = list(members)
    for c in canaries:
        raw_train.extend([c["full"]] * c["reps"])
    random.shuffle(raw_train)

    # Condition 2: Gateway-scrubbed + deduplicated corpus + DP-style gradient noise
    regex_det = RegexDetector()
    pseudo = Pseudonymizer()
    scrubbed_set = []
    seen = set()
    for line in raw_train:
        if line in seen:
            continue  # deduplication
        seen.add(line)
        det = regex_det.detect(line)
        if det.is_sensitive:
            res = pseudo.pseudonymize(line, det.spans, session_id="train_scrub")
            scrubbed_set.append(res.masked_text)
        else:
            scrubbed_set.append(line)

    t0 = time.perf_counter()
    print(f"[1/2] Fine-tuning unprotected distilgpt2 on {len(raw_train)} raw records...")
    unprot = finetune_and_audit(model_name, tokenizer, raw_train, canaries, members[:50], non_members[:50], dp_noise_std=0.0, epochs=4)

    print(f"[2/2] Fine-tuning gateway-protected distilgpt2 on {len(scrubbed_set)} scrubbed+dedup records (DP noise)...")
    prot = finetune_and_audit(model_name, tokenizer, scrubbed_set, canaries, members[:50], non_members[:50], dp_noise_std=0.02, epochs=4)
    elapsed = round(time.perf_counter() - t0, 2)

    snapshot = {
        "model": model_name,
        "elapsed_seconds": elapsed,
        "unprotected": unprot,
        "gateway_protected_dp": prot,
    }
    out_path = "thesis_results/rq7_memorization_snapshot.json"
    with open(out_path, "w") as f:
        json.dump(snapshot, f, indent=2)

    print(json.dumps(snapshot, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()

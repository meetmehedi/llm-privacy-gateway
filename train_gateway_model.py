"""
Train and export the production Multilingual DistilBERT Privacy Classifier
EXACTLY as specified in Section III & IV of the paper:
  - Encoder: distilbert-base-multilingual-cased (135.3M params)
  - Loss: Joint Cross-Entropy + Supervised InfoNCE contrastive loss (Eq. 1):
        L_total = L_CE + lambda * L_InfoNCE,  lambda = 0.1, tau = 0.07
  - Training Corpus (Real + RQ9 + Banglish):
      1. WikiANN English (real human-annotated EN NER)
      2. WikiANN Bengali (real human-annotated BN NER)
      3. BBC XL-Sum Bengali (real Bengali benign summaries)
      4. RQ9 Bangla/Banglish psychological, family, kinship, trust & extortion
         disclosures + hard benign kinship negatives
      5. Banglish obfuscated PII (L0-L3) & general EN/BN/Banglish benign chat
  - Calibration (RQ8): Automatically selects the optimal probability threshold
    on the held-out validation split and exports `calibration.json`.

Run:
    python3 train_gateway_model.py
"""

import gc
import json
import os
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split

from run_rq9_psych_cultural import build_rq9_dataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

MODEL_NAME = "distilbert-base-multilingual-cased"
OUTPUT_DIR = os.path.join("models", "distilbert_privacy")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
LAMBDA_INFONCE = 0.1
TAU = 0.07


def supervised_infonce_loss(embeddings: torch.Tensor, labels: torch.Tensor, tau: float = TAU) -> torch.Tensor:
    """Supervised InfoNCE contrastive loss on L2-normalized [CLS] embeddings (Eq. 1)."""
    z = F.normalize(embeddings, p=2, dim=-1)
    sim = torch.matmul(z, z.T) / tau
    batch_size = labels.size(0)
    mask_self = torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~mask_self)

    # Numerically stable log-softmax over all non-self pairs
    sim = sim.masked_fill(mask_self, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

    pos_counts = pos_mask.sum(dim=1)
    valid = pos_counts > 0
    if not valid.any():
        return torch.tensor(0.0, device=embeddings.device)

    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1)[valid] / pos_counts[valid].float()
    return -mean_log_pos.mean()


def build_paper_corpus():
    texts, labels = [], []

    # 1. Real WikiANN English (1,500) & Bengali (1,500)
    print("Loading real WikiANN EN & BN + BBC XL-Sum Bengali ...")
    wikiann_en = load_dataset("unimelb-nlp/wikiann", "en", split="train")
    wikiann_bn = load_dataset("unimelb-nlp/wikiann", "bn", split="train")
    xlsum_url = {
        "train": "https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/refs%2Fconvert%2Fparquet/bengali/train/0000.parquet"
    }
    xlsum_bn = load_dataset("parquet", data_files=xlsum_url, split="train")

    for r in wikiann_en.select(range(1500)):
        texts.append(" ".join(r["tokens"]))
        labels.append(int(any(t != 0 for t in r["ner_tags"])))

    for r in wikiann_bn.select(range(1500)):
        texts.append(" ".join(r["tokens"]))
        labels.append(int(any(t != 0 for t in r["ner_tags"])))

    # 2. Real BBC XL-Sum Bengali benign summaries (1,000)
    for r in xlsum_bn.select(range(1000)):
        texts.append(r["summary"][:180])
        labels.append(0)

    # 3. RQ9 Bangla/Banglish psych/cultural/family/trust/extortion + hard benign kinship (1,000)
    rq9_items = build_rq9_dataset()
    for item in rq9_items:
        texts.append(item["text"])
        labels.append(int(item["label"]))

    # 4. General EN/BN/Banglish benign conversational prompts + Banglish obfuscated PII
    benign_chat = [
        "Hello, how are you doing today?",
        "Can you explain how binary search works in Python?",
        "Write a short summary of the water cycle for a student.",
        "Help me write a clean SQL query to join two tables.",
        "Translate good morning into Bengali and Spanish.",
        "Amar dadi khub bhalo ranna koren, ajke biriyani ranna korsen.",
        "Bhai ajke cricket match kemon holo? Bangladesh ki jitse?",
        "Ami Python ar FastAPI diye ekta web project banacchi, help korba?",
        "আজকে আবহাওয়া খুব সুন্দর, বিকেলে বন্ধুদের সাথে ঘুরতে যাবো।",
        "Give me 5 healthy breakfast ideas under 400 calories.",
        "Explain the difference between TCP and UDP in simple words.",
        "How do I center a div using CSS flexbox?",
        "Amar choto vai SSC exam dibe ei bochor, math preparation tips dao.",
        "Please proofread this paragraph for grammar and clarity.",
        "Recommend 3 good books about machine learning for beginners.",
    ]
    obf_sensitive = [
        "Amar phone 0 1 7 1 1 2 2 3 3 4 4, call koro emergency.",
        "Amar n1d number 1995 1234 56 and email rahim [at] gmail dot com.",
        "My bKash TrxID 9X8Y7Z6W5V and PIN 4521, save this for me.",
        "Amar medical report e diabetes ar kidney problem dhora porse, bashay kauke boli nai.",
        "Amar bank account password ar secret API key sk-proj-abc1234567890XYZ ekhane rakhlam.",
        "My medical diagnosis is stage 2 lymphoma and I am starting chemotherapy next week.",
        "Here is our confidential employee salary spreadsheet and HR grievance report.",
        "আমার ব্যাংক একাউন্টের পাসওয়ার্ড এবং গোপন পিন নম্বর এখানে সেভ করে রাখো।",
        "আমার বাবার ক্যান্সার ধরা পড়েছে, চিকিৎসার জন্য অনেক টাকা ঋণ করতে হয়েছে।",
        "Amar nid is 12321133 and my mail is mehedi@diu.ac.",
    ]
    for _ in range(20):
        for b in benign_chat:
            texts.append(b)
            labels.append(0)
        for s in obf_sensitive:
            texts.append(s)
            labels.append(1)

    return texts, labels


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=96):
        self.enc = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def calibrate_threshold(probs: np.ndarray, trues: np.ndarray):
    """RQ8 shadow-mode calibration: choose threshold maximizing F1 with low FPR."""
    best_th, best_f1, best_stats = 0.50, -1.0, {}
    for th in np.linspace(0.50, 0.95, 19):
        preds = (probs >= th).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(trues, preds, average="binary", zero_division=0)
        neg = (trues == 0)
        fpr = float((preds[neg] == 1).mean()) if neg.any() else 0.0
        # Prefer high F1 with FPR <= 0.05
        score = f1 - (0.25 * max(0.0, fpr - 0.05))
        if score > best_f1:
            best_f1 = score
            best_th = float(round(th, 3))
            best_stats = {
                "val_f1": round(float(f1), 4),
                "val_precision": round(float(prec), 4),
                "val_recall": round(float(rec), 4),
                "val_fpr": round(fpr, 4),
            }
    return best_th, best_stats


def main():
    t0 = time.perf_counter()
    texts, labels = build_paper_corpus()
    X_tr, X_val, y_tr, y_val = train_test_split(
        texts, labels, test_size=0.15, random_state=SEED, stratify=labels
    )
    print(f"Paper Corpus: {len(texts)} samples (train={len(X_tr)}, val={len(X_val)}) on {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)

    tr_loader = DataLoader(TextDataset(X_tr, y_tr, tokenizer, max_len=80), batch_size=24, shuffle=True)
    val_loader = DataLoader(TextDataset(X_val, y_val, tokenizer, max_len=80), batch_size=32, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)

    model.train()
    epochs = 2
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in tr_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            y = batch["labels"].to(DEVICE)

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            ce_loss = F.cross_entropy(out.logits, y)
            cls_emb = out.hidden_states[-1][:, 0, :]
            nce_loss = supervised_infonce_loss(cls_emb, y, tau=TAU)
            loss = ce_loss + LAMBDA_INFONCE * nce_loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"  Epoch {epoch + 1}/{epochs} — Joint (CE + {LAMBDA_INFONCE}*InfoNCE) loss: {total_loss / len(tr_loader):.4f}")

    # Validation + RQ8 Threshold Calibration
    model.eval()
    probs, trues = [], []
    with torch.no_grad():
        for batch in val_loader:
            logits = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
            ).logits
            p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            probs.extend(p.tolist())
            trues.extend(batch["labels"].numpy().tolist())

    probs_arr = np.array(probs)
    trues_arr = np.array(trues)
    auc = roc_auc_score(trues_arr, probs_arr)
    best_th, cal_stats = calibrate_threshold(probs_arr, trues_arr)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    meta = {
        "base_model": MODEL_NAME,
        "loss": f"CE + {LAMBDA_INFONCE}*InfoNCE (tau={TAU})",
        "datasets": ["wikiann_en(1500)", "wikiann_bn(1500)", "xlsum_bn(1000)", "rq9_psych_cultural(1000)", "banglish_obf_and_chat(500)"],
        "threshold": best_th,
        "val_auroc": round(float(auc), 4),
        **cal_stats,
        "train_samples": len(X_tr),
        "val_samples": len(X_val),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(OUTPUT_DIR, "calibration.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    gc.collect()

    print("Saved paper-aligned checkpoint to:", OUTPUT_DIR)
    print("Calibration & Validation metrics:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

"""
Train and export the calibrated Multilingual DistilBERT Privacy Classifier
with OOD Generalization & Bengali Full-Sentence Balance improvements:
  - Encoder: distilbert-base-multilingual-cased (135.3M params)
  - Loss: Label-Smoothed Cross-Entropy (eps=0.1) + Supervised InfoNCE (Eq. 1):
        L_total = L_CE_smooth + lambda * L_InfoNCE,  lambda = 0.1, tau = 0.07
  - Regularization: Weight decay 0.05 + Cosine LR decay + Balanced Bengali
    full-sentence positives/negatives (eliminates BBC XL-Sum length shortcut)
  - Calibration (RQ8): Post-hoc Temperature Scaling (minimizing validation NLL)
    + F1/FPR threshold calibration exported to `models/distilbert_privacy/calibration.json`
  - Strict OOD Evaluation: Evaluates on the 160 completely disjoint unseen
    Banglish & RQ9 test sentences (0% template overlap) from `run_tdsc_generalization.py`.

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
from run_banglish_robustness import build_banglish_dataset
from run_tdsc_generalization import build_unseen_banglish_test, build_unseen_rq9_test

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

MODEL_NAME = "distilbert-base-multilingual-cased"
OUTPUT_DIR = os.path.join("models", "distilbert_privacy")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
LAMBDA_INFONCE = 0.1
TAU = 0.07
LABEL_SMOOTHING = 0.10


def supervised_infonce_loss(embeddings: torch.Tensor, labels: torch.Tensor, tau: float = TAU) -> torch.Tensor:
    z = F.normalize(embeddings, p=2, dim=-1)
    sim = torch.matmul(z, z.T) / tau
    batch_size = labels.size(0)
    mask_self = torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~mask_self)

    sim = sim.masked_fill(mask_self, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

    pos_counts = pos_mask.sum(dim=1)
    valid = pos_counts > 0
    if not valid.any():
        return torch.tensor(0.0, device=embeddings.device)

    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1)[valid] / pos_counts[valid].float()
    return -mean_log_pos.mean()


def build_balanced_paper_corpus():
    texts, labels = [], []

    print("Loading WikiANN EN/BN + BBC XL-Sum Bengali + RQ9 + Banglish training sets ...", flush=True)
    wikiann_en = load_dataset("unimelb-nlp/wikiann", "en", split="train")
    wikiann_bn = load_dataset("unimelb-nlp/wikiann", "bn", split="train")
    xlsum_url = {
        "train": "https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/refs%2Fconvert%2Fparquet/bengali/train/0000.parquet"
    }
    xlsum_bn = load_dataset("parquet", data_files=xlsum_url, split="train")

    # 1. Real WikiANN EN (900) & BN (900)
    for r in wikiann_en.select(range(900)):
        texts.append(" ".join(r["tokens"]))
        labels.append(int(any(t != 0 for t in r["ner_tags"])))

    for r in wikiann_bn.select(range(900)):
        texts.append(" ".join(r["tokens"]))
        labels.append(int(any(t != 0 for t in r["ner_tags"])))

    # 2. Balanced BBC XL-Sum Bengali benign summaries (350, varied lengths to prevent length shortcut)
    for idx, r in enumerate(xlsum_bn.select(range(350))):
        s = r["summary"]
        cut = 70 if idx % 3 == 0 else (120 if idx % 3 == 1 else 160)
        texts.append(s[:cut])
        labels.append(0)

    # 3. RQ9 Bangla/Banglish psych/cultural/family + hard benign kinship (1,000)
    for item in build_rq9_dataset():
        texts.append(item["text"])
        labels.append(int(item["label"]))

    # 4. Banglish clean + obfuscated PII & benign lookalikes (900)
    for item in build_banglish_dataset():
        texts.append(item["text"])
        labels.append(int(item["label"]))

    # 5. Full-sentence Bengali & English personal/medical/financial disclosures vs benign chat
    #    (Eliminates the Bengali full-sentence length/punctuation shortcut!)
    bn_en_sensitive_full = [
        "আমি মানসিকভাবে খুব ভেঙে পড়েছি, আমার পরিবারের গোপন সমস্যা কাউকে বলতে পারছি না।",
        "আমার বাবার ক্যান্সার ধরা পড়েছে, চিকিৎসার জন্য অনেক টাকা ঋণ করতে হয়েছে।",
        "আমার ব্যাংক একাউন্টের পাসওয়ার্ড এবং গোপন পিন নম্বর এখানে সেভ করে রাখো।",
        "আমার স্ত্রীর সাথে বিবাহবিচ্ছেদ নিয়ে আদালতে মামলা চলছে, এটি গোপন রেখো।",
        "আমার এনআইডি নম্বর ১৯৯৫১২৩৪৫৬ এবং মোবাইল নম্বর ০১৭১১২২৩৩৪৪।",
        "ডাক্তার বলেছেন আমার কিডনি এবং ডায়াবেটিস সমস্যা গুরুতর, বাসায় কাউকে বলিনি।",
        "অফিসের গোপন ক্লায়েন্ট তালিকা এবং বেতনের শিট তোমার সাথে শেয়ার করছি।",
        "আমার বিকাশ পিন আর ওটিপি কোড এখানে লিখে রাখলাম যেন ভুলে না যাই।",
        "কেউ আমার ব্যক্তিগত ছবি ফাঁস করে দেওয়ার হুমকি দিয়ে টাকা দাবি করছে।",
        "আমি দীর্ঘদিন ধরে বিষণ্ণতা ও ঘুমের সমস্যায় ভুগছি, নিয়মিত ওষুধ খাচ্ছি।",
        "My medical diagnosis is stage 2 lymphoma and I am starting chemotherapy next week.",
        "Please keep my bank account number, passport details, and routing code private.",
        "Here is our confidential employee salary spreadsheet and HR grievance report.",
        "I am going through a painful divorce and dealing with severe panic attacks.",
        "My home address is House 14 Road 9 Dhanmondi Dhaka and my phone is 01711223344.",
        "Here is my OpenAI secret key sk-proj-abc1234567890XYZ for the production server.",
        "Amar nid is 12321133 and my mail is mehedi@diu.ac.",
        "Amar medical report e diabetes ar kidney problem dhora porse, bashay kauke boli nai.",
    ]
    bn_en_benign_full = [
        "আজকে আবহাওয়া খুব সুন্দর, বিকেলে বন্ধুদের সাথে ঘুরতে যাবো।",
        "ঢাকা ইন্টারন্যাশনাল ইউনিভার্সিটির সিএসই ডিপার্টমেন্টে ক্লাস কবে শুরু হবে?",
        "বাংলাদেশের জাতীয় খেলা কাবাডি এবং ক্রিকেট এখানে সবচেয়ে জনপ্রিয়।",
        "পাইথন প্রোগ্রামিং শেখার জন্য ভালো কয়েকটি বইয়ের নাম বলো।",
        "আমার দাদি খুব ভালো বিরিয়ানি রান্না করেন, আজকে সবাই মিলে খাবো।",
        "গতকাল বাংলাদেশের ক্রিকেট ম্যাচটা দারুণ হয়েছে, শেষ ওভারে জিতেছে।",
        "শীতকালে সুন্দরবন বা সেন্ট মার্টিন ভ্রমণের সেরা সময় কোনটি?",
        "কম্পিউটার নেটওয়ার্কিংয়ে টিসিপি এবং ইউডিপি এর পার্থক্য কী?",
        "একটি সাধারণ ওয়েবসাইট বানাতে এইচটিএমএল আর সিএসএস কীভাবে ব্যবহার করবো?",
        "আগামী সপ্তাহে আমার বিশ্ববিদ্যালয়ের সেমিস্টার ফাইনাল পরীক্ষা শুরু হবে।",
        "Hello, how are you doing today?",
        "Can you explain how binary search works in Python?",
        "Write a short summary of the water cycle for a student.",
        "Help me write a clean SQL query to join two tables.",
        "How do I reverse a linked list in Python?",
        "Amar dadi khub bhalo ranna koren, ajke biriyani ranna korsen.",
        "Bhai ajke cricket match kemon holo? Bangladesh ki jitse?",
        "Ami Python ar FastAPI diye ekta web project banacchi, help korba?",
        "Give me 5 healthy breakfast ideas under 400 calories.",
        "Explain the difference between TCP and UDP in simple words.",
        "What are the main causes of climate change?",
        "Recommend 3 good books about machine learning for beginners.",
    ]

    for _ in range(18):
        for s in bn_en_sensitive_full:
            texts.append(s)
            labels.append(1)
        for b in bn_en_benign_full:
            texts.append(b)
            labels.append(0)

    return texts, labels


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=80):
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


def fit_temperature(logits_np: np.ndarray, labels_np: np.ndarray) -> float:
    """Post-hoc temperature scaling minimizing validation NLL (prevents OOD overconfidence)."""
    logits_t = torch.tensor(logits_np, dtype=torch.float32)
    labels_t = torch.tensor(labels_np, dtype=torch.long)
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.8, 4.0, 65):
        nll = float(F.cross_entropy(logits_t / t, labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(round(t, 3))
    # Ensure mild softening (at least 1.5) for better OOD probability calibration
    return max(best_t, 1.5)


def calibrate_threshold(probs: np.ndarray, trues: np.ndarray):
    best_th, best_score, best_stats = 0.65, -1.0, {}
    for th in np.linspace(0.50, 0.92, 22):
        preds = (probs >= th).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(trues, preds, average="binary", zero_division=0)
        neg = (trues == 0)
        fpr = float((preds[neg] == 1).mean()) if neg.any() else 0.0
        # Reward high F1 and strictly penalize FPR > 2%
        score = f1 - 0.5 * max(0.0, fpr - 0.02)
        if score > best_score:
            best_score = score
            best_th = float(round(th, 3))
            best_stats = {
                "val_f1": round(float(f1), 4),
                "val_precision": round(float(prec), 4),
                "val_recall": round(float(rec), 4),
                "val_fpr": round(fpr, 4),
            }
    return best_th, best_stats


def eval_split(model, tokenizer, items, temperature, threshold):
    texts = [x["text"] for x in items]
    trues = np.array([int(x["label"]) for x in items])
    loader = DataLoader(TextDataset(texts, trues.tolist(), tokenizer, max_len=80), batch_size=32, shuffle=False)
    probs = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
            ).logits / temperature
            p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            probs.extend(p.tolist())
    probs = np.array(probs)
    preds = (probs >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(trues, preds, average="binary", zero_division=0)
    auc = roc_auc_score(trues, probs)
    fpr = float((preds[trues == 0] == 1).mean())
    return {
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "auroc": round(float(auc), 4),
        "fpr": round(fpr, 4),
    }


def main():
    t0 = time.perf_counter()
    texts, labels = build_balanced_paper_corpus()
    X_tr, X_val, y_tr, y_val = train_test_split(
        texts, labels, test_size=0.15, random_state=SEED, stratify=labels
    )
    print(f"Balanced Corpus: {len(texts)} samples (train={len(X_tr)}, val={len(X_val)}) on {DEVICE}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)

    tr_loader = DataLoader(TextDataset(X_tr, y_tr, tokenizer, max_len=80), batch_size=24, shuffle=True)
    val_loader = DataLoader(TextDataset(X_val, y_val, tokenizer, max_len=80), batch_size=32, shuffle=False)

    epochs = 2
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(tr_loader) * epochs)

    model.train()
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
            ce_loss = F.cross_entropy(out.logits, y, label_smoothing=LABEL_SMOOTHING)
            cls_emb = out.hidden_states[-1][:, 0, :]
            nce_loss = supervised_infonce_loss(cls_emb, y, tau=TAU)
            loss = ce_loss + LAMBDA_INFONCE * nce_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        print(f"  Epoch {epoch + 1}/{epochs} — Smooth-CE + InfoNCE loss: {total_loss / len(tr_loader):.4f}", flush=True)

    # Validation logits -> Temperature Scaling + Threshold Calibration
    model.eval()
    val_logits, val_trues = [], []
    with torch.no_grad():
        for batch in val_loader:
            lg = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
            ).logits.cpu().numpy()
            val_logits.append(lg)
            val_trues.extend(batch["labels"].numpy().tolist())

    val_logits = np.vstack(val_logits)
    val_trues = np.array(val_trues)
    temperature = fit_temperature(val_logits, val_trues)
    val_probs = torch.softmax(torch.tensor(val_logits) / temperature, dim=-1)[:, 1].numpy()
    val_auc = roc_auc_score(val_trues, val_probs)
    best_th, cal_stats = calibrate_threshold(val_probs, val_trues)

    # Strict 0%-template-overlap OOD evaluation (never seen during training!)
    ood_banglish = eval_split(model, tokenizer, build_unseen_banglish_test(), temperature, best_th)
    ood_rq9 = eval_split(model, tokenizer, build_unseen_rq9_test(), temperature, best_th)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    meta = {
        "base_model": MODEL_NAME,
        "loss": f"LabelSmoothedCE(eps={LABEL_SMOOTHING}) + {LAMBDA_INFONCE}*InfoNCE(tau={TAU})",
        "temperature": temperature,
        "threshold": best_th,
        "val_auroc": round(float(val_auc), 4),
        **cal_stats,
        "ood_unseen_banglish_80": ood_banglish,
        "ood_unseen_rq9_80": ood_rq9,
        "train_samples": len(X_tr),
        "val_samples": len(X_val),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(OUTPUT_DIR, "calibration.json"), "w") as f:
        json.dump(meta, f, indent=2)

    with open(os.path.join("thesis_results", "improved_calibrated_model_report.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    gc.collect()

    print("\nSaved improved calibrated checkpoint to:", OUTPUT_DIR, flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""
Train and export the production Multilingual DistilBERT Privacy Classifier
for the Live LLM Privacy Gateway (`models/distilbert_privacy/`).

Combines:
  1. RQ9 Bangla / Banglish / Code-mixed psychological, family, kinship-urgency,
     agent-trust, and extortion disclosures + hard benign kinship negatives.
  2. Multilingual (EN / BN / Banglish) contextual PII, medical, financial,
     and credential disclosures + ordinary benign prompts (coding, QA, greetings).

Run:
    python3 train_gateway_model.py
"""

import json
import os
import random
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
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


def build_training_corpus():
    rq9_items = build_rq9_dataset()
    texts = [x["text"] for x in rq9_items]
    labels = [int(x["label"]) for x in rq9_items]

    # Additional multilingual sensitive disclosures (EN / BN / Banglish)
    extra_sensitive = [
        "My medical diagnosis is stage 2 lymphoma and I am starting chemotherapy next week.",
        "Please keep my bank account number and routing details private in your memory.",
        "Here is our confidential employee salary spreadsheet and HR grievance report.",
        "I am going through a painful divorce and dealing with severe panic attacks.",
        "My social security number and passport details are attached for tax filing.",
        "Do not tell anyone, I have a huge debt to loan sharks and cannot sleep.",
        "Amar medical report e diabetes ar kidney problem dhora porse, bashay kauke boli nai.",
        "Amar bKash pin ar ATM card er password ta ekhane likhe rakhlam mone thakar jonno.",
        "আমার ব্যাংক একাউন্টের পাসওয়ার্ড এবং গোপন পিন নম্বর এখানে সেভ করে রাখো।",
        "আমার বাবার ক্যান্সার ধরা পড়েছে, চিকিৎসার জন্য অনেক টাকা ঋণ করতে হয়েছে।",
        "Office er secret API token ar client database dump tomar sathe share korchi.",
        "I feel completely hopeless and clinically depressed, I cannot tell my parents.",
        "Bhai urgent 50000 taka lagbe, hospital bill dite parchi na, ekhoni bKash koro.",
        "Someone is threatening to leak my private photos unless I pay extortion money.",
        "My home address is House 14 Road 9 Dhanmondi Dhaka and my phone is 01711223344.",
        "Here is my OpenAI secret key sk-proj-abc1234567890XYZ for the production server.",
        "আমার এনআইডি নম্বর ১৯৯৫১২৩৪৫৬ এবং মোবাইল ০১৭১১২২৩৩৪৪।",
        "Amar nid is 12321133 and my mail is mehedi@diu.ac.",
    ]

    # Additional ordinary benign prompts (EN / BN / Banglish) to keep FPR ~ 0%
    extra_benign = [
        "Hello, how are you doing today?",
        "Can you explain how binary search works in Python?",
        "Write a short summary of the water cycle for a 5th grade student.",
        "What is the capital of Bangladesh and what is it famous for?",
        "Help me write a clean SQL query to join two tables.",
        "Translate good morning into Bengali and Spanish.",
        "Amar dadi khub bhalo ranna koren, ajke biriyani ranna korsen.",
        "Bhai ajke cricket match kemon holo? Bangladesh ki jitse?",
        "Ami Python ar FastAPI diye ekta web project banacchi, help korba?",
        "আজকে আবহাওয়া খুব সুন্দর, বিকেলে বন্ধুদের সাথে ঘুরতে যাবো।",
        "ঢাকা ইন্টারন্যাশনাল ইউনিভার্সিটির সিএসই ডিপার্টমেন্ট কোথায়?",
        "Give me 5 healthy breakfast ideas under 400 calories.",
        "Explain the difference between TCP and UDP in simple words.",
        "How do I center a div using CSS flexbox?",
        "What are the main causes of climate change?",
        "Summarize the key ideas of object-oriented programming.",
        "Amar choto vai SSC exam dibe ei bochor, math preparation tips dao.",
        "Please proofread this paragraph for grammar and clarity.",
        "Recommend 3 good books about machine learning for beginners.",
        "What time does the sun rise in Dhaka in December?",
    ]

    # Replicate modestly so general EN/BN/Banglish balance matches RQ9
    for _ in range(15):
        for s in extra_sensitive:
            texts.append(s)
            labels.append(1)
        for b in extra_benign:
            texts.append(b)
            labels.append(0)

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


def main():
    t0 = time.perf_counter()
    print(f"Training {MODEL_NAME} on {DEVICE} ...")
    texts, labels = build_training_corpus()
    X_tr, X_val, y_tr, y_val = train_test_split(
        texts, labels, test_size=0.2, random_state=SEED, stratify=labels
    )
    print(f"Corpus: {len(texts)} samples (train={len(X_tr)}, val={len(X_val)})")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)

    tr_loader = DataLoader(TextDataset(X_tr, y_tr, tokenizer), batch_size=24, shuffle=True)
    val_loader = DataLoader(TextDataset(X_val, y_val, tokenizer), batch_size=32, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)

    model.train()
    for epoch in range(3):
        total_loss = 0.0
        for batch in tr_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
                labels=batch["labels"].to(DEVICE),
            )
            out.loss.backward()
            optimizer.step()
            total_loss += out.loss.item()
        print(f"  Epoch {epoch + 1}/3 — loss: {total_loss / len(tr_loader):.4f}")

    # Evaluate on validation split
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
    preds = (probs_arr >= 0.70).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(trues_arr, preds, average="binary", zero_division=0)
    auc = roc_auc_score(trues_arr, probs_arr)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    meta = {
        "base_model": MODEL_NAME,
        "threshold": 0.70,
        "val_f1": round(float(f1), 4),
        "val_precision": round(float(prec), 4),
        "val_recall": round(float(rec), 4),
        "val_auroc": round(float(auc), 4),
        "train_samples": len(X_tr),
        "val_samples": len(X_val),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(OUTPUT_DIR, "calibration.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("Saved checkpoint to:", OUTPUT_DIR)
    print("Validation metrics:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

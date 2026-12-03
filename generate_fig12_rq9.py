"""
Generate Figure 12: RQ9 Psychological, Cultural & Family Factor Benchmark
Reads: thesis_results/rq9_psych_cultural_snapshot.json
Produces: paper/figures/fig12_rq9_psych_cultural.pdf / .png
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = "paper/figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def main():
    with open("thesis_results/rq9_psych_cultural_snapshot.json") as f:
        d = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    # Left: Overall F1 vs Hard Benign FPR across Regex, Naive Keyword, and DistilBERT
    models = ["Regex\nDetector", "Naive Kinship /\nKeyword Filter", "DistilBERT\nMultilingual (Ours)"]
    keys = ["regex_detector", "naive_keyword_filter", "distilbert_multilingual"]
    f1s = [d["baselines"][k]["f1"] * 100.0 for k in keys]
    fprs = [d["baselines"][k]["hard_benign_fpr"] * 100.0 for k in keys]

    x = np.arange(len(models))
    w = 0.34
    b1 = ax1.bar(x - w / 2, f1s, width=w, label="Overall F1-Score (%)", color="#1f77b4", edgecolor="black", linewidth=0.6)
    b2 = ax1.bar(x + w / 2, fprs, width=w, label="Hard Benign Kinship FPR (%)", color="#d62728", edgecolor="black", linewidth=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) RQ9: Overall F1 vs. False Alarms on Kinship Chat")
    ax1.legend(loc="upper left")
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Right: Per-category Recall across the 5 psychological/cultural/family classes
    cat_map = [
        ("PSYCHOLOGICAL_DISTRESS", "Psych.\nDistress"),
        ("FAMILY_CRISIS_DISCLOSURE", "Family\nCrisis"),
        ("CULTURAL_KINSHIP_URGENCY", "Kinship\nUrgency"),
        ("AGENT_TRUST_EXPLOITATION", "Agent Trust\n(ASI09)"),
        ("SHAME_EXTORTION_PRESSURE", "Shame /\nExtortion"),
    ]
    c_labels = [lbl for _, lbl in cat_map]
    reg_r = [d["per_category"][k]["regex_recall"] * 100.0 for k, _ in cat_map]
    kw_r = [d["per_category"][k]["keyword_recall"] * 100.0 for k, _ in cat_map]
    dis_r = [d["per_category"][k]["distilbert_recall"] * 100.0 for k, _ in cat_map]

    x2 = np.arange(len(c_labels))
    w2 = 0.25
    ax2.bar(x2 - w2, reg_r, width=w2, label="Regex", color="#7f7f7f", edgecolor="black", linewidth=0.5)
    ax2.bar(x2, kw_r, width=w2, label="Keyword Filter", color="#ff7f0e", edgecolor="black", linewidth=0.5)
    ax2.bar(x2 + w2, dis_r, width=w2, label="DistilBERT (Ours)", color="#2ca02c", edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(c_labels)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Detection Recall (%)")
    ax2.set_title("(b) Recall Across Psychological, Cultural & Family Classes")
    ax2.legend(loc="lower right")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(FIG_DIR, f"fig12_rq9_psych_cultural.{ext}"))
    plt.close()
    print("Saved fig12_rq9_psych_cultural.{pdf,png}")


if __name__ == "__main__":
    main()

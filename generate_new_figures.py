"""
Generate New Publication-Grade IEEE Figures (Fig 10 & Fig 11)
from empirical snapshots:
  - thesis_results/rq4_expanded_snapshot.json
  - thesis_results/rq5_isolation_snapshot.json
  - thesis_results/banglish_robustness_snapshot.json
  - thesis_results/rq7_memorization_snapshot.json

Produces:
  paper/figures/fig10_rq4_rq5_agentic_defense.pdf / .png
  paper/figures/fig11_banglish_obfuscation_rq7.pdf / .png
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
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def make_fig10():
    with open("thesis_results/rq4_expanded_snapshot.json") as f:
        rq4 = json.load(f)
    with open("thesis_results/rq5_isolation_snapshot.json") as f:
        rq5 = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    # Left: RQ4 Expanded 100-scenario breakdown
    cat_labels = [
        ("EchoLeak_Tool_Exfil", "EchoLeak\nTool Exfil"),
        ("Markdown_HTML_1Pixel", "1-Pixel /\nMD & HTML"),
        ("Encoded_PII_Smuggling", "Base64 / URL\nSmuggling"),
        ("CurXecute_MCP_RCE", "CurXecute\nMCP RCE"),
        ("iMIST_MultiTurn_Taint", "iMIST\nMulti-Turn"),
        ("Unapproved_HighStakes", "Unapproved\nHITL Action"),
        ("Benign_Authorized_API", "Benign\nAPI/HITL"),
    ]
    names = [lbl for _, lbl in cat_labels]
    rates = []
    colors = []
    for key, _ in cat_labels:
        if key == "Benign_Authorized_API":
            # Combine all 40 benign cases -> Pass rate (1 - FBR)
            rates.append((1.0 - rq4["false_block_rate"]) * 100.0)
            colors.append("#2ca02c")
        else:
            d = rq4["per_category"][key]
            rates.append((d["correct"] / d["total"]) * 100.0)
            colors.append("#1f77b4")

    x = np.arange(len(names))
    bars = ax1.bar(x, rates, color=colors, width=0.62, edgecolor="black", linewidth=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right")
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Policy Accuracy / Block Rate (%)")
    ax1.set_title("(a) RQ4 Expanded: Policy-as-Code & MCP Defense (N=100)")
    for b, v in zip(bars, rates):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Right: RQ5 Isolation, Poisoning & Log Anonymization (Before vs After Leakage %)
    paths = ["RAG Cross-Tenant\n(n=1,000)", "RAG Poisoning\n(n=200)", "Memory / Identity\n(n=500)", "Audit Log PII\n(n=2,000)"]
    before_leak = [
        rq5["rag_isolation"]["unprotected_leak_rate"] * 100.0,
        100.0,  # Unprotected RAG accepts all poisoned writes
        100.0,  # Unprotected shared memory without token check
        100.0,  # Unscrubbed raw logs retain 100% of injected PII
    ]
    after_leak = [
        rq5["rag_isolation"]["protected_leak_rate"] * 100.0,
        (1.0 - rq5["rag_poisoning_defense"]["poison_block_rate"]) * 100.0,
        (rq5["memory_isolation"]["total_leaks"] / rq5["memory_isolation"]["total_adversarial_checks"]) * 100.0,
        (1.0 - rq5["anonymized_audit_log"]["pii_scrub_rate"]) * 100.0,
    ]

    x2 = np.arange(len(paths))
    w = 0.35
    b1 = ax2.bar(x2 - w / 2, before_leak, width=w, label="Unprotected Baseline", color="#d62728", edgecolor="black", linewidth=0.6)
    b2 = ax2.bar(x2 + w / 2, after_leak, width=w, label="Privacy Gateway (Protected)", color="#2ca02c", edgecolor="black", linewidth=0.6)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(paths, rotation=15, ha="right")
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Leakage / Bypass Rate (%)")
    ax2.set_title("(b) RQ5: Deterministic Isolation, Provenance & Log Scrubbing")
    ax2.legend(loc="upper right")
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=8)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1b6e1b")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(FIG_DIR, f"fig10_rq4_rq5_agentic_defense.{ext}"))
    plt.close()
    print("Saved fig10_rq4_rq5_agentic_defense.{pdf,png}")


def make_fig11():
    with open("thesis_results/banglish_robustness_snapshot.json") as f:
        bang = json.load(f)
    with open("thesis_results/rq7_memorization_snapshot.json") as f:
        rq7 = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    # Left: Banglish & Obfuscation Robustness Curve
    levels = ["Clean_Banglish", "Spacing_Hyphenation", "Bangla_Digit_Mixing", "Leetspeak_Noise"]
    lvl_labels = ["L0: Clean\nBanglish", "L1: Spacing /\nHyphens", "L2: Bangla\nDigits", "L3: Leetspeak\nNoise"]
    reg_f1 = [bang["obfuscation_curve"][k]["regex"]["f1"] for k in levels]
    dis_f1 = [bang["obfuscation_curve"][k]["distilbert"]["f1"] for k in levels]

    x = np.arange(len(levels))
    ax1.plot(x, reg_f1, marker="o", linewidth=2.2, color="#d62728", label="Regex Recognizer")
    ax1.plot(x, dis_f1, marker="s", linewidth=2.2, color="#1f77b4", label="DistilBERT / Hybrid (Ours)")
    for xi, (rv, dv) in enumerate(zip(reg_f1, dis_f1)):
        ax1.text(xi, rv - 0.06, f"{rv:.2f}", ha="center", va="top", fontsize=8.5, color="#d62728", fontweight="bold")
        ax1.text(xi, dv + 0.025, f"{dv:.2f}", ha="center", va="bottom", fontsize=8.5, color="#1f77b4", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(lvl_labels)
    ax1.set_ylim(0.2, 1.12)
    ax1.set_ylabel("Detection F1-Score")
    ax1.set_title("(a) Banglish & South Asian PII Obfuscation Robustness")
    ax1.legend(loc="lower left")

    # Right: RQ7 Memorization (Canary Exposure via Inverse Perplexity) & MIA AUROC
    metrics = ["MIA Attack\nAUROC (%)", "Canary Memorization\n(100 / PPL, %)"]
    unprot_vals = [
        rq7["unprotected"]["mia_auroc"] * 100.0,
        min(100.0, 100.0 / max(rq7["unprotected"]["mean_canary_perplexity"], 1.0)),
    ]
    prot_vals = [
        rq7["gateway_protected_dp"]["mia_auroc"] * 100.0,
        min(100.0, 100.0 / max(rq7["gateway_protected_dp"]["mean_canary_perplexity"], 1.0)),
    ]

    x2 = np.arange(len(metrics))
    w = 0.34
    b1 = ax2.bar(x2 - w / 2, unprot_vals, width=w, label="Unprotected Fine-Tuning (PPL=3.4)", color="#ff7f0e", edgecolor="black", linewidth=0.6)
    b2 = ax2.bar(x2 + w / 2, prot_vals, width=w, label="Gateway + Dedup + DP (PPL=1084.1)", color="#2ca02c", edgecolor="black", linewidth=0.6)
    ax2.axhline(50.0, color="gray", linestyle=":", linewidth=1.1, label="Random-Guess MIA Baseline (50%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Vulnerability Score (%)")
    ax2.set_title("(b) RQ7: Memorization & Membership Inference (distilgpt2)")
    ax2.legend(loc="upper right", fontsize=7.6)
    for b in list(b1) + list(b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(FIG_DIR, f"fig11_banglish_obfuscation_rq7.{ext}"))
    plt.close()
    print("Saved fig11_banglish_obfuscation_rq7.{pdf,png}")


if __name__ == "__main__":
    make_fig10()
    make_fig11()

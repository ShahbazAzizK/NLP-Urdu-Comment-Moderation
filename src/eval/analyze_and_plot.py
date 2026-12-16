"""Generate comparison tables, publication-quality IEEE plots, and 50-example error analysis
from Maab et al. (2026) reproduction + CSAP ablation results.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "maab2026"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Paper Table 2 & Table 3 reported Macro-F1 (%) for direct comparison
PAPER_TABLE2_COARSE = {
    ("llama3.2:3b", "english", False): 64.08,
    ("llama3.2:3b", "english", True): 67.12,
    ("llama3.2:3b", "roman_urdu", False): 50.87,
    ("llama3.2:3b", "roman_urdu", True): 53.53,
    ("llama3.2:3b", "urdu", False): 48.60,
    ("llama3.2:3b", "urdu", True): 49.55,
    ("llama3:8b", "english", False): 65.30,
    ("llama3:8b", "english", True): 69.82,
    ("llama3:8b", "roman_urdu", False): 63.88,
    ("llama3:8b", "roman_urdu", True): 65.02,
    ("llama3:8b", "urdu", False): 44.69,
    ("llama3:8b", "urdu", True): 49.79,
    ("qwen2:7b", "english", False): 73.21,
    ("qwen2:7b", "english", True): 75.77,
    ("qwen2:7b", "roman_urdu", False): 67.40,
    ("qwen2:7b", "roman_urdu", True): 69.80,
}

PAPER_TABLE2_FINE = {
    ("llama3:8b", False): 53.33,
    ("llama3:8b", True): 53.15,
    ("qwen2:7b", False): 49.90,
    ("qwen2:7b", True): 49.63,
}

PAPER_TABLE3_RUTUBE = {
    ("llama3:8b", False): 65.95,
    ("llama3:8b", True): 68.12,
    ("qwen2:7b", False): 66.20,
    ("qwen2:7b", True): 68.60,
}

MODEL_DISPLAY = {
    "llama3.2:3b": "Llama-3.2-3B",
    "llama3:8b": "Llama-3-8B",
    "qwen2:7b": "Qwen-2-7B",
    "qwen3.5:4b": "Qwen-3.5-4B",
}


def load_all() -> tuple[dict[tuple, dict[str, Any]], dict[str, Any]]:
    master_path = RES_DIR / "master_summary.json"
    all_runs = json.loads(master_path.read_text(encoding="utf-8"))
    by_key: dict[tuple, dict[str, Any]] = {}
    for r in all_runs:
        key = (r["dataset"], r["model"], r["lang"], r["few_shot"], r["csap_n"])
        # Prefer larger n_total if duplicate keys exist
        if key not in by_key or r["metrics"]["n_total"] >= by_key[key]["metrics"]["n_total"]:
            by_key[key] = r
    classical = {}
    for c_path in (ROOT / "results" / "classical_baselines.json", RES_DIR / "classical_baselines.json"):
        if c_path.exists():
            classical = json.loads(c_path.read_text(encoding="utf-8"))
            break
    return by_key, classical


def plot_repro_comparison(by_key: dict) -> None:
    models = ["llama3.2:3b", "llama3:8b", "qwen2:7b"]
    labels = []
    paper_vals = []
    ours_vals = []
    for m in models:
        for fs, tag in [(False, "0-shot"), (True, "4-shot")]:
            k = ("ruhsold_coarse", m, "english", fs, 0)
            if k in by_key:
                labels.append(f"{MODEL_DISPLAY[m]}\n({tag})")
                paper_vals.append(PAPER_TABLE2_COARSE[(m, "english", fs)])
                ours_vals.append(by_key[k]["metrics"]["macro_f1"] * 100)

    if not labels:
        return
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=300)
    b1 = ax.bar(x - w / 2, paper_vals, w, label="Maab et al. (EACL 2026) Reported", color="#4C72B0")
    b2 = ax.bar(x + w / 2, ours_vals, w, label="Our Local Reproduction (4-bit Ollama)", color="#DD8452")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("RUHSOLD Coarse-Grained (English Prompt): Paper vs. Local Reproduction")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + 1.0), ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_repro_comparison.png")
    plt.close()


def plot_prompt_lang_comparison(by_key: dict) -> None:
    models = ["llama3.2:3b", "llama3:8b", "qwen2:7b"]
    langs = ["english", "roman_urdu", "urdu"]
    lang_names = ["English", "Roman Urdu", "Urdu"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=300, sharey=True)
    for ax, (fs, title) in zip(axes, [(False, "Zero-Shot (Table 7)"), (True, "4-Shot (Table 10)")]):
        mat = np.zeros((len(models), len(langs)))
        for i, m in enumerate(models):
            for j, lg in enumerate(langs):
                k = ("ruhsold_coarse", m, lg, fs, 0)
                mat[i, j] = by_key[k]["metrics"]["macro_f1"] * 100 if k in by_key else np.nan
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=95, aspect="auto")
        ax.set_xticks(range(len(langs)))
        ax.set_xticklabels(lang_names)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([MODEL_DISPLAY[m] for m in models])
        ax.set_title(title)
        for i in range(len(models)):
            for j in range(len(langs)):
                val = mat[i, j]
                txt = f"{val:.1f}%" if not np.isnan(val) else "N/A"
                ax.text(j, i, txt, ha="center", va="center", color="white" if val > 55 else "black", fontsize=9, fontweight="bold")
    fig.suptitle("Prompt Language Effect on RUHSOLD Coarse-Grained (Macro-F1)", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_prompt_lang_heatmap.png")
    plt.close()


def plot_csap_ablation(by_key: dict) -> None:
    models = ["llama3.2:3b", "llama3:8b", "qwen2:7b", "qwen3.5:4b"]
    ns = [0, 5, 15]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), dpi=300, sharey=True)
    for ax, (ds, title) in zip(
        axes,
        [("ruhsold_coarse", "Standard RUHSOLD Test (N=300)"), ("ruhsold_spelling", "RUHSOLD++ Spelling-Variation Stress (N=300)")],
    ):
        for m, marker in zip(models, ["o", "s", "^", "D"]):
            ys = []
            for n_align in ns:
                k = (ds, m, "english", True, n_align)
                ys.append(by_key[k]["metrics"]["macro_f1"] * 100 if k in by_key else np.nan)
            ax.plot(ns, ys, marker=marker, linewidth=2, markersize=6, label=MODEL_DISPLAY[m])
            for x_val, y_val in zip(ns, ys):
                if not np.isnan(y_val):
                    ax.annotate(f"{y_val:.1f}", (x_val, y_val + 1.4), ha="center", fontsize=7.5)
        ax.set_title(title)
        ax.set_xlabel("Alignment Dictionary Size (N)")
        ax.set_xticks(ns)
        ax.set_xticklabels(["N=0\n(4-shot)", "N=5\n(CSAP)", "N=15\n(CSAP)"])
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_ylim(15, 95)
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[1].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.suptitle("CSAP Ablation Across Model Families: Standard vs. Spelling-Perturbed Roman Urdu", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_csap_ablation.png")
    plt.close()


def plot_confusion_matrices(by_key: dict) -> None:
    configs = [
        (("ruhsold_spelling", "llama3:8b", "english", True, 0), "Llama-3-8B\n4-Shot (N=0)"),
        (("ruhsold_spelling", "llama3:8b", "english", True, 15), "Llama-3-8B\nCSAP (N=15)"),
        (("ruhsold_spelling", "qwen3.5:4b", "english", True, 0), "Qwen-3.5-4B\n4-Shot (N=0)"),
    ]
    present = [(by_key[k]["metrics"]["confusion_matrix"], title) for k, title in configs if k in by_key]
    if not present:
        return
    fig, axes = plt.subplots(1, len(present), figsize=(3.4 * len(present), 3.3), dpi=300)
    if len(present) == 1:
        axes = [axes]
    for ax, (cm, title) in zip(axes, present):
        arr = np.array(cm)
        ax.imshow(arr, cmap="Blues", vmin=0, vmax=150)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Abusive", "Not\nabusive"], fontsize=8.5)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Abusive", "Not\nabusive"], fontsize=8.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Gold")
        ax.set_title(title, fontsize=9.5)
        for i in range(2):
            for j in range(2):
                val = arr[i, j]
                ax.text(j, i, str(val), ha="center", va="center", color="white" if val > 75 else "black", fontsize=11, fontweight="bold")
    fig.suptitle("Confusion Matrices on RUHSOLD++ Spelling-Variation Stress Test (N=300)", fontsize=10.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_confusion_matrices.png")
    plt.close()


def plot_cross_dataset(by_key: dict, classical: dict) -> None:
    datasets = [
        ("ruhsold_coarse", "RUHSOLD\nCoarse", "svm_ruhsold_coarse_n300"),
        ("ruhsold_spelling", "RUHSOLD++\nSpelling Stress", "svm_ruhsold_spelling_n300"),
        ("rutube", "RUTUBE\n(YouTube)", "svm_crossdomain_ruhsold_to_rutube_n300"),
        ("ruhsold_fine", "RUHSOLD\nFine (5-class)", "svm_ruhsold_fine_n250"),
    ]
    series = [
        ("TF-IDF + SVM", [classical.get(c_key, {}).get("macro_f1", 0) * 100 for _, _, c_key in datasets]),
        ("Llama-3-8B (K-shot)", [by_key.get((ds, "llama3:8b", "english", True, 0), {}).get("metrics", {}).get("macro_f1", 0) * 100 for ds, _, _ in datasets]),
        ("Qwen-2-7B (K-shot)", [by_key.get((ds, "qwen2:7b", "english", True, 0), {}).get("metrics", {}).get("macro_f1", 0) * 100 for ds, _, _ in datasets]),
    ]
    x = np.arange(len(datasets))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.8, 4.2), dpi=300)
    colors = ["#55A868", "#4C72B0", "#C44E52"]
    for idx, ((name, vals), col) in enumerate(zip(series, colors)):
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=name, color=col)
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + 1.0), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in datasets])
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Cross-Dataset Generalization: Supervised SVM vs. Prompted Open-Weight LLMs")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_cross_dataset.png")
    plt.close()


def run_error_analysis(by_key: dict) -> None:
    # Find best CSAP configuration on ruhsold_spelling or ruhsold_coarse
    csap_runs = [
        r for k, r in by_key.items()
        if k[0] in {"ruhsold_spelling", "ruhsold_coarse"} and k[4] > 0
    ]
    if not csap_runs:
        return
    best = max(csap_runs, key=lambda r: r["metrics"]["macro_f1"])
    run_id = best["run_id"]
    pred_path = RES_DIR / f"{run_id}.jsonl"
    if not pred_path.exists():
        return
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    errors = [r for r in rows if r.get("pred") != r.get("gold")]

    # Heuristic error taxonomy tagging for up to 50 errors
    en_words = {"you", "the", "and", "is", "are", "this", "that", "for", "with", "not", "fuck", "shit", "bitch", "hate", "lol", "bro"}
    abbrev_pat = re.compile(r"\b(nhi|nai|nae|kr|kch|mjhy|ap|tm|yr|bht|bt|q|ku|hy|hn|bc|mc|plz|u|ur|r)\b", re.I)
    elong_pat = re.compile(r"(.)\1{2,}")

    tagged = []
    counts = Counter()
    for err in errors[:50]:
        txt = err["text"]
        tokens = set(re.findall(r"[a-zA-Z]+", txt.lower()))
        if err.get("pred") is None:
            cat = "Prompt-following / parse failure"
        elif elong_pat.search(txt) or "_" in txt or abbrev_pat.search(txt):
            cat = "Spelling-variation / transliteration noise"
        elif len(tokens & en_words) >= 2:
            cat = "English code-switching / slang confusion"
        elif err["gold"] == 1 and err["pred"] == 0:
            cat = "Over-flagging benign / sarcasm / pragmatics"
        else:
            cat = "Implicit abuse / cultural idiom / label ambiguity"
        counts[cat] += 1
        tagged.append(
            {
                "idx": err["idx"],
                "gold": "Abusive" if err["gold"] == 0 else "Not abusive",
                "pred": "Unknown" if err["pred"] is None else ("Abusive" if err["pred"] == 0 else "Not abusive"),
                "raw_response": err.get("raw", ""),
                "category": cat,
                "text": txt,
            }
        )

    csv_path = RES_DIR / "error_analysis_50.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["idx", "gold", "pred", "raw_response", "category", "text"])
        writer.writeheader()
        writer.writerows(tagged)

    summary = {
        "analyzed_run_id": run_id,
        "total_errors_in_run": len(errors),
        "reviewed_count": len(tagged),
        "false_positives_normal_as_abusive": sum(1 for e in errors if e["gold"] == 1 and e["pred"] == 0),
        "false_negatives_abusive_as_normal": sum(1 for e in errors if e["gold"] == 0 and e["pred"] == 1),
        "unparsed_unknown": sum(1 for e in errors if e["pred"] is None),
        "taxonomy_counts": dict(counts),
    }
    (RES_DIR / "error_analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Error analysis summary:", json.dumps(summary, indent=2))


def main() -> None:
    by_key, classical = load_all()
    plot_repro_comparison(by_key)
    plot_prompt_lang_comparison(by_key)
    plot_csap_ablation(by_key)
    plot_cross_dataset(by_key, classical)
    plot_confusion_matrices(by_key)
    run_error_analysis(by_key)
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()

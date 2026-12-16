"""Evaluate classical TF-IDF (char 2-5) + LinearSVC baselines across all project datasets:
- RUHSOLD Coarse-Grained (full 2,003 test split + exact N=300 LLM eval subset)
- RUHSOLD Fine-Grained (5-class, full 2,003 test split + exact N=250 LLM eval subset)
- RUHSOLD++ Spelling-Variation Stress Test (trained on clean RUHSOLD, tested on spelling-augmented test)
- RUTUBE (10,000 balanced sample, 80/20 split + cross-domain RUHSOLD->RUTUBE + exact N=300 LLM eval subset)
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.run_maab2026_suite import (  # noqa: E402
    DATA_RUHSOLD,
    load_dataset,
    stratified_sample,
)

OUT_PATH = ROOT / "results" / "classical_baselines.json"


def load_tsv(path: Path, valid_labels: set[str]) -> tuple[list[str], list[int]]:
    texts, labels = [], []
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
        for r in csv.reader(f, delimiter="\t"):
            if len(r) >= 2 and r[0].strip() and r[1].strip() in valid_labels:
                texts.append(r[0].strip())
                labels.append(int(r[1].strip()))
    return texts, labels


def make_svm() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True)),
            ("clf", LinearSVC(C=1.0, random_state=42)),
        ]
    )


def eval_preds(y_true: list[int], y_pred: list[int], labels: list[int]) -> dict:
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
    }


def main() -> None:
    results = {}

    # 1. RUHSOLD Coarse-Grained (Train on task_1_train, eval on full test, N=300 subset, Spelling-Stress, and cross-domain RUTUBE)
    x_tr1, y_tr1 = load_tsv(DATA_RUHSOLD / "task_1_train.tsv", {"0", "1"})
    svm1 = make_svm()
    svm1.fit(x_tr1, y_tr1)

    coarse_full = load_dataset("ruhsold_coarse")
    results["svm_ruhsold_coarse_full"] = eval_preds(
        [y for _, y in coarse_full], svm1.predict([x for x, _ in coarse_full]).tolist(), [0, 1]
    )
    coarse_300 = stratified_sample(coarse_full, 300, seed=42)
    results["svm_ruhsold_coarse_n300"] = eval_preds(
        [y for _, y in coarse_300], svm1.predict([x for x, _ in coarse_300]).tolist(), [0, 1]
    )

    spell_full = load_dataset("ruhsold_spelling")
    results["svm_ruhsold_spelling_full"] = eval_preds(
        [y for _, y in spell_full], svm1.predict([x for x, _ in spell_full]).tolist(), [0, 1]
    )
    spell_300 = stratified_sample(spell_full, 300, seed=42)
    results["svm_ruhsold_spelling_n300"] = eval_preds(
        [y for _, y in spell_300], svm1.predict([x for x, _ in spell_300]).tolist(), [0, 1]
    )

    # 2. RUHSOLD Fine-Grained (5-class)
    x_tr2, y_tr2 = load_tsv(DATA_RUHSOLD / "task_2_train.tsv", {"0", "1", "2", "3", "4"})
    svm2 = make_svm()
    svm2.fit(x_tr2, y_tr2)
    fine_full = load_dataset("ruhsold_fine")
    results["svm_ruhsold_fine_full"] = eval_preds(
        [y for _, y in fine_full], svm2.predict([x for x, _ in fine_full]).tolist(), [0, 1, 2, 3, 4]
    )
    fine_250 = stratified_sample(fine_full, 250, seed=42)
    results["svm_ruhsold_fine_n250"] = eval_preds(
        [y for _, y in fine_250], svm2.predict([x for x, _ in fine_250]).tolist(), [0, 1, 2, 3, 4]
    )

    # 3. RUTUBE: cross-domain (RUHSOLD-trained SVM -> RUTUBE N=300) AND in-domain (8,000 train -> 2,000 test)
    rutube_all = load_dataset("rutube")
    rutube_300 = stratified_sample(rutube_all, 300, seed=42)
    results["svm_crossdomain_ruhsold_to_rutube_n300"] = eval_preds(
        [y for _, y in rutube_300], svm1.predict([x for x, _ in rutube_300]).tolist(), [0, 1]
    )

    rutube_10k = stratified_sample(rutube_all, 10000, seed=123)
    rng = random.Random(123)
    rng.shuffle(rutube_10k)
    rutube_tr, rutube_te = rutube_10k[:8000], rutube_10k[8000:]
    svm_rt = make_svm()
    svm_rt.fit([x for x, _ in rutube_tr], [y for _, y in rutube_tr])
    results["svm_rutube_indomain_2k"] = eval_preds(
        [y for _, y in rutube_te], svm_rt.predict([x for x, _ in rutube_te]).tolist(), [0, 1]
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for k, v in results.items():
        print(f"{k:42s} | n={v['n']:5d} | Acc={v['accuracy']*100:6.2f}% | Macro-F1={v['macro_f1']*100:6.2f}%")


if __name__ == "__main__":
    main()

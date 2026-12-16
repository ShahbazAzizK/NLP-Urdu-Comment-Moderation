"""Resumable evaluation runner for Maab et al. (EACL 2026) reproduction + CSAP extension.

Supports:
- Datasets: ruhsold_coarse, ruhsold_fine, ruhsold_spelling, rutube
- Models: any local Ollama model (e.g., llama3.2:3b, llama3:8b, qwen2:7b)
- Prompt languages: english, roman_urdu, urdu
- Settings: zero-shot, few-shot (Table 10), and CSAP (N=5, N=15)
- Scoring: Maab et al. strict scoring (unparseable -> incorrect) + parse coverage & latency
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.maab2026_prompts import (  # noqa: E402
    DatasetName,
    PromptLang,
    RUHSOLD_COARSE_FEW_SHOT,
    RUHSOLD_FINE_FEW_SHOT,
    RUTUBE_FEW_SHOT,
    build_prompt,
    parse_prediction,
)

DATA_RUHSOLD = ROOT / "data" / "2020paper" / "roman_urdu_hate_speech-main"
DATA_SPELLING = (
    ROOT
    / "data"
    / "2020paper"
    / "impact-of-augmentation-ruhsoldplusplus-main"
    / "Random Spelling Augmentation Data"
    / "test.csv"
)
DATA_RUTUBE = ROOT / "data" / "raw" / "rutube.csv"
OUT_DIR = ROOT / "results" / "maab2026"

DEMO_TEXTS = {
    t.strip().casefold()
    for t, _ in (RUHSOLD_COARSE_FEW_SHOT + RUHSOLD_FINE_FEW_SHOT + RUTUBE_FEW_SHOT)
}


def row_hash(text: str, label: int) -> str:
    return hashlib.sha256(f"{text}\t{label}".encode("utf-8")).hexdigest()[:16]


def load_dataset(dataset: DatasetName) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    if dataset == "ruhsold_coarse":
        path = DATA_RUHSOLD / "task_1_test.tsv"
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            for r in csv.reader(f, delimiter="\t"):
                if len(r) >= 2 and r[0].strip() and r[1].strip() in {"0", "1"}:
                    rows.append((r[0].strip(), int(r[1].strip())))
    elif dataset == "ruhsold_fine":
        path = DATA_RUHSOLD / "task_2_test.tsv"
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            for r in csv.reader(f, delimiter="\t"):
                if len(r) >= 2 and r[0].strip() and r[1].strip() in {"0", "1", "2", "3", "4"}:
                    rows.append((r[0].strip(), int(r[1].strip())))
    elif dataset == "ruhsold_spelling":
        with DATA_SPELLING.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                text = (r.get("text") or "").strip()
                lab = (r.get("label") or "").strip()
                if text and lab in {"0", "1"}:
                    rows.append((text, int(lab)))
    elif dataset == "rutube":
        if not DATA_RUTUBE.exists():
            raise FileNotFoundError(f"RUTUBE file not found at {DATA_RUTUBE}")
        with DATA_RUTUBE.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            # Inspect columns dynamically (typically text, label or comment, label)
            # In shaheerakr/roman-urdu-abusive-comment-detector dataset.csv:
            # Usually 2 columns: comment, label (1=abusive or 0=abusive - verify below)
            for r in reader:
                if len(r) < 2:
                    continue
                text = r[0].strip()
                raw_lab = r[1].strip().lower()
                if not text:
                    continue
                # Normalize RUTUBE labels to match RUHSOLD: 0 = Abusive, 1 = Not abusive
                if raw_lab in {"1", "abusive", "offensive", "yes", "true"}:
                    # Note: in Akhter/shaheerakr dataset.csv, 1 = Abusive, 0 = Non-abusive
                    rows.append((text, 0))
                elif raw_lab in {"0", "not abusive", "non-abusive", "normal", "no", "false"}:
                    rows.append((text, 1))
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Filter out any exact matches to Table 10 demonstrations to prevent leakage
    rows = [r for r in rows if r[0].casefold() not in DEMO_TEXTS]
    return rows


def stratified_sample(
    rows: list[tuple[str, int]], n: int, seed: int = 42
) -> list[tuple[str, int]]:
    if n <= 0 or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    by_label: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for r in rows:
        by_label[r[1]].append(r)
    labels = sorted(by_label.keys())
    for lab in labels:
        rng.shuffle(by_label[lab])

    # Balanced sampling for binary tasks; proportional (min 20/class) for 5-class fine-grained
    chosen: list[tuple[str, int]] = []
    if len(labels) == 2:
        per_class = n // 2
        rem = n - per_class * 2
        for i, lab in enumerate(labels):
            take = per_class + (1 if i < rem else 0)
            chosen.extend(by_label[lab][:take])
    else:
        total = len(rows)
        alloc: dict[int, int] = {}
        for lab in labels:
            alloc[lab] = max(15, round(n * len(by_label[lab]) / total))
        # Trim or pad to exact n
        while sum(alloc.values()) > n:
            largest = max(labels, key=lambda l: alloc[l])
            alloc[largest] -= 1
        while sum(alloc.values()) < n:
            largest = max(labels, key=lambda l: len(by_label[l]) - alloc[l])
            alloc[largest] += 1
        for lab in labels:
            chosen.extend(by_label[lab][: alloc[lab]])
    rng.shuffle(chosen)
    return chosen


def compute_metrics(
    records: list[dict[str, Any]], *, task: str
) -> dict[str, Any]:
    labels = [0, 1] if task == "coarse" else [0, 1, 2, 3, 4]
    target_names = (
        ["Abusive", "Not abusive"]
        if task == "coarse"
        else ["Abusive", "Not abusive", "Religious hate", "Sexual hate", "Profane"]
    )
    n_total = len(records)
    if n_total == 0:
        return {"n_total": 0}

    y_true = [r["gold"] for r in records]
    # Strict Maab et al. scoring: unparseable -> sentinel -1 (always incorrect)
    y_pred_strict = [r["pred"] if r["pred"] is not None else -1 for r in records]

    valid_records = [r for r in records if r["pred"] is not None]
    n_valid = len(valid_records)
    n_unknown = n_total - n_valid

    strict_acc = accuracy_score(y_true, y_pred_strict)
    # Macro-F1 over the true class labels (standard sklearn behavior when -1 appears in y_pred)
    strict_macro_f1 = f1_score(y_true, y_pred_strict, labels=labels, average="macro", zero_division=0)
    strict_macro_p = precision_score(y_true, y_pred_strict, labels=labels, average="macro", zero_division=0)
    strict_macro_r = recall_score(y_true, y_pred_strict, labels=labels, average="macro", zero_division=0)

    rep = classification_report(
        y_true,
        y_pred_strict,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred_strict, labels=labels).tolist()

    parsed_acc = (
        accuracy_score([r["gold"] for r in valid_records], [r["pred"] for r in valid_records])
        if n_valid > 0
        else 0.0
    )
    parsed_macro_f1 = (
        f1_score(
            [r["gold"] for r in valid_records],
            [r["pred"] for r in valid_records],
            labels=labels,
            average="macro",
            zero_division=0,
        )
        if n_valid > 0
        else 0.0
    )

    latencies = [r["latency_s"] for r in records if "latency_s" in r]
    prompt_chars = [r["prompt_chars"] for r in records if "prompt_chars" in r]

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_unknown": n_unknown,
        "coverage": n_valid / n_total,
        "accuracy": strict_acc,
        "macro_f1": strict_macro_f1,
        "macro_precision": strict_macro_p,
        "macro_recall": strict_macro_r,
        "parsed_only_accuracy": parsed_acc,
        "parsed_only_macro_f1": parsed_macro_f1,
        "confusion_matrix": cm,
        "class_report": rep,
        "mean_latency_s": sum(latencies) / len(latencies) if latencies else 0.0,
        "total_latency_s": sum(latencies),
        "mean_prompt_chars": sum(prompt_chars) / len(prompt_chars) if prompt_chars else 0.0,
    }


def run_condition(
    *,
    model: str,
    dataset: DatasetName,
    lang: PromptLang,
    few_shot: bool,
    csap_n: int,
    n_samples: int,
    seed: int = 42,
    host: str = "http://127.0.0.1:11434",
    session: requests.Session | None = None,
) -> dict[str, Any]:
    task = "fine" if dataset == "ruhsold_fine" else "coarse"
    rows = load_dataset(dataset)
    sample = stratified_sample(rows, n_samples, seed=seed)

    shot_tag = "kshot" if few_shot else "0shot"
    csap_tag = f"_csap{csap_n}" if csap_n > 0 else ""
    safe_model = model.replace(":", "_").replace("/", "_")
    run_id = f"{dataset}__{safe_model}__{lang}__{shot_tag}{csap_tag}__n{len(sample)}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = OUT_DIR / f"{run_id}.jsonl"

    existing: dict[str, dict[str, Any]] = {}
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if "error" not in rec:
                    existing[rec["hash"]] = rec
            except Exception:
                pass

    client = session or requests.Session()
    url = host.rstrip("/") + "/api/chat"
    strict_sys = model.startswith("llama3")

    to_run = [(i, text, gold, row_hash(text, gold)) for i, (text, gold) in enumerate(sample)]
    done = sum(1 for _, _, _, h in to_run if h in existing)
    print(f"[{run_id}] Starting ({done}/{len(to_run)} cached)...", flush=True)

    t0 = time.perf_counter()
    with pred_path.open("a", encoding="utf-8") as f:
        for idx, text, gold, h in to_run:
            if h in existing:
                continue
            chat = build_prompt(
                text,
                dataset=dataset,
                lang=lang,
                few_shot=few_shot,
                csap_n=csap_n,
                strict_research_system=strict_sys,
            )
            payload: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": chat.system},
                    {"role": "user", "content": chat.user},
                ],
                "stream": False,
                "keep_alive": "30m",
                "options": {
                    "temperature": 0,
                    "num_predict": 20,
                },
            }
            if "qwen3" in model.lower():
                payload["think"] = False
            req_start = time.perf_counter()
            rec: dict[str, Any] = {
                "hash": h,
                "idx": idx,
                "text": text,
                "gold": gold,
                "model": model,
                "dataset": dataset,
                "lang": lang,
                "few_shot": few_shot,
                "csap_n": csap_n,
                "prompt_chars": len(chat.system) + len(chat.user),
            }
            try:
                resp = client.post(url, json=payload, timeout=120)
                resp.raise_for_status()
                raw = resp.json()["message"]["content"]
                rec["raw"] = raw
                rec["pred"] = parse_prediction(raw, task=task, lang=lang)
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                rec["pred"] = None
            rec["latency_s"] = round(time.perf_counter() - req_start, 4)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            existing[h] = rec
            done += 1
            if done % 50 == 0 or done == len(to_run):
                elapsed = time.perf_counter() - t0
                rate = done / max(elapsed, 1e-6)
                print(
                    f"  [{run_id}] {done}/{len(to_run)} ({elapsed:.1f}s elapsed)",
                    flush=True,
                )

    ordered = [existing[h] for _, _, _, h in to_run if h in existing]
    metrics = compute_metrics(ordered, task=task)
    summary = {
        "run_id": run_id,
        "model": model,
        "dataset": dataset,
        "task": task,
        "lang": lang,
        "few_shot": few_shot,
        "csap_n": csap_n,
        "seed": seed,
        "metrics": metrics,
    }
    summary_path = OUT_DIR / f"{run_id}__summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[{run_id}] DONE | Acc={metrics['accuracy']*100:.2f}% | "
        f"Macro-F1={metrics['macro_f1']*100:.2f}% | "
        f"Cov={metrics['coverage']*100:.1f}% | "
        f"Lat={metrics['mean_latency_s']:.3f}s",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["single", "coarse_repro", "fine_repro", "rutube_repro", "csap_ablation", "all"], default="single")
    ap.add_argument("--model", default="llama3.2:3b")
    ap.add_argument("--dataset", default="ruhsold_coarse")
    ap.add_argument("--lang", default="english")
    ap.add_argument("--few-shot", action="store_true")
    ap.add_argument("--csap-n", type=int, default=0)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", nargs="+", default=["llama3.2:3b", "llama3:8b", "qwen2:7b"])
    args = ap.parse_args()

    session = requests.Session()
    results: list[dict[str, Any]] = []

    if args.suite == "single":
        results.append(
            run_condition(
                model=args.model,
                dataset=args.dataset,
                lang=args.lang,
                few_shot=args.few_shot,
                csap_n=args.csap_n,
                n_samples=args.n,
                seed=args.seed,
                session=session,
            )
        )
    else:
        suites = (
            ["coarse_repro", "fine_repro", "rutube_repro", "csap_ablation"]
            if args.suite == "all"
            else [args.suite]
        )
        for s in suites:
            if s == "coarse_repro":
                for m in args.models:
                    for lang in ("english", "roman_urdu", "urdu"):
                        for fs in (False, True):
                            results.append(
                                run_condition(
                                    model=m,
                                    dataset="ruhsold_coarse",
                                    lang=lang,
                                    few_shot=fs,
                                    csap_n=0,
                                    n_samples=args.n,
                                    seed=args.seed,
                                    session=session,
                                )
                            )
            elif s == "fine_repro":
                fine_models = [m for m in args.models if "3b" not in m]
                for m in fine_models:
                    for fs in (False, True):
                        results.append(
                            run_condition(
                                model=m,
                                dataset="ruhsold_fine",
                                lang="english",
                                few_shot=fs,
                                csap_n=0,
                                n_samples=min(args.n, 250),
                                seed=args.seed,
                                session=session,
                            )
                        )
            elif s == "rutube_repro":
                for m in args.models:
                    for fs in (False, True):
                        results.append(
                            run_condition(
                                model=m,
                                dataset="rutube",
                                lang="english",
                                few_shot=fs,
                                csap_n=0,
                                n_samples=args.n,
                                seed=args.seed,
                                session=session,
                            )
                        )
            elif s == "csap_ablation":
                for m in args.models:
                    # Standard RUHSOLD: N=0 (already cached if coarse_repro ran), N=5, N=15
                    for n_align in (0, 5, 15):
                        results.append(
                            run_condition(
                                model=m,
                                dataset="ruhsold_coarse",
                                lang="english",
                                few_shot=True,
                                csap_n=n_align,
                                n_samples=args.n,
                                seed=args.seed,
                                session=session,
                            )
                        )
                    # Spelling-Variation Stress Test (RUHSOLD++ Random Spelling Augmentation):
                    # 0-shot, 4-shot (N=0), CSAP N=5, CSAP N=15
                    results.append(
                        run_condition(
                            model=m,
                            dataset="ruhsold_spelling",
                            lang="english",
                            few_shot=False,
                            csap_n=0,
                            n_samples=args.n,
                            seed=args.seed,
                            session=session,
                        )
                    )
                    for n_align in (0, 5, 15):
                        results.append(
                            run_condition(
                                model=m,
                                dataset="ruhsold_spelling",
                                lang="english",
                                few_shot=True,
                                csap_n=n_align,
                                n_samples=args.n,
                                seed=args.seed,
                                session=session,
                            )
                        )

    # Save master index of all summaries in OUT_DIR
    all_summaries = []
    for p in sorted(OUT_DIR.glob("*__summary.json")):
        all_summaries.append(json.loads(p.read_text(encoding="utf-8")))
    (OUT_DIR / "master_summary.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

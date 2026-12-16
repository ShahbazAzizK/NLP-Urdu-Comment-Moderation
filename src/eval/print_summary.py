"""Print a clean tabular summary of all completed Maab et al. (2026) + CSAP runs."""
import json
from pathlib import Path

p = Path("results/maab2026/master_summary.json")
data = json.loads(p.read_text(encoding="utf-8"))
print(f"{'RUN ID':62s} | {'ACC':>6s} | {'MAC-F1':>6s} | {'PARSED-F1':>9s} | {'COV':>6s} | {'LAT':>6s} | {'CHARS':>5s}")
print("-" * 118)
for r in data:
    m = r["metrics"]
    print(
        f"{r['run_id']:62s} | {m['accuracy']*100:5.2f}% | {m['macro_f1']*100:5.2f}% | "
        f"{m['parsed_only_macro_f1']*100:8.2f}% | {m['coverage']*100:5.1f}% | "
        f"{m['mean_latency_s']:5.3f}s | {int(m['mean_prompt_chars']):5d}"
    )

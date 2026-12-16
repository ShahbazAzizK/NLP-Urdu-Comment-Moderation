# Re-Implementation of Prompt-Driven Offensive Urdu Detection (Maab et al., EACL 2026) & Cross-Script Alignment Prompting (CSAP)

**Course:** CS 5316 — NLP Theory and Applications (Category 2: Re-Implementation with a Novel Extension)  
**Team (Group 18):** Muhammad Shahbaz Aziz Khan (27100049), Mehreen Iqbal (27100044), Syed Ramiz Abbas (27100440), Tahyat Saeed (28100112)  
**Anchor Paper:** I. Maab, U. Haider, and J. Yamagishi, *"Prompt-driven Detection of Offensive Urdu Language using Large Language Models,"* EACL 2026, pp. 4302–4327 ([Papers/2026.eacl-long.201.pdf](Papers/2026.eacl-long.201.pdf)).

## Project Overview
1. **Faithful Paper Re-Implementation (`src/models/maab2026_prompts.py`, `src/eval/run_maab2026_suite.py`):**
   - Exact **Table 7** zero-shot prompts across **English, Roman Urdu, and Urdu** (coarse-grained & fine-grained).
   - Exact **Table 10** curated few-shot demonstrations (4-shot coarse RUHSOLD, 5-shot fine RUHSOLD, 4-shot RUTUBE).
   - Exact **Table 9** regex answer-cleansing parser + **Appendix B** refusal-mitigation guard.
   - Evaluated locally via GPU-accelerated Ollama (RTX 5060 8 GB, 4-bit quantized, `temperature=0`) on three of the paper's exact open-weight models (`llama3.2:3b`, `llama3:8b`, `qwen2:7b`) plus `qwen3.5:4b`.
2. **Classical Supervised Lower Bound (`src/eval/run_classical_baselines.py`):**
   - Character TF-IDF (n-grams 2–5) + LinearSVC (`C=1.0`) evaluated across RUHSOLD Coarse, RUHSOLD Fine (5-class), RUHSOLD++ Spelling-Variation Stress Test, and RUTUBE (both cross-domain and in-domain).
3. **Novel Extension — Cross-Script Alignment Prompting (CSAP):**
   - Augments Maab et al.'s 4-shot English prompt with a curated Roman Urdu→Urdu script lexical alignment glossary (`N ∈ {0, 5, 15}`) as interpretive evidence.
   - Tested on both standard RUHSOLD and the **RUHSOLD++ Random Spelling Augmentation** stress test (`N=300` stratified each).

## Repository Structure
- `src/models/maab2026_prompts.py` — Exact Table 7/9/10 prompts, answer cleansing, and CSAP builder.
- `src/eval/run_maab2026_suite.py` — Resumable JSONL evaluation runner for all datasets, models, and CSAP ablations.
- `src/eval/run_classical_baselines.py` — Classical TF-IDF + LinearSVC baselines across all 4 datasets.
- `src/eval/analyze_and_plot.py` — Publication-quality IEEE figures (`results/maab2026/figures/`) and 50-example error analysis (`results/maab2026/error_analysis_50.csv`).
- `src/eval/print_summary.py` — Prints the full 53-run summary table.
- `results/maab2026/` — Per-example JSONL predictions, per-run JSON summaries, `master_summary.json`, figures, and error analysis.
- `final_report.tex` — Complete Overleaf-ready IEEE conference final report.
- `Viva_Prep_Final_Group18.md` — Presentation script, result tables, and viva Q&A.

## How to Reproduce
```powershell
# 1. Run classical TF-IDF + LinearSVC baselines across all 4 datasets
.\.venv\Scripts\python.exe src/eval/run_classical_baselines.py

# 2. Pull models in Ollama and run the full Maab et al. (2026) + CSAP suite
ollama pull llama3.2:3b
ollama pull llama3:8b
ollama pull qwen2:7b
.\.venv\Scripts\python.exe src/eval/run_maab2026_suite.py --suite all --models llama3.2:3b llama3:8b qwen2:7b --n 300
.\.venv\Scripts\python.exe src/eval/run_maab2026_suite.py --suite csap_ablation --models qwen3.5:4b --n 300

# 3. Print summary table and generate all IEEE plots + 50-example error analysis
.\.venv\Scripts\python.exe src/eval/print_summary.py
.\.venv\Scripts\python.exe src/eval/analyze_and_plot.py
```

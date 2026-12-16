# Final Viva & Presentation Prep — Group 18 (CS 5316: NLP Theory and Applications)

**Project Title:** Re-Implementation of Prompt-Driven Offensive Urdu Detection (Maab et al., EACL 2026) and Cross-Script Alignment Prompting (CSAP)  
**Category:** Category 2 — Re-Implementation with a Novel Extension  
**Anchor Paper:** I. Maab, U. Haider, and J. Yamagishi, *"Prompt-driven Detection of Offensive Urdu Language using Large Language Models,"* EACL 2026, pp. 4302–4327.  
**Team (Group 18):** Muhammad Shahbaz Aziz Khan (27100049), Mehreen Iqbal (27100044), Syed Ramiz Abbas (27100440), Tahyat Saeed (28100112)

---

## 1. 60-Second Elevator Pitch (How to Open Your Presentation)
> "We faithfully re-implemented Maab et al. (EACL 2026) on prompt-driven offensive language detection in Roman Urdu and Urdu, reproducing their exact **Table 7** zero-shot prompts (English, Roman Urdu, Urdu), **Table 10** curated 4-shot/5-shot demonstrations, and **Table 9** regex answer cleansing across three of the paper's exact open-weight LLMs (`Llama-3.2-3B`, `Llama-3-8B`, `Qwen-2-7B`) plus `Qwen-3.5-4B` on four benchmarks: **RUHSOLD Coarse**, **RUHSOLD Fine (5-class)**, **RUTUBE** (YouTube Roman Urdu), and **RUHSOLD++ Spelling-Variation Stress Test**, alongside a supervised **character TF-IDF + LinearSVC** classical lower bound.
>
> Building directly on top of the paper's 4-shot prompt, we proposed and tested **Cross-Script Alignment Prompting (CSAP)** — injecting a curated Roman Urdu→Urdu lexical glossary (`N = 0, 5, 15`) as interpretive evidence. Our ablation reveals a sharp **model-family divergence**: CSAP (`N=15`) improves **Llama-3** models by **+4.3 to +13.5 Macro-F1** (both improving cross-script grounding on `Llama-3-8B` and suppressing safety refusals on `Llama-3.2-3B`), whereas stronger multilingual **Qwen** models (`Qwen-2-7B`, `Qwen-3.5-4B`) already internalize Roman Urdu and lose **2.7–4.0 Macro-F1** from Urdu-script tokenization overhead and prompt distraction."

---

## 2. Headline Results at a Glance

### A. Faithful Reproduction vs. Maab et al. (EACL 2026) — RUHSOLD Coarse (English Prompt, N=300 Stratified)
| Model | Setting | Paper Table 2 F1 | Our Repro Acc | Our Repro Macro-F1 | Parse Coverage | Mean Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + LinearSVC** *(Classical)* | Supervised | — | 91.33% *(89.42% full)* | **91.33%** *(89.35% full)* | 100.0% | <0.001s |
| **Llama-3.2-3B** | 0-shot | 64.08% | 49.00% | 52.26% *(60.42% parsed)* | 76.0% | 0.074s |
| **Llama-3.2-3B** | 4-shot | 67.12% | 17.33% | 23.59% *(44.62% parsed)* | 35.3% | 0.104s |
| **Llama-3-8B** | 0-shot | 65.30% | 69.33% | **67.57%** | 100.0% | 0.090s |
| **Llama-3-8B** | 4-shot | 69.82% | 60.33% | 54.04% | 100.0% | 0.072s |
| **Qwen-2-7B** | 0-shot | 73.21% | 66.33% | 65.92% | 100.0% | 0.200s |
| **Qwen-2-7B** | 4-shot | 75.77% | 74.00% | **73.97%** | 100.0% | 0.073s |
| **Qwen-3.5-4B** *(Modern small)* | 4-shot | — | 83.33% | **83.32%** | 100.0% | 0.286s |

### B. Cross-Dataset Generalization (English Prompts, Macro-F1)
| Model / Method | RUHSOLD Coarse (N=300) | RUHSOLD++ Spelling Stress (N=300) | RUTUBE YouTube (N=300) | RUHSOLD Fine 5-Class (N=250) |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + LinearSVC** | 91.33% | 92.66% | 84.88% *(cross-domain)* / 97.55% *(in-domain)* | 60.88% *(66.73% full)* |
| **Llama-3-8B (0-shot / K-shot)** | 67.57% / 54.04% | 67.87% / 53.00% | 73.51% / 71.70% | 25.09% / 40.38% |
| **Qwen-2-7B (0-shot / K-shot)** | 65.92% / 73.97% | 69.14% / 73.28% | 82.09% / **83.41%** | 27.43% / 37.86% |
| **Qwen-3.5-4B (K-shot)** | **83.32%** | **82.33%** | — | — |

### C. Novel Extension — CSAP Ablation (`N=0` vs `N=5` vs `N=15`, English 4-Shot Base)
| Model | Domain | N=0 (Paper 4-shot) | CSAP N=5 | CSAP N=15 | Delta (N=15 vs N=0) | Prompt Length (N=0 → N=15) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.2-3B** | RUHSOLD Coarse | 23.59% *(Cov 35.3%)* | 33.74% *(86.7%)* | **34.13%** *(88.7%)* | **+10.54%** | 753 → 1,381 chars |
| **Llama-3.2-3B** | Spelling Stress | 20.72% *(Cov 29.7%)* | 30.89% *(83.7%)* | **34.20%** *(86.3%)* | **+13.48%** | 754 → 1,382 chars |
| **Llama-3-8B** | RUHSOLD Coarse | 54.04% *(100%)* | 52.18% *(100%)* | **58.32%** *(100%)* | **+4.28%** | 753 → 1,381 chars |
| **Llama-3-8B** | Spelling Stress | 53.00% *(100%)* | 49.35% *(100%)* | **57.83%** *(100%)* | **+4.83%** | 754 → 1,382 chars |
| **Qwen-2-7B** | RUHSOLD Coarse | **73.97%** | 70.65% | 71.25% | -2.72% | 570 → 1,198 chars |
| **Qwen-2-7B** | Spelling Stress | **73.28%** | 71.64% | 70.56% | -2.72% | 571 → 1,199 chars |
| **Qwen-3.5-4B** | RUHSOLD Coarse | **83.32%** | 79.33% | 79.33% | -3.99% | 570 → 1,198 chars |
| **Qwen-3.5-4B** | Spelling Stress | **82.33%** | 79.00% | 79.00% | -3.33% | 571 → 1,199 chars |

---

## 3. Likely Viva Questions & Crisp Answers

1. **Q: Why didn't you run Llama-3-70B, Qwen-2-72B, or GPT-4 from the paper?**  
   **A:** Maab et al. used a multi-node V100/A100 supercomputer cluster (TSUBAME 4.0) and a paid OpenAI API. Our local hardware is a single RTX 5060 (8 GB VRAM). We faithfully ran three exact open-weight models from the paper (`Llama-3.2-3B`, `Llama-3-8B`, `Qwen-2-7B`) in 4-bit quantization via Ollama plus `Qwen-3.5-4B`, and explicitly documented every hardware/quantization deviation.

2. **Q: Why is your TF-IDF + SVM beating the 7B/8B LLMs on RUHSOLD?**  
   **A:** This actually *agrees* with Maab et al. (Table 2 & Table 3)! Supervised models trained on 7,209 in-domain tweets (`BERT+CNN` at 89.17% in the paper; our char TF-IDF SVM at 89.35% full / 91.33% N=300) memorize domain-specific Roman Urdu character n-grams. Prompted 7B–8B LLMs do **zero** training—yet `Qwen-2-7B` already hits **83.41%** on unseen YouTube comments (RUTUBE) with just 4 examples, matching our cross-domain SVM (84.88%) without needing 7,000 labeled tweets.

3. **Q: Why did `Llama-3.2-3B` score so low in 4-shot (23.59%)?**  
   **A:** Safety-refusal collapse! Even with Maab et al.'s Appendix B research-context system prompt, including explicit profane Roman Urdu demonstrations from Table 10 triggered `Llama-3.2-3B`'s safety filter on **64.7%** of test tweets (`I can't provide a label...`). Following Table 9 strict scoring, refusals are counted as `Unknown` (incorrect). Adding CSAP (`N=15`) reframed the prompt as lexical analysis, raising coverage from **35.3% → 88.7%**.

4. **Q: Why did CSAP help Llama-3 (+4.3 to +13.5 F1) but hurt Qwen (-2.7 to -4.0 F1)?**  
   **A:** Two complementary mechanisms:
   - **Llama-3** has weaker native Roman Urdu representation and stronger safety refusals; explicit Roman Urdu→Urdu lexical cues provide useful cross-script grounding (on 8B, +4.83 F1 on spelling-perturbed text) and linguistic framing (on 3B).
   - **Qwen-2 / Qwen-3.5** are heavily pre-trained on South Asian multilingual corpora and already interpret Roman Urdu well (`73.97%` and `83.32%`). Injecting a static 15-item Nastaliq Urdu glossary doubles prompt length (570 → 1,198 chars) and introduces Arabic/Urdu-script tokenization fragmentation—confirming Maab et al.'s Appendix C finding—without adding information Qwen doesn't already know.

5. **Q: What would you do next to make CSAP work on Qwen too?**  
   **A:** Replace the **static** glossary with **dynamic, input-conditioned alignment** (retrieving only the 3–5 Roman Urdu slang/variant terms that actually appear in the target tweet) and test Roman-to-English glosses instead of Nastaliq script to avoid Urdu tokenization overhead.

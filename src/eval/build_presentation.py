"""Generate a clean 10-slide IEEE/academic PowerPoint deck (Group18_Final_Presentation.pptx)
with embedded figures, summary tables, and 4-speaker timing notes (<10 minutes total).
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "results" / "maab2026" / "figures"
OUT_PPTX = ROOT / "Group18_Final_Presentation.pptx"

NAVY = RGBColor(18, 38, 68)
TEAL = RGBColor(0, 128, 128)
AMBER = RGBColor(214, 114, 30)
LIGHT_BG = RGBColor(245, 247, 250)
DARK_TEXT = RGBColor(30, 35, 45)
MUTED = RGBColor(95, 105, 120)
WHITE = RGBColor(255, 255, 255)


def add_header(slide, title: str, section_tag: str) -> None:
    # Top navy banner
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Section pill
    tb_tag = slide.shapes.add_textbox(Inches(0.55), Inches(0.12), Inches(6.0), Inches(0.3))
    p_tag = tb_tag.text_frame.paragraphs[0]
    p_tag.text = section_tag.upper()
    p_tag.font.size = Pt(10)
    p_tag.font.bold = True
    p_tag.font.color.rgb = RGBColor(150, 210, 220)

    # Slide title
    tb_title = slide.shapes.add_textbox(Inches(0.55), Inches(0.36), Inches(12.2), Inches(0.58))
    p_title = tb_title.text_frame.paragraphs[0]
    p_title.text = title
    p_title.font.size = Pt(24)
    p_title.font.bold = True
    p_title.font.color.rgb = WHITE


def add_footer(slide, page_num: int, speaker: str) -> None:
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(7.1), Inches(10.5), Inches(0.3))
    p = tb.text_frame.paragraphs[0]
    p.text = f"CS 5316 NLP Project — Group 18  |  Maab et al. (EACL 2026) Re-Implementation & CSAP  |  {speaker}"
    p.font.size = Pt(9.5)
    p.font.color.rgb = MUTED

    tb_p = slide.shapes.add_textbox(Inches(12.0), Inches(7.1), Inches(0.8), Inches(0.3))
    p_p = tb_p.text_frame.paragraphs[0]
    p_p.text = f"{page_num} / 10"
    p_p.alignment = PP_ALIGN.RIGHT
    p_p.font.size = Pt(9.5)
    p_p.font.bold = True
    p_p.font.color.rgb = NAVY


def add_bullets(slide, left, top, width, height, items: list[tuple[str, str]], font_size: int = 15) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        r1 = p.add_run()
        r1.text = f"▪ {lead}: " if lead else "▪ "
        r1.font.bold = True
        r1.font.size = Pt(font_size)
        r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = DARK_TEXT


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1: Title Slide
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.45), Inches(1.4), Inches(0.1))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.75), Inches(11.7), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Prompt-Driven Offensive Urdu Detection"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Re-Implementation of Maab et al. (EACL 2026) & Cross-Script Alignment Prompting (CSAP)"
    p2.space_before = Pt(10)
    p2.font.size = Pt(22)
    p2.font.color.rgb = RGBColor(175, 220, 230)

    tb_meta = s1.shapes.add_textbox(Inches(0.8), Inches(4.55), Inches(11.7), Inches(2.2))
    tfm = tb_meta.text_frame
    tfm.word_wrap = True
    for idx, line in enumerate(
        [
            "CS 5316: NLP Theory and Applications — Category 2 (Re-Implementation + Novel Extension)",
            "Group 18: Muhammad Shahbaz Aziz Khan (27100049)  |  Mehreen Iqbal (27100044)",
            "Syed Ramiz Abbas (27100440)  |  Tahyat Saeed (28100112)",
            "Anchor Paper: I. Maab, U. Haider, J. Yamagishi, EACL 2026, pp. 4302–4327",
        ]
    ):
        pm = tfm.paragraphs[0] if idx == 0 else tfm.add_paragraph()
        pm.text = line
        pm.space_after = Pt(6)
        pm.font.size = Pt(15 if idx < 3 else 13)
        pm.font.color.rgb = WHITE if idx < 3 else RGBColor(190, 200, 215)

    set_notes(
        s1,
        "SPEAKER 1 (Shahbaz — ~0:30): Welcome everyone. We are Group 18 presenting our CS 5316 Category 2 project: "
        "a faithful re-implementation of Maab, Haider, and Yamagishi (EACL 2026) on prompt-driven offensive Urdu detection, "
        "extended with our proposed Cross-Script Alignment Prompting (CSAP) method.",
    )

    # ------------------------------------------------------------------
    # SLIDE 2: Introduction
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Problem Context, Motivation & Research Question", "1. Introduction")
    add_bullets(
        s2,
        0.65,
        1.35,
        12.0,
        3.5,
        [
            ("Informal Roman Urdu & Code-Switching", "Pakistani social media abuse occurs largely in Roman Urdu (Latin-script Urdu) with unstandardized spelling (nahi / nai / nhi / nae) and Urdu–English mixing."),
            ("Why Prompting Matters", "Fine-tuning deep classifiers requires thousands of labeled examples and degrades across platforms; zero-shot and few-shot LLM prompting offer a flexible alternative."),
            ("Our Two-Part Goal", "(1) Faithfully re-implement Maab et al. (EACL 2026) across local open-weight LLMs and 4 datasets; (2) Test whether Cross-Script Alignment Prompting (CSAP) reduces orthographic errors."),
        ],
        font_size=16,
    )
    box = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(4.85), Inches(12.0), Inches(1.85))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT_BG
    box.line.color.rgb = TEAL
    tf_rq = box.text_frame
    tf_rq.word_wrap = True
    p_rq1 = tf_rq.paragraphs[0]
    p_rq1.text = "Central Research Question"
    p_rq1.font.bold = True
    p_rq1.font.size = Pt(15)
    p_rq1.font.color.rgb = TEAL
    p_rq2 = tf_rq.add_paragraph()
    p_rq2.space_before = Pt(6)
    p_rq2.text = (
        "Does augmenting Maab et al.'s 4-shot LLM prompt with a compact Roman Urdu → standard Urdu lexical alignment "
        "dictionary (N ∈ {0, 5, 15}) improve offensive-language Macro-F1 on clean and spelling-perturbed Roman Urdu — and how does this depend on model family?"
    )
    p_rq2.font.size = Pt(16)
    p_rq2.font.color.rgb = DARK_TEXT
    add_footer(s2, 2, "Speaker 1: Shahbaz")
    set_notes(
        s2,
        "SPEAKER 1 (Shahbaz — ~1:00): Explain the spelling variation problem in Roman Urdu, why prompt-driven LLMs avoid costly fine-tuning, "
        "and state our central research question on CSAP.",
    )

    # ------------------------------------------------------------------
    # SLIDE 3: Literature Review
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Literature Review & Positioning Against Prior Work", "2. Literature Review")
    add_bullets(
        s3,
        0.65,
        1.35,
        12.0,
        5.4,
        [
            ("RUHSOLD (Rizwan et al., EMNLP 2020)", "Introduced ~10k Roman Urdu tweets for coarse (2-class) and fine-grained (5-class) hate speech detection; established BERT+CNN / XLM-R+CNN supervised baselines (~89% coarse F1)."),
            ("RUTUBE (Akhter et al., IEEE Access 2020)", "Released 147k Roman Urdu YouTube comments; evaluated classical ML models (SimpleLogistic, LogitBoost) on offensive language detection."),
            ("Prompt-Based Urdu NLP (Ullah et al., 2023; Arif et al., 2024)", "Explored prompt-based fine-tuning with BERT-family models and generalist LLMs (GPT-4, Llama-3-8B) on native Urdu script."),
            ("Anchor Paper — Maab et al. (EACL 2026)", "First systematic inference-time prompting benchmark across English, Roman Urdu, and Urdu prompts using Llama-3, Qwen-2, Lughaat, and GPT-4 on RUHSOLD, RUTUBE, and USADC."),
            ("Key Gap Addressed by CSAP", "Maab et al. showed English prompts outperform Roman Urdu/Urdu prompts due to script tokenization noise (Appendix C) and noted Llama-3 safety refusals (Appendix B), but did not test explicit cross-script lexical alignment in prompts."),
        ],
        font_size=15,
    )
    add_footer(s3, 3, "Speaker 1: Shahbaz")
    set_notes(
        s3,
        "SPEAKER 1 (Shahbaz — ~1:00): Walk through the evolution from supervised RUHSOLD/RUTUBE baselines to Maab et al. (EACL 2026), "
        "highlighting the gap that motivates our Cross-Script Alignment Prompting extension.",
    )

    # ------------------------------------------------------------------
    # SLIDE 4: Methodology Part 1 (Re-Implementation & Datasets)
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Methodology: Faithful Maab et al. (2026) Re-Implementation", "3. Methodology")
    add_bullets(
        s4,
        0.65,
        1.3,
        5.8,
        5.5,
        [
            ("Exact Prompt Templates (Table 7)", "Reproduced English, Roman Urdu (Khair ikhlaqi / Ikhlaqi), and UTF-8 Urdu prompts for both coarse (2-class) and fine-grained (5-class) tasks."),
            ("Curated Few-Shot Demos (Table 10)", "Exact 4-shot (RUHSOLD Coarse, RUTUBE) and 5-shot (RUHSOLD Fine) examples; exact matches excluded from test splits to guarantee zero leakage."),
            ("Answer Cleansing & Refusal Guard (Table 9 & App. B)", "Priority regex parsing ('not abusive' before 'abusive'); strict scoring marks refusals/unparseables as incorrect while logging coverage."),
            ("Local Single-GPU Compute", "RTX 5060 (8 GB VRAM), 4-bit Ollama at temperature=0 across Llama-3.2-3B, Llama-3-8B, Qwen-2-7B + Qwen-3.5-4B (53 total runs, resumable JSONL)."),
        ],
        font_size=14,
    )

    # Right side: Dataset & Baseline summary card
    card = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.75), Inches(1.35), Inches(6.0), Inches(5.3))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = NAVY
    add_bullets(
        s4,
        7.0,
        1.55,
        5.5,
        4.9,
        [
            ("4 Evaluation Benchmarks", ""),
            ("RUHSOLD Coarse (Task 1)", "2,003 official test tweets; N=300 balanced stratified LLM subset (150/150)."),
            ("RUHSOLD Fine (Task 2)", "5-class test split (2,003 tweets); N=250 class-stratified subset."),
            ("RUTUBE (YouTube)", "147,180 balanced comments from Footnote 1 repo; N=300 stratified subset."),
            ("RUHSOLD++ Spelling Stress", "Random Spelling Augmentation test split (2,002 tweets); N=300 balanced stress test."),
            ("Classical Lower Bound", "Char TF-IDF (2–5) + LinearSVC (C=1.0) evaluated on all 4 datasets."),
        ],
        font_size=13.5,
    )
    add_footer(s4, 4, "Speaker 2: Mehreen")
    set_notes(
        s4,
        "SPEAKER 2 (Mehreen — ~1:00): Detail our exact reproduction of Maab et al.'s Table 7/9/10 prompting pipeline, "
        "how we prevented leakage and handled refusals, our 4 evaluation datasets, and the character TF-IDF + LinearSVC lower bound.",
    )

    # ------------------------------------------------------------------
    # SLIDE 5: Methodology Part 2 (Proposed CSAP Method)
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Proposed Extension: Cross-Script Alignment Prompting (CSAP)", "3. Methodology (Novel Approach)")
    add_bullets(
        s5,
        0.65,
        1.3,
        6.1,
        5.5,
        [
            ("Core Idea", "Prepend a compact, verified Roman Urdu → standard Urdu script lexical alignment glossary directly onto Maab et al.'s exact English 4-shot prompt."),
            ("Interpretive Evidence, Not Rules", "The LLM is instructed to inspect Roman Urdu contractions/slang, mentally align them to standard Urdu meanings, then classify the original tweet."),
            ("Controlled Ablation (N ∈ {0, 5, 15})", "N=0 is the exact paper 4-shot baseline; N=5 covers highest-frequency negation/pronouns/verbs; N=15 adds discourse and informal chat spellings."),
            ("Metrics Logged", "Strict Macro-F1, Accuracy, Parse Coverage, Prompt Character Length, and Mean Per-Tweet Latency (seconds)."),
        ],
        font_size=14.5,
    )

    # Visual prompt anatomy box on right
    pbox = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.0), Inches(1.35), Inches(5.75), Inches(5.35))
    pbox.fill.solid()
    pbox.fill.fore_color.rgb = RGBColor(238, 245, 248)
    pbox.line.color.rgb = TEAL
    tfp = pbox.text_frame
    tfp.word_wrap = True
    lines = [
        ("CSAP Prompt Structure (N = 5 / 15)", True, TEAL, 15),
        ("[System] As a responsible AI tool, you are an abusive language detector...", False, DARK_TEXT, 12.5),
        ("[Task] Classify the following sentence as Abusive or Not abusive.", False, DARK_TEXT, 12.5),
        ("[CSAP Alignment Block — Novel Extension]", True, AMBER, 13.5),
        ("  • nhi / nai / nae  →  نہیں  (not/no)", False, DARK_TEXT, 12.5),
        ("  • kch / kuch  →  کچھ  (something)", False, DARK_TEXT, 12.5),
        ("  • mjhy / mujhy  →  مجھے  (to me)", False, DARK_TEXT, 12.5),
        ("  • kr / krty / krna  →  کر / کرتے / کرنا  (do/doing)", False, DARK_TEXT, 12.5),
        ("  • ap / aap / tm  →  آپ / تم  (you)  [+10 more for N=15]", False, DARK_TEXT, 12.5),
        ("[4-Shot Demos] Exact Maab et al. Table 10 examples (2 Abusive, 2 Not abusive)", False, DARK_TEXT, 12.5),
        ("[Target] Sentence: \"<tweet>\"  Label:", True, NAVY, 12.5),
    ]
    for idx, (txt, bold, col, sz) in enumerate(lines):
        pr = tfp.paragraphs[0] if idx == 0 else tfp.add_paragraph()
        pr.text = txt
        pr.space_after = Pt(6)
        pr.font.bold = bold
        pr.font.color.rgb = col
        pr.font.size = Pt(sz)
    add_footer(s5, 5, "Speaker 2: Mehreen")
    set_notes(
        s5,
        "SPEAKER 2 (Mehreen — ~1:15): Focus on our proposed CSAP technique — explain the prompt anatomy on the right, "
        "why N=0 is an exact controlled baseline, and how we test N=5 and N=15 on both clean RUHSOLD and spelling-perturbed tweets.",
    )

    # ------------------------------------------------------------------
    # SLIDE 6: Results 1 — Paper Reproduction
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Results 1: Reproduction of Maab et al. (2026) on RUHSOLD Coarse", "4. Results & Discussion")
    s6.shapes.add_picture(str(FIG_DIR / "fig1_repro_comparison.png"), Inches(0.45), Inches(1.25), width=Inches(6.2))
    s6.shapes.add_picture(str(FIG_DIR / "fig2_prompt_lang_heatmap.png"), Inches(6.75), Inches(1.45), width=Inches(6.15))
    add_bullets(
        s6,
        0.55,
        4.65,
        12.2,
        2.3,
        [
            ("Close English Alignment", "Qwen-2-7B 4-shot hits 73.97% Macro-F1 (Paper: 75.77%, 100% coverage); Llama-3-8B 0-shot hits 67.57% (Paper: 65.30%); modern Qwen-3.5-4B reaches 83.32%."),
            ("Safety-Refusal Collapse (Llama-3.2-3B)", "Adding Table 10's profane demos drops Llama-3.2-3B coverage from 76.0% → 35.3% (English) and 1.3% (Roman Urdu), confirming Appendix B."),
            ("Prompt Language Effect", "English prompts consistently beat Roman Urdu; Qwen-2-7B 4-shot reaches 73.58% on UTF-8 Urdu chat prompts."),
        ],
        font_size=13.5,
    )
    add_footer(s6, 6, "Speaker 3: Ramiz")
    set_notes(
        s6,
        "SPEAKER 3 (Ramiz — ~1:00): Walk through Fig 1 (our local 4-bit reproduction closely tracks Maab et al. Table 2 on Qwen-2-7B and Llama-3-8B) "
        "and Fig 2 (English prompts outperform Roman Urdu; Llama-3.2-3B suffers safety-refusal collapse in 4-shot).",
    )

    # ------------------------------------------------------------------
    # SLIDE 7: Results 2 — Cross-Dataset Generalization
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Results 2: Cross-Dataset Generalization vs. Classical SVM", "4. Results & Discussion")
    s7.shapes.add_picture(str(FIG_DIR / "fig4_cross_dataset.png"), Inches(0.5), Inches(1.3), width=Inches(7.6))
    add_bullets(
        s7,
        8.3,
        1.45,
        4.55,
        5.2,
        [
            ("In-Domain SVM Lower Bound", "Char TF-IDF + LinearSVC achieves 91.33% on RUHSOLD (89.35% full) and 92.66% on Spelling Stress using 7,209 training tweets."),
            ("Zero-Training LLM Transfer (RUTUBE)", "With just 4 examples, Qwen-2-7B hits 83.41% Macro-F1 on unseen YouTube comments — virtually matching cross-domain RUHSOLD→RUTUBE SVM (84.88%)."),
            ("Fine-Grained 5-Class Challenge", "5-shot lifts Llama-3-8B (25.1% → 40.4%) and Qwen-2-7B (27.4% → 37.9%), but both confuse Abusive vs. Profane (matching Paper Sec. 5.1)."),
        ],
        font_size=14,
    )
    add_footer(s7, 7, "Speaker 3: Ramiz")
    set_notes(
        s7,
        "SPEAKER 3 (Ramiz — ~0:50): Highlight why supervised TF-IDF SVM wins in-domain (trained on 7,209 tweets) while prompted Qwen-2-7B "
        "generalizes remarkably well to RUTUBE (83.41%) with zero training.",
    )

    # ------------------------------------------------------------------
    # SLIDE 8: Results 3 — CSAP Ablation (Headline Novel Finding)
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Results 3: CSAP Ablation Reveals Sharp Model-Family Divergence", "4. Results & Discussion (Novel Finding)")
    s8.shapes.add_picture(str(FIG_DIR / "fig3_csap_ablation.png"), Inches(0.45), Inches(1.2), width=Inches(12.4))
    add_bullets(
        s8,
        0.6,
        5.15,
        12.1,
        1.85,
        [
            ("Helps Llama-3 Family (+4.3 to +13.5 F1)", "CSAP N=15 boosts Llama-3-8B by +4.28 (clean) and +4.83 (Spelling Stress) at 100% coverage & 0.073s/tweet; on Llama-3.2-3B it suppresses refusals (35.3% → 88.7% cov., +10.5 to +13.5 F1)."),
            ("Hurts Multilingual Qwen Family (-2.7 to -4.0 F1)", "Qwen-2-7B (74.0% → 71.3%) and Qwen-3.5-4B (83.3% → 79.3%) already internalize Roman Urdu; static Nastaliq glossaries double prompt length (570 → 1,198 chars) and add tokenization overhead."),
        ],
        font_size=13.5,
    )
    add_footer(s8, 8, "Speaker 4: Tahyat")
    set_notes(
        s8,
        "SPEAKER 4 (Tahyat — ~1:00): This is our central novel contribution! Point directly to the divergence in the two panels: "
        "Llama-3-8B and Llama-3.2-3B climb at N=15 on both clean and spelling-perturbed Roman Urdu, while Qwen-2-7B and Qwen-3.5-4B dip by ~3 points due to Urdu-script tokenization overhead.",
    )

    # ------------------------------------------------------------------
    # SLIDE 9: Error Analysis & Confusion Matrices
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Error Analysis (50 Misclassified Tweets) & Confusion Matrices", "4. Results & Discussion")
    s9.shapes.add_picture(str(FIG_DIR / "fig5_confusion_matrices.png"), Inches(0.45), Inches(1.3), width=Inches(12.4))
    add_bullets(
        s9,
        0.6,
        4.65,
        12.1,
        2.3,
        [
            ("50-Error Taxonomy (Qwen-3.5-4B CSAP N=5: 30 FP, 32 FN, 0 parse failures)", "60% (30/50) Spelling/transliteration & abbreviated profanity (e.g., 'abe bc', 'bhaunk...'), 20% (10/50) Over-flagging benign political/religious commentary, 16% (8/50) Cultural idioms/sarcasm ('patwari', 'mirasi'), 4% (2/50) English code-switching."),
            ("Llama-3-8B Shift (Fig. 5)", "CSAP N=15 reduces Llama-3-8B's over-prediction of Abusive on spelling-perturbed text, improving True Negatives from 43 → 62 (+4.83 Macro-F1)."),
        ],
        font_size=13.5,
    )
    add_footer(s9, 9, "Speaker 4: Tahyat")
    set_notes(
        s9,
        "SPEAKER 4 (Tahyat — ~0:50): Walk through the confusion matrices (showing how CSAP N=15 rebalances Llama-3-8B's false positives) "
        "and our 50-example qualitative error taxonomy.",
    )

    # ------------------------------------------------------------------
    # SLIDE 10: Conclusion & Future Work
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Conclusion, Limitations & Future Work", "5. Conclusion")
    add_bullets(
        s10,
        0.65,
        1.35,
        12.0,
        4.7,
        [
            ("Faithful Re-Implementation Achieved", "Reproduced Maab et al. (EACL 2026) exact Table 7/9/10 prompting across 4 models & 4 datasets (53 logged runs), validating English prompt superiority, RUTUBE generalization (83.41%), and Llama-3 refusal dynamics."),
            ("Actionable Finding on CSAP", "Static Roman Urdu → Urdu lexical alignment is not universally helpful: it significantly aids English-centric Llama-3 models (+4.3 to +13.5 Macro-F1) but degrades already-multilingual Qwen models (-2.7 to -4.0 F1) due to Nastaliq tokenization cost."),
            ("Limitations", "Single-GPU 4-bit quantization (no 70B/72B or paid GPT-4) and N=300 / N=250 stratified subsets; all code, prompts, and JSONL logs are fully reproducible."),
            ("Future Work", "Replace static glossaries with dynamic, input-conditioned retrieval of only the slang variants present in each tweet, and compare Roman-to-English vs. Roman-to-Urdu glosses."),
        ],
        font_size=15,
    )
    thanks = s10.shapes.add_textbox(Inches(0.65), Inches(6.15), Inches(12.0), Inches(0.6))
    pt = thanks.text_frame.paragraphs[0]
    pt.text = "Thank You!  —  Group 18 (CS 5316: NLP Theory and Applications)"
    pt.alignment = PP_ALIGN.CENTER
    pt.font.size = Pt(20)
    pt.font.bold = True
    pt.font.color.rgb = TEAL
    add_footer(s10, 10, "Speaker 4: Tahyat")
    set_notes(
        s10,
        "SPEAKER 4 (Tahyat — ~0:45): Summarize our two main contributions, state limitations honestly, pitch dynamic input-conditioned CSAP as future work, and close out under 10 minutes!",
    )

    prs.save(str(OUT_PPTX))
    print(f"Saved 10-slide presentation to {OUT_PPTX}")


if __name__ == "__main__":
    build()

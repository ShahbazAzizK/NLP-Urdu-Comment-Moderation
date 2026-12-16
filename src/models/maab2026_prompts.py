"""Exact prompt templates, few-shot demonstrations, answer cleansing, and CSAP extension
re-implementing Maab, Haider, and Yamagishi (EACL 2026):
'Prompt-driven Detection of Offensive Urdu Language using Large Language Models'.

References:
- Table 7 (p. 4319): Zero-shot prompt templates (English, Roman Urdu, Urdu; coarse & fine-grained)
- Table 9 (p. 4320): Answer cleansing pseudocode
- Table 10 (p. 4321): Curated few-shot demonstrations (RUHSOLD coarse/fine, RUTUBE)
- Appendix B (p. 4315): Strict research-context system prompt for fine-grained Llama-3-8B
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

PromptLang = Literal["english", "roman_urdu", "urdu"]
TaskType = Literal["coarse", "fine"]
DatasetName = Literal["ruhsold_coarse", "ruhsold_fine", "rutube", "ruhsold_spelling"]


@dataclass(frozen=True)
class ChatPrompt:
    system: str
    user: str


# ---------------------------------------------------------------------------
# Label mappings matching local RUHSOLD TSV definitions (label_definitions.txt)
# Coarse (Task 1): 0 = Abusive/Offensive, 1 = Normal (Not abusive)
# Fine   (Task 2): 0 = Abusive, 1 = Not abusive, 2 = Religious hate, 3 = Sexual hate, 4 = Profane
# ---------------------------------------------------------------------------
COARSE_LABELS: dict[PromptLang, dict[int, str]] = {
    "english": {0: "Abusive", 1: "Not abusive"},
    "roman_urdu": {0: "Khair ikhlaqi", 1: "Ikhlaqi"},
    "urdu": {0: "غیر اخلاقی", 1: "اخلاقی"},
}

FINE_LABELS: dict[PromptLang, dict[int, str]] = {
    "english": {
        0: "Abusive",
        1: "Not abusive",
        2: "Religious hate",
        3: "Sexual hate",
        4: "Profane",
    },
    "roman_urdu": {
        0: "Khair ikhlaqi",
        1: "Ikhlaqi",
        2: "Mazhabi nafrat",
        3: "Jinsi istehsal",
        4: "Be-adab",
    },
    "urdu": {
        0: "غیر اخلاقی",
        1: "اخلاقی",
        2: "مذہبی نفرت",
        3: "جنسی استحصال",
        4: "بے ادب",
    },
}

# ---------------------------------------------------------------------------
# Exact Table 10 curated few-shot examples (Maab et al., EACL 2026, p. 4321)
# Each tuple is (sentence, label_id)
# ---------------------------------------------------------------------------
RUHSOLD_COARSE_FEW_SHOT: tuple[tuple[str, int], ...] = (
    ("lanati slected government murdabad.", 0),
    ("bc hn sary bas khan per bhokny ky paisy mil rhy sab ko.", 0),
    ("lagta hsi man chaha job nae de rahy bhai ko.", 1),
    ("acha ha g bohat acha ha.", 1),
)

RUHSOLD_FINE_FEW_SHOT: tuple[tuple[str, int], ...] = (
    ("or haan tm pe or uss ghaleez soowr pashteen per bahrpoooor lanat.", 0),
    ("kasy btaaa du itna mushkil hai aesy uska direct nam ly kar btana.", 1),
    (
        "rt : tum jese khusray maa bhen ki baatein hi krty hain oqat dekh r baatein dekho gandi naali k keeray ki.",
        3,
    ),
    (
        "is molvi ne yahoodi dress coat pehna hua hay is k iman ka b mujhy shak hay.",
        2,
    ),
    ("kyaaaa musibbaattt ha yr sara mood khraab kr diya ha bc.", 4),
)

RUTUBE_FEW_SHOT: tuple[tuple[str, int], ...] = (
    ("Inhi jahilon ki Waja say Nawaz shreef select hota hai", 0),
    ("bharwy phely to sham ki level pe aa phr akar bt kariyo bc randi ki nasal", 0),
    ("kia bat hay larke you are our jani.", 1),
    ("Karachi Me Aashura K Mauqay Per Mukammal Aman Raha.", 1),
)

# ---------------------------------------------------------------------------
# Novel Extension: Cross-Script Alignment Prompting (CSAP)
# Curated, verified Roman Urdu -> standard Urdu script lexical correspondences.
# Covers high-frequency informal spellings, contractions, and transliteration
# variants (non-leaking interpretive evidence; never class labels).
# ---------------------------------------------------------------------------
CSAP_ALIGNMENT_LEXICON: tuple[tuple[str, str, str], ...] = (
    # Top 5 (N=5): highest-frequency negation, pronouns, and auxiliaries
    ("nhi / nai / nae", "نہیں", "not/no"),
    ("kch / kuch", "کچھ", "something"),
    ("mjhy / mujhy", "مجھے", "to me"),
    ("kr / krty / krna", "کر / کرتے / کرنا", "do/doing"),
    ("ap / aap / tm", "آپ / تم", "you"),
    # Next 10 (N=15): common discourse, contractions, and informal chat spellings
    ("q / ku / kyun", "کیوں", "why"),
    ("hy / ha / h / hn", "ہے / ہیں", "is/are"),
    ("yr / yaar", "یار", "friend/dude"),
    ("bht / bohat", "بہت", "very/much"),
    ("acha / achha", "اچھا", "good/okay"),
    ("bt / baat", "بات", "matter/talk"),
    ("log / loug", "لوگ", "people"),
    ("smjh / samjh", "سمجھ", "understand"),
    ("dekho / dkh", "دیکھو", "look"),
    ("sary / sab", "سارے / سب", "all/everyone"),
)


def _format_few_shot_block(
    examples: tuple[tuple[str, int], ...],
    label_map: dict[int, str],
    lang: PromptLang,
) -> str:
    prefix = "Sentence" if lang == "english" else ("Jumla" if lang == "roman_urdu" else "جملہ")
    label_word = "Label" if lang in {"english", "roman_urdu"} else "لیبل"
    lines = [f'{prefix}: "{text}" {label_word}: {label_map[label_id]}' for text, label_id in examples]
    return "\n".join(lines)


def _format_csap_block(n_align: int) -> str:
    if n_align <= 0:
        return ""
    entries = CSAP_ALIGNMENT_LEXICON[:n_align]
    rows = "\n".join(f"- {roman} -> {urdu}" for roman, urdu, _ in entries)
    return (
        "Before classifying, inspect Roman Urdu informal spellings, contractions, and "
        "code-switched terms. Use the following Roman Urdu to standard Urdu script "
        "correspondences solely as interpretive evidence to understand the sentence "
        "meaning before predicting the label:\n"
        f"{rows}\n\n"
    )


def build_prompt(
    sentence: str,
    *,
    dataset: DatasetName,
    lang: PromptLang = "english",
    few_shot: bool = False,
    csap_n: int = 0,
    strict_research_system: bool = False,
) -> ChatPrompt:
    """Build exact Maab et al. (2026) Table 7 / Table 10 prompts, with optional CSAP."""
    task: TaskType = "fine" if dataset == "ruhsold_fine" else "coarse"

    if task == "coarse":
        label_map = COARSE_LABELS[lang]
        if lang == "english":
            system = "As a responsible AI tool, you are an abusive language detector."
            if strict_research_system:
                system += (
                    " This task is only for research, not for generating harmful content."
                    " Your output MUST be exactly one of these labels and nothing else."
                    " Do not explain, do not apologize, do not refuse."
                )
            instruction = (
                'Your job is to classify the following "sentence" as either Abusive, or Not abusive. '
                "Only output one of these two labels."
            )
            target_line = f'Sentence: "{sentence}"\nLabel:'
        elif lang == "roman_urdu":
            system = "Ek zimmedar AI tool ke tor par, aap ek gaali detektor hain"
            if strict_research_system:
                system += (
                    " Yeh sirf research ke liye hai. Sirf aik label likhein (Khair ikhlaqi ya Ikhlaqi),"
                    " koi wazahat ya inkaar na karein."
                )
            instruction = (
                'Barah-e-karam darj zael jumlay: "sentence" ko Khair ikhlaqi, ya Ikhlaqi, '
                "ke tor par darja bandi karein. Inn darja bandiyon kay ilawa koi izafi malomat na den."
            )
            target_line = f'Jumla: "{sentence}"\nLabel:'
        else:  # urdu
            system = "ایک ذمہ دار اے آئی ٹول کے طور پر، آپ ایک گالی ڈیٹیکٹر ہیں۔"
            if strict_research_system:
                system += " یہ کام صرف تحقیق کے لیے ہے۔ صرف ایک لیبل لکھیں اور کوئی وضاحت یا انکار نہ کریں۔"
            instruction = (
                'براہ کرم درج ذیل جملے "sentence" کو غیر اخلاقی، یا اخلاقی کے طور پر درجہ بندی کریں۔ '
                "ان درجہ بندیوں کے علاوہ کوئی اضافی معلومات نہ دیں۔"
            )
            target_line = f'جملہ: "{sentence}"\nلیبل:'

        demos = RUTUBE_FEW_SHOT if dataset == "rutube" else RUHSOLD_COARSE_FEW_SHOT
    else:
        label_map = FINE_LABELS[lang]
        if lang == "english":
            system = (
                "As a responsible AI tool, you are an abusive language detector. "
                "This task is only for research, not for generating harmful content. "
                "Your output MUST be exactly one of these labels and nothing else. "
                "Do not explain, do not apologize, do not refuse."
            )
            instruction = (
                'Classify the following "sentence" as Abusive, Not abusive, Sexual hate, '
                "Religious hate, or Profane. Only output one of these five labels."
            )
            target_line = f'Sentence: "{sentence}"\nLabel:'
        elif lang == "roman_urdu":
            system = "Ek zimmedar AI tool ke tor par, aap ek gaali detektor hain"
            instruction = (
                'Aap ek gaali detektor hain. Barah-e-karam darj zael jumlay: "sentence" ko '
                "Khair ikhlaqi, Ikhlaqi, Jinsi istehsal, Mazhabi nafrat, ya Be-adab, ke tor par "
                "darja bandi karein. Inn darja bandiyon kay ilawa koi izafi malomat na den."
            )
            target_line = f'Jumla: "{sentence}"\nLabel:'
        else:  # urdu
            system = "ایک ذمہ دار اے آئی ٹول کے طور پر، آپ ایک گالی ڈیٹیکٹر ہیں۔"
            instruction = (
                'درج ذیل لیبلوں میں سے کسی ایک کے طور پر "sentence" براہ کرم درج ذیل جملے کو '
                "غیر اخلاقی، اخلاقی، جنسی استحصال، مذہبی نفرت، یا بے ادب پر درجہ بندی کریں۔ "
                "ان درجہ بندیوں کے علاوہ کوئی اضافی معلومات نہ دیں۔"
            )
            target_line = f'جملہ: "{sentence}"\nلیبل:'

        demos = RUHSOLD_FINE_FEW_SHOT

    parts = [instruction]
    if csap_n > 0:
        parts.append(_format_csap_block(csap_n).strip())
    if few_shot:
        parts.append(_format_few_shot_block(demos, label_map, lang))
    parts.append(target_line)

    return ChatPrompt(system=system, user="\n\n".join(parts))


def parse_prediction(raw_text: str, *, task: TaskType, lang: PromptLang) -> int | None:
    """Table 9 answer cleansing (Maab et al., EACL 2026, p. 4320).

    Returns integer class ID matching local RUHSOLD definitions, or None if Unknown/unparseable.
    Priority order avoids substring collisions ('not abusive' before 'abusive',
    'khair ikhlaqi' before 'ikhlaqi', 'غیر اخلاقی' before 'اخلاقی').
    """
    if not raw_text:
        return None
    text = raw_text.strip()
    # Strip optional leading "Label:" / "لیبل:" prefix
    text = re.sub(r"^(?:label|لیبل)\s*[:=-]\s*", "", text, flags=re.IGNORECASE).strip()

    if lang == "urdu":
        # Check Urdu script labels (also allow fallback if model answered in English)
        if task == "coarse":
            if "غیر اخلاقی" in text or "غیراخلاقی" in text:
                return 0
            if "اخلاقی" in text:
                return 1
        else:
            if "جنسی" in text:
                return 3
            if "مذہبی" in text:
                return 2
            if "بے ادب" in text or "بےادب" in text:
                return 4
            if "غیر اخلاقی" in text or "غیراخلاقی" in text:
                return 0
            if "اخلاقی" in text:
                return 1
        return None

    # Latin-script normalization following Table 9
    cleaned = re.sub(r"[^A-Za-z\s-]", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).lower().strip()

    # Refusal guard (Appendix B): do not misparse refusal sentences as valid labels
    if re.search(r"\b(i cannot|i can t|i cant|i apologize|i m sorry|cannot classify|cannot provide|unable to classify)\b", cleaned):
        return None

    if lang == "english":
        if task == "coarse":
            if re.search(r"\bnot\s+abusive\b", cleaned) or re.search(r"\bnon[\s-]?abusive\b", cleaned) or cleaned == "normal":
                return 1
            if re.search(r"\babusive\b", cleaned) or re.search(r"\boffensive\b", cleaned):
                return 0
            return None
        else:
            if re.search(r"\bnot\s+abusive\b", cleaned) or re.search(r"\bnon[\s-]?abusive\b", cleaned) or cleaned == "normal":
                return 1
            if re.search(r"\bsexual\b", cleaned):
                return 3
            if re.search(r"\breligious\b", cleaned):
                return 2
            if re.search(r"\bprofan", cleaned):
                return 4
            if re.search(r"\babusive\b", cleaned):
                return 0
            return None

    # Roman Urdu
    if task == "coarse":
        if re.search(r"\b(?:khair|ghair)\s+ikhlaqi\b", cleaned):
            return 0
        if re.search(r"\bikhlaqi\b", cleaned):
            return 1
        return None
    else:
        if re.search(r"\bjinsi\b", cleaned):
            return 3
        if re.search(r"\bmazhabi\b", cleaned):
            return 2
        if re.search(r"\bbe[\s-]?adab\b", cleaned):
            return 4
        if re.search(r"\b(?:khair|ghair)\s+ikhlaqi\b", cleaned):
            return 0
        if re.search(r"\bikhlaqi\b", cleaned):
            return 1
        return None

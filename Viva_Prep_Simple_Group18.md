# Viva Prep: Roman Urdu Offensive Language Detection

## The project in one simple explanation

Our project teaches computers to identify whether a short social media message written in Roman Urdu is offensive or normal.

Roman Urdu means Urdu written with English letters. People spell the same word in different ways, and they often mix Urdu and English. That makes the text harder for a computer to understand.

We tested a traditional machine learning model and a small local language model. Our main idea is to give the language model a short list showing how common Roman Urdu spellings connect to Urdu words. We call this **Cross-Script Alignment Prompting**, or **CSAP**.

## An easy way to explain what we did

You can say:

> “We are working on offensive-language detection for Roman Urdu. Roman Urdu is Urdu typed using English letters, and people write it in many different ways. We first made a traditional machine learning baseline using character patterns. Then we tried giving a language model examples and a small Roman Urdu-to-Urdu word guide. We wanted to see whether that guide helps the model classify comments as offensive or normal.”

## Why this project matters

People use social media in Urdu, Roman Urdu, English, and mixtures of them. A spelling can change from person to person, even when they mean the same word. A computer may miss the meaning because it has not seen that spelling before. Better detection could help platforms find harmful language, though our project is an experiment and is not a finished moderation system.

## What the system does

1. It receives a short text comment.
2. It tries to decide whether the comment is **offensive** or **normal**.
3. We compare that answer with the dataset's label to see how well the method worked.

## What we tried

### Traditional machine learning: character TF-IDF and SVM

This is our classic baseline. It looks at sma ll pieces of text, such as groups of two to five characters, and learns which patterns often appear in each class. The SVM uses those patterns to choose a label.

Simple explanation:

> “The SVM learns from small character patterns. This helps because Roman Urdu spelling is inconsistent, so exact whole-word matching would be fragile.”

### Zero-shot prompting

We ask the language model to classify the comment, but give it no labeled examples first.

### Few-shot prompting

We show the language model a few labeled examples, then ask it to classify a new comment.

### CSAP prompting

We add a small guide connecting common Roman Urdu spellings to Urdu-script words. The guide is there to help the model understand the text; it does not tell the model that a word is automatically offensive.

## What we found so far

The main local pilot used Qwen 3.5 4B and 30 test comments, with 15 examples from each class. The results were:

| Method | Accuracy | Macro-F1 |
|---|---:|---:|
| No examples (zero-shot) | 0.8333 | 0.8316 |
| Four examples (few-shot) | 0.8667 | 0.8643 |
| CSAP with 5 mappings | 0.8667 | 0.8643 |
| CSAP with 15 mappings | 0.9000 | 0.8990 |

In this small pilot, the 15-mapping version did best. But 30 comments is a small sample, so we should call this **preliminary evidence**, not proof that CSAP is always better.

The traditional SVM baseline has also been run. One original run had 0.8902 accuracy and 0.8894 macro-F1. A separate leakage-aware experiment had 0.8924 macro-F1 for its baseline. Those are different experiment setups, so do not combine the numbers as if they were from one identical run.

## Simple definitions to remember

- **Dataset:** A collection of examples and their correct labels.
- **Baseline:** A starting method that gives us something to compare against.
- **Prompt:** The instructions and examples we send to a language model.
- **Zero-shot:** Ask the model without showing labeled examples.
- **Few-shot:** Show a few labeled examples in the prompt.
- **Macro-F1:** A score that gives both classes equal importance. It is useful when one class has more examples than another.
- **Accuracy:** The share of all answers that were correct.
- **Spelling variation:** Different ways of writing the same word, such as “nahi”, “nai”, or “nhi”.
- **Code-switching:** Mixing languages, such as Urdu and English, in one message.

## FAQs the TA may ask

### What is your project about?

It is about detecting offensive versus normal language in Roman Urdu social media text, and checking whether a word-alignment guide helps a language model understand spelling variation.

### What is Roman Urdu?

It is Urdu written using the English alphabet, for example writing Urdu words with letters like a, b, and k instead of Urdu script.

### What problem are you trying to solve?

The same Urdu word can be written in many different Roman spellings, and messages may mix Urdu and English. This makes classification difficult for computers.

### What is your new idea?

CSAP adds a compact list of Roman Urdu spellings and their Urdu-script equivalents to the prompt. We test whether that extra context helps the model classify the original comment.

### Why use character patterns for the SVM?

Character patterns can still match parts of a word when the full spelling changes. That makes them a sensible baseline for informal text.

### Why compare with zero-shot and few-shot prompts?

They help us see whether the alignment list adds anything beyond simply asking the model or showing it a few examples.

### Why use Macro-F1?

It scores the offensive and normal classes separately and averages them equally. So a strong score on the larger class cannot hide poor performance on the smaller one.

### Did CSAP definitely improve performance?

Not definitely. It scored best in our small 30-example pilot, but the sample is too small to make a strong general claim. We need a larger evaluation with the mappings checked and fixed before testing.

### What are the main limitations?

The LLM pilot is small; Roman Urdu has many spellings and meanings depend on context; some labels may be unclear; and our results are from the available RUHSOLD data, not a full reproduction of the anchor paper's complete evaluation. The mapping list also needs review by Urdu speakers.

### Why did you exclude Task 2?

The supplied Task 2 validation file duplicates its training file, so using it as a separate validation set would not give a trustworthy evaluation.

### Is the system ready to moderate real users?

No. This is a course experiment. A real moderation system would need much broader testing, careful human review, and safeguards for mistakes.

## If you get stuck, say this

> “The key challenge is that Roman Urdu has no single standard spelling. Our baseline learns character patterns, and our proposed prompt method gives the language model extra spelling guidance. The early results look promising, but the pilot is small, so we need a larger and more carefully checked evaluation before making a strong claim.”

## Tiny recap

**Problem:** Computers can struggle with informal Roman Urdu spellings.

**Task:** Label comments offensive or normal.

**Baseline:** Character TF-IDF plus SVM.

**Idea:** Add Roman Urdu-to-Urdu spelling hints to a language-model prompt.

**Early result:** 15 hints did best in a small pilot; more testing is needed.

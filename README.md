# True/False at Scale: An AI-Assisted Tool for Building Educational T/F Question Datasets

Code and data for the ICTAI 2026 paper *True/False at Scale: An AI-Assisted Tool for Building Educational T/F Question Datasets* by Andreea Dutulescu, Stefan Ruseti, Mihai Dascalu (National University of Science and Technology POLITEHNICA Bucharest), and Danielle S. McNamara (Arizona State University).

## Overview

Large public datasets of educational True/False (T/F) items are scarce; existing binary-labeled resources are either small and manually curated (e.g., BoolQ) or built for fact checking (e.g., MiniCheck). This work converts existing expert-curated multiple-choice (MCQ) and short-answer datasets into declarative T/F statements with deterministic labels:

- For each item with support text *t*, question *q*, correct answer *c*, and distractors *d₁…dₖ*, an LLM rewrites (*t*, *q*, *c*) into a **TRUE** statement and each (*t*, *q*, *dᵢ*) into a **FALSE** statement.
- Short-answer items yield TRUE statements only.
- Labels come from the source annotations, never from the LLM. The LLM only reformulates; it does not add factual content.

Reformulation uses [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) with default decoding parameters and a few-shot prompt specifying the T/F format.

## Dataset

| Split | Instances | TRUE:FALSE |
|---|---:|---:|
| Train | 317,206 | 40:60 |
| Validation | 19,286 | 40:60 |

Seed datasets:

| Source | Type | Domain | Train | Validation |
|---|---|---|---:|---:|
| [RACE](https://www.cs.cmu.edu/~glai1/data/race/) | MCQ | English exams, reading comprehension | 236,100 | 12,357 |
| [NarrativeQA](https://github.com/google-deepmind/narrativeqa) | Short answer (TRUE only) | Books and movie scripts | 65,494 | 3,461 |
| [EduQG](https://github.com/hadifar/question-generation) | MCQ | College-level OpenStax textbooks | 10,812 | 2,668 |
| [MCTest](https://mattr1.github.io/mctest/) | MCQ | Short fictional stories | 4,800 | 800 |

Repetitive RACE questions (e.g., on a passage's main idea or source) were removed via regular-expression filtering.

**Download:** [TODO: dataset link — Hugging Face]

Each instance has the following format:

```json
{
  "passage": "Social epidemiology is the study of the causes and distribution of diseases. ...",
  "statement": "Social epidemiology is the study of why diseases spread.",
  "answer": false
}
```

The released data are derived from the seed datasets above and remain subject to their original licenses and terms of use.

## Repository Structure

```
├── finetune_with_sft.py            # SFT of Qwen3-4B-Instruct-2507 on T/F statements of one label
├── generate_utils.py               # vLLM wrapper for sampling statements from fine-tuned models
└── generate_true_false_istart.py   # Generates TRUE/FALSE statements on evaluation texts for all datasets
```

## Usage

### 1. Fine-tune label-specific generators

Two models are trained per dataset, one for TRUE and one for FALSE statements. The training prompt is:

```
Generate a {label} statement based on the following text:
{passage}
```

The model is trained only on the assistant completion, with loss masking via `DataCollatorForCompletionOnlyLM`.

In `finetune_with_sft.py`, set `DATASET_NAME` and the label filter (`not item['answer']` for FALSE, `item['answer']` for TRUE), together with the matching `_ONLY_FALSE` / `_ONLY_TRUE` suffix in `new_model_name`, then run:

```bash
python finetune_with_sft.py
```

Training configuration:

| Parameter | Value |
|---|---|
| Base model | Qwen/Qwen3-4B-Instruct-2507 |
| Effective batch size | 64 (1 × 64 gradient accumulation) |
| Learning rate | 5e-6, constant |
| Optimizer | 8-bit AdamW |
| Precision | BF16 |
| Epochs | 1 |
| Max sequence length | 4,000 tokens (longer examples are dropped) |

### 2. Generate statements on unseen texts

```bash
python generate_true_false_istart.py
```

This script loads the six fine-tuned models (`qwen3_4b_true_false_sft_{method}_ONLY_{TRUE|FALSE}`), samples five TRUE and five FALSE statements per text (temperature 1.0, top-p 0.9, min-p 0.2), and writes them to `True-False-Questions/true_false_statements_istart_updated.json` under the keys `{true|false}_statements_{method}`.

## Evaluation

Items are scored by an LLM judge. Given a passage and a statement, the judge first returns a T/F verdict; if it disagrees with the item's label, the item is marked invalid and receives 0 on all criteria. Otherwise, it scores six criteria on a 1–3 scale:

| Criterion | Description |
|---|---|
| C1. Passage-Grounded Correctness | The passage supports or contradicts the label without external knowledge |
| C2. Unambiguity and Single-Claim Focus | One clear, passage-anchored proposition |
| C3. Learning Relevance | Targets an educationally meaningful concept |
| C4. Cognitive Demand | Reasoning required, from recall to inference |
| C5. Diagnostic Value | Distinguishes understanding from guessing |
| C6. Language Accessibility and Fairness | Clear, appropriate language for the learners |

On a six-text subset annotated by six experts, LLM–human agreement on the T/F verdict was 86%, versus 83% human–human agreement, with lower MAE on most criteria.

### Results

Intrinsic quality of the training data:

| Dataset | Invalid % ↓ | C1 ↑ | C2 ↑ | C3 ↑ | C4 ↑ | C5 ↑ | C6 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| BoolQ | 17.48 | **2.42** | 2.46 | **2.23** | 1.34 | 1.51 | 2.47 |
| MiniCheck | 23.60 | 1.82 | 2.04 | 1.81 | 1.34 | 1.36 | 2.25 |
| Ours | **12.33** | **2.42** | **2.51** | 2.09 | **1.41** | **1.61** | **2.59** |

Statements generated on unseen iSTART texts by models fine-tuned on each dataset:

| Training data | Invalid % ↓ | C1 ↑ | C2 ↑ | C3 ↑ | C4 ↑ | C5 ↑ | C6 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| BoolQ | 26.22 | 2.13 | 2.20 | 2.06 | 1.25 | 1.54 | 2.21 |
| MiniCheck | 36.08 | 1.72 | 1.87 | 1.79 | 1.32 | 1.35 | 1.91 |
| Ours | **21.76** | **2.29** | **2.32** | **2.22** | **1.45** | **1.70** | **2.34** |

## Citation

```bibtex
@inproceedings{dutulescu2026truefalse,
  title     = {True/False at Scale: An AI-Assisted Tool for Building Educational T/F Question Datasets},
  author    = {Dutulescu, Andreea and Ruseti, Stefan and Dascalu, Mihai and McNamara, Danielle S.},
  booktitle = {Proceedings of the IEEE International Conference on Tools with Artificial Intelligence (ICTAI)},
  year      = {2026},
  publisher = {IEEE}
}
```

## Acknowledgments

This work was supported by the project "Romanian Hub for Artificial Intelligence – HRIA", Smart Growth, Digitization and Financial Instruments Program, 2021–2027, MySMIS no. 351416; by the Institute of Education Sciences, U.S. Department of Education, through Grant R305T240035 to Arizona State University; and by the grant of the Academy of Romanian Scientists, AOSR-TEAMS-IV Edition 2025–2026 "Digital Transformation in Science". The opinions expressed are those of the authors and do not represent the views of the Institute or the U.S. Department of Education.

"""Save the final model with a model card: python share.py (after run_experiments.py)"""

import json
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path("model")
FINAL = Path("reports") / "final.json"
REQUIRED_HEADINGS = [
    "## Intended use",
    "## Training data",
    "## Results",
    "## Limitations",
]


def model_card(final: dict) -> str:
    """The README of the model repository, with the baselines next to the model."""
    method = final["final_method"]
    rows = [
        ("Most common label", final["test_most_common"]),
        ("TF-IDF + logistic regression", final["test_tfidf"]),
        (f"DistilBERT, {method} fine-tuning", final[f"test_{method}"]),
    ]
    own = final[f"own_{method}"]["accuracy"]
    table = "\n".join(
        f"| {name} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} |" for name, s in rows
    )
    return f"""---
license: apache-2.0
base_model: distilbert/distilbert-base-uncased
pipeline_tag: text-classification
language: en
---

# Lakeshore ticket sorter

DistilBERT fine-tuned to sort short bike share support messages into four
queues: billing, bike_fault, station and account.

## Intended use

A suggestion for the support team, who still check every message. It is a
course project (AIGC 5005, Lab 09), not a production system.

## Training data

{final["size"]} invented messages from `tickets_data.py`, drawn as a stratified
sample from 720 training rows (seed {final["seed"]}). Settings were chosen on
240 validation rows. About one message in eight says nothing about its topic.

## Results

Scored once on the same 240 test rows; every method was trained on the same
{final["size"]} messages.

| Method | Accuracy | Macro F1 |
|---|---|---|
{table}

On 40 messages I wrote myself, this model scored {own:.3f}.

## Limitations

- All training text was invented, so the scores are likely higher than on real
  customer messages.
- It only knows four queues and must pick one, even for a vague message.
- It reads English only and cuts messages at 64 tokens.
"""


def main() -> None:
    final = json.loads(FINAL.read_text())
    # Reload what run_experiments.py saved, to check that it loads cleanly.
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    (MODEL_DIR / "README.md").write_text(model_card(final), encoding="utf-8")
    print("Model and model card saved in", MODEL_DIR)


if __name__ == "__main__":
    main()

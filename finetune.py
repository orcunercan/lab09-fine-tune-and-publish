"""Fine-tune DistilBERT for the four queues, with my own training loop."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    set_seed,
)

from tickets_data import LABELS

MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 64  # longer messages are cut here; most are far shorter
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = dict(enumerate(LABELS))

# Chosen on the validation rows (see the README), never on the test rows.
SETTINGS = {
    "head_only": {"freeze_body": True, "lr": 1e-3, "epochs": 8},
    "full": {"freeze_body": False, "lr": 5e-5, "epochs": 4},
}


def load_tokenizer(model_name: str = MODEL_NAME):
    return AutoTokenizer.from_pretrained(model_name)


def load_model(freeze_body: bool, model_name: str = MODEL_NAME):
    """The pretrained body with a new four-way head. Optionally freeze the body."""
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )
    if freeze_body:
        for param in model.base_model.parameters():
            param.requires_grad = False
    return model


def encode(tokenizer, frame: pd.DataFrame) -> list[dict]:
    """Token ids for each message, truncated at MAX_LENGTH, with its label id."""
    encoded = tokenizer(list(frame["text"]), truncation=True, max_length=MAX_LENGTH)
    labels = [LABEL2ID[label] for label in frame["label"]]
    return [
        {"input_ids": ids, "attention_mask": mask, "labels": label}
        for ids, mask, label in zip(
            encoded["input_ids"], encoded["attention_mask"], labels, strict=True
        )
    ]


def make_loader(tokenizer, frame, batch_size=16, shuffle=False, seed=0) -> DataLoader:
    """Batches padded to their longest message by the data collator."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        encode(tokenizer, frame),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=DataCollatorWithPadding(tokenizer),
    )


def predict_proba(model, tokenizer, texts, batch_size=32) -> np.ndarray:
    """One probability per queue for each text, in the order of LABELS."""
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                list(texts[start : start + batch_size]),
                truncation=True,
                max_length=MAX_LENGTH,
                padding=True,
                return_tensors="pt",
            )
            chunks.append(torch.softmax(model(**batch).logits, dim=-1).numpy())
    return np.concatenate(chunks)


def predict(model, tokenizer, texts) -> list[str]:
    """The most likely queue for each text."""
    return [ID2LABEL[i] for i in predict_proba(model, tokenizer, texts).argmax(1)]


def fine_tune(
    train: pd.DataFrame,
    val: pd.DataFrame,
    freeze_body: bool,
    lr: float,
    epochs: int,
    seed: int,
    model_name: str = MODEL_NAME,
    tokenizer=None,
):
    """Train one model. Returns the model, its tokenizer and a log per epoch."""
    set_seed(seed)  # seeds Python, NumPy and PyTorch, so the new head repeats
    tokenizer = tokenizer or load_tokenizer(model_name)
    model = load_model(freeze_body, model_name)
    loader = make_loader(tokenizer, train, shuffle=True, seed=seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            loss = model(**batch).loss  # cross-entropy, computed by the model
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch["labels"])
            count += len(batch["labels"])
        val_pred = predict(model, tokenizer, list(val["text"]))
        val_acc = float(np.mean(np.array(val_pred) == val["label"].to_numpy()))
        history.append(
            {"epoch": epoch, "train_loss": total / count, "val_accuracy": val_acc}
        )
    return model, tokenizer, history

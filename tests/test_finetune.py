"""Tests for tokenizing, freezing, fine-tuning, saving and the model card."""

import numpy as np
import pandas as pd
import torch

from finetune import (
    LABEL2ID,
    MAX_LENGTH,
    encode,
    fine_tune,
    load_model,
    load_tokenizer,
    predict_proba,
)
from share import REQUIRED_HEADINGS, model_card


def body_weights(model):
    return {k: v.detach().clone() for k, v in model.base_model.state_dict().items()}


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_tokenization_truncates_and_keeps_labels(model_name):
    tokenizer = load_tokenizer(model_name)
    frame = pd.DataFrame(
        {"text": ["short message", "word " * 300], "label": ["billing", "station"]}
    )
    rows = encode(tokenizer, frame)
    assert len(rows[1]["input_ids"]) == MAX_LENGTH
    assert len(rows[0]["input_ids"]) < MAX_LENGTH
    assert [r["labels"] for r in rows] == [LABEL2ID["billing"], LABEL2ID["station"]]


def test_head_only_training_leaves_the_body_unchanged(small_sample, model_name):
    frozen = load_model(True, model_name)
    trainable = {n for n, p in frozen.named_parameters() if p.requires_grad}
    assert trainable and all(not n.startswith("distilbert.") for n in trainable)
    before = body_weights(load_model(False, model_name))  # the pretrained body
    model, _, _ = fine_tune(
        small_sample, small_sample, True, 1e-2, 1, seed=0, model_name=model_name
    )
    assert same(before, body_weights(model))


def test_full_fine_tuning_changes_the_body(small_sample, model_name):
    before = body_weights(load_model(False, model_name))
    model, _, _ = fine_tune(
        small_sample, small_sample, False, 1e-3, 1, seed=0, model_name=model_name
    )
    assert not same(before, body_weights(model))


def test_the_same_seed_repeats_a_run(small_sample, model_name):
    args = (small_sample, small_sample, False, 1e-4, 1)
    first, tok, log1 = fine_tune(*args, seed=5, model_name=model_name)
    again, _, log2 = fine_tune(*args, seed=5, model_name=model_name)
    assert log1 == log2
    texts = list(small_sample["text"])
    assert np.allclose(
        predict_proba(first, tok, texts), predict_proba(again, tok, texts)
    )


def test_model_can_memorise_a_small_batch(small_sample, model_name):
    _, _, log = fine_tune(
        small_sample, small_sample, False, 1e-4, 30, seed=0, model_name=model_name
    )
    assert log[-1]["train_loss"] < 0.5 * log[0]["train_loss"]
    assert log[-1]["val_accuracy"] == 1.0


def test_saved_model_reloads_with_the_same_prediction(
    small_sample, model_name, tmp_path
):
    model, tok, _ = fine_tune(
        small_sample, small_sample, False, 1e-4, 1, seed=0, model_name=model_name
    )
    model.save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    reloaded = load_model(False, str(tmp_path))
    texts = list(small_sample["text"])
    np.testing.assert_allclose(
        predict_proba(reloaded, tok, texts), predict_proba(model, tok, texts), atol=1e-6
    )


def test_model_card_has_the_required_headings():
    score = {"accuracy": 0.9, "macro_f1": 0.9}
    final = {
        "final_method": "full",
        "size": 300,
        "seed": 42,
        "test_most_common": score,
        "test_tfidf": score,
        "test_full": score,
        "own_full": score,
    }
    card = model_card(final)
    assert card.startswith("---\nlicense:")
    assert "base_model: distilbert/distilbert-base-uncased" in card
    for heading in REQUIRED_HEADINGS:
        assert heading in card
    assert "invented" in card

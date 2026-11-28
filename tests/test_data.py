"""Tests for the split, the small samples and the baselines."""

import pytest
from sklearn.metrics import accuracy_score

from baselines import fit_most_common, fit_tfidf
from prepare import sample_training, split_frame
from tickets_data import LABELS, make_tickets


@pytest.mark.parametrize("seed", [1, 42, 2026])
def test_split_sizes_and_no_overlap(seed):
    train, val, test = split_frame(make_tickets(), seed)
    assert (len(train), len(val), len(test)) == (720, 240, 240)
    ids = [set(part["ticket_id"]) for part in (train, val, test)]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]


def test_small_sample_size_labels_and_source(splits):
    train = splits[0]
    sample = sample_training(train, 40, seed=3)
    assert len(sample) == 40
    assert set(sample["label"]) == set(LABELS)
    assert set(sample["ticket_id"]) <= set(train["ticket_id"])


def test_tfidf_beats_the_most_common_label(splits):
    train, val, _ = splits
    sample = sample_training(train, 150, seed=0)
    common = fit_most_common(sample["text"], sample["label"])
    tfidf = fit_tfidf(sample["text"], sample["label"])
    common_acc = accuracy_score(val["label"], common.predict(list(val["text"])))
    tfidf_acc = accuracy_score(val["label"], tfidf.predict(list(val["text"])))
    assert tfidf_acc > common_acc + 0.2

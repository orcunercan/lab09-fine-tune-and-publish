"""Tests for the Gradio app. It loads the model named by MODEL_ID (the Hub default)."""

import gradio as gr
import pytest

import app
from tickets_data import LABELS


def test_app_scores_every_queue_and_they_sum_to_one():
    scores = app.classify("I was charged twice for one ride.")
    assert set(scores) == set(LABELS)
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("text", ["", "   "])
def test_app_gives_a_clear_error_for_empty_text(text):
    with pytest.raises(gr.Error, match="Please type"):
        app.classify(text)

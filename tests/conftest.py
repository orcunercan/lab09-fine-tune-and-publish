"""Shared fixtures: the split, a small balanced sample and the model to test with."""

import os

import pytest

from finetune import MODEL_NAME
from prepare import load_splits, sample_training


@pytest.fixture(scope="session")
def splits():
    return load_splits()


@pytest.fixture(scope="session")
def small_sample(splits):
    """Eight training rows, two from each queue."""
    return sample_training(splits[0], 8, seed=0)


@pytest.fixture(scope="session")
def model_name():
    """The base model. TEST_MODEL can point at a smaller local copy."""
    return os.environ.get("TEST_MODEL", MODEL_NAME)

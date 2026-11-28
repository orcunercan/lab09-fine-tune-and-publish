"""Split the tickets once, draw small training samples, and read my own messages."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from tickets_data import LABELS, make_tickets

SEED = 42
SIZES = [50, 150, 300]  # training examples per run; the largest is at least 300
OWN_MESSAGES = Path("data") / "own_messages.csv"


def split_frame(
    frame: pd.DataFrame, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60/20/20 split into training, validation and test rows."""
    train, rest = train_test_split(
        frame, test_size=0.4, stratify=frame["label"], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest["label"], random_state=seed
    )
    return train, val, test


def load_splits(seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The default 1,200 tickets, split once with the fixed seed."""
    return split_frame(make_tickets(), seed)


def sample_training(train: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """A stratified sample of n rows, taken from the training rows only."""
    if n >= len(train):
        return train.sample(frac=1.0, random_state=seed)
    sample, _ = train_test_split(
        train, train_size=n, stratify=train["label"], random_state=seed
    )
    return sample


def load_own_messages(path: Path = OWN_MESSAGES) -> pd.DataFrame:
    """My 40 hand-written messages. Never used for training or choosing settings."""
    frame = pd.read_csv(path)
    unknown = set(frame["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"unknown labels in {path}: {sorted(unknown)}")
    return frame

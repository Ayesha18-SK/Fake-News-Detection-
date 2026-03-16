"""
preprocessor.py
Handles label binarization and feature engineering.
"""

FAKE_LABELS = {"false", "barely-true", "pants-fire"}
REAL_LABELS = {"true", "mostly-true", "half-true"}


def binarize_labels(df):
    df = df.copy()
    df["binary_label"] = df["label"].apply(
        lambda x: "fake" if x in FAKE_LABELS else "real"
    )
    return df


def prepare_features(df):
    """Combine statement with speaker context for richer features."""
    df = df.copy()
    df["text"] = (
        df["statement"].fillna("") + " " +
        df["speaker"].fillna("") + " " +
        df["subject"].fillna("") + " " +
        df["context"].fillna("")
    )
    return df


def preprocess(df):
    df = binarize_labels(df)
    df = prepare_features(df)
    return df
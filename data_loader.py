"""
data_loader.py
Handles downloading and loading the LIAR dataset.
"""

import os
import urllib.request
import zipfile
import pandas as pd

DATASET_URL = "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"
DATASET_DIR = "liar_dataset"

COLUMNS = [
    "id", "label", "statement", "subject", "speaker",
    "speaker_job", "state_info", "party_affiliation",
    "barely_true_counts", "false_counts", "half_true_counts",
    "mostly_true_counts", "pants_on_fire_counts", "context"
]


def download_dataset():
    if not os.path.exists(DATASET_DIR):
        print("Downloading LIAR dataset...")
        urllib.request.urlretrieve(DATASET_URL, "liar_dataset.zip")
        with zipfile.ZipFile("liar_dataset.zip", "r") as z:
            z.extractall(DATASET_DIR)
        os.remove("liar_dataset.zip")
        print("Download complete.\n")
    else:
        print("Dataset already exists. Skipping download.\n")


def load_split(filename):
    path = os.path.join(DATASET_DIR, filename)
    df = pd.read_csv(path, sep="\t", header=None, names=COLUMNS)
    return df


def load_all():
    download_dataset()
    train_df = load_split("train.tsv")
    val_df   = load_split("valid.tsv")
    test_df  = load_split("test.tsv")
    return train_df, val_df, test_df
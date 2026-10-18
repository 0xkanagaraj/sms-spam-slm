import hashlib
import re

import pandas as pd

from spam_slm.config import RAW_DATA_URL, TEST_PERCENT, VAL_PERCENT


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def assign_split(digest: str) -> str:
    bucket = int(digest, 16) % 100
    if bucket < TEST_PERCENT:
        return "test"
    if bucket < TEST_PERCENT + VAL_PERCENT:
        return "val"
    return "train"


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_DATA_URL, sep="\t", header=None, names=["label", "text"])
    df["label"] = (df["label"] == "spam").astype(int)
    return df


def build_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    df = df.copy()
    df["hash"] = df["text"].map(text_hash)
    df = df.drop_duplicates(subset="hash")
    df["split"] = df["hash"].map(assign_split)
    return {name: part.drop(columns="split") for name, part in df.groupby("split")}


def balance_classes(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    spam = df[df["label"] == 1]
    ham = df[df["label"] == 0].sample(n=len(spam), random_state=seed)
    return pd.concat([spam, ham]).sample(frac=1, random_state=seed).reset_index(drop=True)


def assert_no_leakage(splits: dict[str, pd.DataFrame]) -> None:
    names = list(splits)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            overlap = set(splits[first]["hash"]) & set(splits[second]["hash"])
            if overlap:
                raise ValueError(f"{len(overlap)} texts shared between {first} and {second}")

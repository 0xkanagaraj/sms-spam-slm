import pandas as pd
import pytest

from spam_slm.data import assert_no_leakage, balance_classes, build_splits, text_hash


def make_frame(n: int = 600) -> pd.DataFrame:
    return pd.DataFrame(
        {"text": [f"message number {i}" for i in range(n)], "label": [i % 5 == 0 for i in range(n)]}
    ).astype({"label": int})


def test_hash_ignores_case_and_whitespace():
    assert text_hash("Win  a PRIZE now") == text_hash("win a prize now ")


def test_duplicates_are_removed_and_never_cross_splits():
    df = pd.concat([make_frame(), pd.DataFrame({"text": ["MESSAGE  number 1"], "label": [0]})])
    splits = build_splits(df)
    assert sum(len(part) for part in splits.values()) == 600
    assert_no_leakage(splits)


def test_split_assignment_is_deterministic():
    first = build_splits(make_frame())
    second = build_splits(make_frame())
    assert first["test"]["hash"].tolist() == second["test"]["hash"].tolist()


def test_leakage_check_raises_on_overlap():
    splits = build_splits(make_frame())
    splits["val"] = splits["train"].head(5)
    with pytest.raises(ValueError):
        assert_no_leakage(splits)


def test_balance_classes_gives_equal_counts():
    balanced = balance_classes(build_splits(make_frame())["train"], seed=0)
    assert balanced["label"].mean() == 0.5

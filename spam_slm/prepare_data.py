from spam_slm.config import DATA_DIR, SEED
from spam_slm.data import assert_no_leakage, balance_classes, build_splits, load_raw


def main() -> None:
    splits = build_splits(load_raw())
    assert_no_leakage(splits)
    splits["train"] = balance_classes(splits["train"], SEED)

    DATA_DIR.mkdir(exist_ok=True)
    for name, df in splits.items():
        df.to_csv(DATA_DIR / f"{name}.csv", index=False)
        print(f"{name:<5} rows={len(df):<5} spam_ratio={df['label'].mean():.2%}")


if __name__ == "__main__":
    main()

"""Black-box acceptance & regression tests for VERIFIRE data pipeline (Milestone M2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

EXPECTED_SCHEMA = [
    "id",
    "title",
    "company",
    "recruiter_email",
    "application_url",
    "salary_text",
    "location",
    "description",
    "label",
    "archetype",
    "source",
    "text_hash",
]

REQUIRED_ARCHETYPES = {
    # Fraud (7)
    "scam_upfront_fee",
    "scam_telegram_whatsapp",
    "scam_brand_impersonation",
    "scam_unrealistic_salary",
    "scam_urgent_deadline",
    "scam_crypto_task",
    "scam_vague_boilerplate",
    # Legitimate (5)
    "legit_corporate_tech",
    "legit_campus_internship",
    "legit_early_startup_gform",
    "legit_informal_founder",
    "legit_academic_unpaid",
}


def _load_splits() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    train_path = PROCESSED_DIR / "train.parquet"
    val_path = PROCESSED_DIR / "val.parquet"
    test_path = PROCESSED_DIR / "test.parquet"

    assert train_path.exists(), f"Missing {train_path}"
    assert val_path.exists(), f"Missing {val_path}"
    assert test_path.exists(), f"Missing {test_path}"

    return (
        pl.read_parquet(train_path),
        pl.read_parquet(val_path),
        pl.read_parquet(test_path),
    )


def test_parquet_files_exist_and_match_schema() -> None:
    train_df, val_df, test_df = _load_splits()
    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        assert df.columns == EXPECTED_SCHEMA, f"{name} schema mismatch: {df.columns}"
        assert df.schema["label"] in (pl.Int64, pl.Int32), f"{name} label dtype invalid: {df.schema['label']}"
        for col in EXPECTED_SCHEMA:
            if col != "label":
                assert df.schema[col] == pl.String, f"{name}.{col} expected String, got {df.schema[col]}"
        assert df.height > 0, f"{name} split is empty"
        assert set(df["label"].unique().to_list()).issubset({0, 1})


def test_volume_split_ratios_and_class_balance() -> None:
    train_df, val_df, test_df = _load_splits()
    total = train_df.height + val_df.height + test_df.height
    assert total >= 6000, f"Expected >= 6000 deduplicated rows, got {total}"

    train_ratio = train_df.height / total
    val_ratio = val_df.height / total
    test_ratio = test_df.height / total

    assert 0.69 <= train_ratio <= 0.71, f"Train ratio {train_ratio:.4f} outside 0.70 +/- 0.01"
    assert 0.14 <= val_ratio <= 0.16, f"Val ratio {val_ratio:.4f} outside 0.15 +/- 0.01"
    assert 0.14 <= test_ratio <= 0.16, f"Test ratio {test_ratio:.4f} outside 0.15 +/- 0.01"

    combined = pl.concat([train_df, val_df, test_df])
    overall_fraud_rate = float(combined["label"].mean())
    assert 0.28 <= overall_fraud_rate <= 0.38, f"Unexpected fraud rate {overall_fraud_rate:.4f}"

    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        split_fraud_rate = float(df["label"].mean())
        assert abs(split_fraud_rate - overall_fraud_rate) <= 0.01, (
            f"{name} fraud rate {split_fraud_rate:.4f} deviates > 1% from overall {overall_fraud_rate:.4f}"
        )


def test_required_archetypes_present_across_splits() -> None:
    train_df, val_df, test_df = _load_splits()
    combined = pl.concat([train_df, val_df, test_df])
    all_archetypes = set(combined["archetype"].unique().to_list())
    missing = REQUIRED_ARCHETYPES - all_archetypes
    assert not missing, f"Missing required archetypes in corpus: {missing}"

    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        split_archetypes = set(df["archetype"].unique().to_list())
        split_missing = REQUIRED_ARCHETYPES - split_archetypes
        assert not split_missing, f"Missing required archetypes in {name}: {split_missing}"


def test_zero_exact_and_near_duplicate_cross_split_leakage() -> None:
    train_df, val_df, test_df = _load_splits()

    train_hashes = set(train_df["text_hash"].to_list())
    val_hashes = set(val_df["text_hash"].to_list())
    test_hashes = set(test_df["text_hash"].to_list())

    # Exact deduplication within and across splits
    total_rows = train_df.height + val_df.height + test_df.height
    assert len(train_hashes | val_hashes | test_hashes) == total_rows, "Duplicate text_hash detected in corpus"
    assert len(train_hashes & val_hashes) == 0, "Exact text_hash leakage between train and val"
    assert len(train_hashes & test_hashes) == 0, "Exact text_hash leakage between train and test"
    assert len(val_hashes & test_hashes) == 0, "Exact text_hash leakage between val and test"

    # Cross-split near-duplicate TF-IDF cosine similarity check (< 0.88)
    def _texts(df: pl.DataFrame) -> list[str]:
        return [
            f"{row['title']} {row['description']}"
            for row in df.select(["title", "description"]).to_dicts()
        ]

    train_texts = _texts(train_df)
    val_texts = _texts(val_df)
    test_texts = _texts(test_df)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
    vectorizer.fit(train_texts + val_texts + test_texts)

    X_train = vectorizer.transform(train_texts)
    X_val = vectorizer.transform(val_texts)
    X_test = vectorizer.transform(test_texts)

    for pair_name, mat_a, mat_b in (
        ("train-val", X_train, X_val),
        ("train-test", X_train, X_test),
        ("val-test", X_val, X_test),
    ):
        sim = (mat_a @ mat_b.T).toarray()
        max_sim = float(np.max(sim)) if sim.size else 0.0
        n_leaks = int(np.sum(sim >= 0.88))
        assert n_leaks == 0, (
            f"Found {n_leaks} cross-split near-duplicate pairs >= 0.88 in {pair_name} (max_sim={max_sim:.4f})"
        )

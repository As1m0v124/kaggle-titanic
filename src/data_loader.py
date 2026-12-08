"""Data loading and Kaggle/OpenML schema alignment for the Titanic project.

Priority order:
1. Official Kaggle competition files: data/train.csv and data/test.csv
2. Cached OpenML Titanic (data_id=40945) 891/418 split: data/openml_*.csv
3. Download OpenML Titanic (data_id=40945), drop post-sinking leakage columns
   (boat, body, home.dest), align to exact Kaggle column names, and create a
   reproducible 891/418 stratified split mirroring Kaggle's dataset size.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedShuffleSplit

KAGGLE_FEATURE_COLS = [
    "PassengerId",
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
]
TARGET_COL = "Survived"


@dataclass
class TitanicDataset:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    source: str  # "kaggle_official" or "openml_40945_demo_split"
    holdout_labels: Optional[pd.Series] = None  # Only populated for OpenML blind check


def _clean_openml_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Convert OpenML titanic (ID 40945) into exact Kaggle schema without leakage."""
    rename_map = {
        "pclass": "Pclass",
        "survived": "Survived",
        "name": "Name",
        "sex": "Sex",
        "age": "Age",
        "sibsp": "SibSp",
        "parch": "Parch",
        "ticket": "Ticket",
        "fare": "Fare",
        "cabin": "Cabin",
        "embarked": "Embarked",
    }
    # Strictly drop post-sinking leakage columns: boat, body, home.dest
    keep_src = [c for c in rename_map if c in df.columns]
    cleaned = df[keep_src].rename(columns=rename_map).copy()

    # Replace '?' or empty strings with NaN (supports both pandas 2.x object and pandas 3.x str dtypes)
    for col in cleaned.columns:
        if (
            isinstance(cleaned[col].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(cleaned[col])
            or cleaned[col].dtype == object
        ):
            cleaned[col] = cleaned[col].astype("object").replace({"?": np.nan, "": np.nan})

    cleaned["Survived"] = pd.to_numeric(cleaned["Survived"], errors="raise").astype(int)
    cleaned["Pclass"] = pd.to_numeric(cleaned["Pclass"], errors="raise").astype(int)
    cleaned["SibSp"] = pd.to_numeric(cleaned["SibSp"], errors="raise").astype(int)
    cleaned["Parch"] = pd.to_numeric(cleaned["Parch"], errors="raise").astype(int)
    cleaned["Age"] = pd.to_numeric(cleaned["Age"], errors="coerce")
    cleaned["Fare"] = pd.to_numeric(cleaned["Fare"], errors="coerce")
    cleaned["Sex"] = cleaned["Sex"].astype(str).str.strip().str.lower()
    cleaned["Embarked"] = cleaned["Embarked"].where(cleaned["Embarked"].notna(), np.nan)

    return cleaned


def load_titanic_data(data_dir: Path, seed: int = 42) -> TitanicDataset:
    """Load official Kaggle CSVs if available; otherwise use OpenML 40945 split."""
    data_dir.mkdir(parents=True, exist_ok=True)
    kaggle_train = data_dir / "train.csv"
    kaggle_test = data_dir / "test.csv"

    if kaggle_train.exists() and kaggle_test.exists():
        train_df = pd.read_csv(kaggle_train)
        test_df = pd.read_csv(kaggle_test)
        return TitanicDataset(
            train_df=train_df,
            test_df=test_df,
            source="kaggle_official",
            holdout_labels=None,
        )

    openml_train = data_dir / "openml_train.csv"
    openml_test = data_dir / "openml_test.csv"
    openml_test_y = data_dir / "openml_test_labels.csv"

    if openml_train.exists() and openml_test.exists() and openml_test_y.exists():
        train_df = pd.read_csv(openml_train)
        test_df = pd.read_csv(openml_test)
        holdout_y = pd.read_csv(openml_test_y)[TARGET_COL]
        return TitanicDataset(
            train_df=train_df,
            test_df=test_df,
            source="openml_40945_demo_split",
            holdout_labels=holdout_y,
        )

    print("Official data/train.csv & data/test.csv not found.")
    print("Fetching public OpenML Titanic dataset (data_id=40945, Vanderbilt manifest)...")
    bunch = fetch_openml(data_id=40945, as_frame=True, parser="liac-arff")
    raw_df = bunch.frame.copy()
    if "survived" not in raw_df.columns and bunch.target is not None:
        raw_df["survived"] = bunch.target

    full_df = _clean_openml_dataframe(raw_df)

    # Mirror Kaggle's exact split sizes: 891 train / 418 test (total 1309)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=418, random_state=seed)
    train_idx, test_idx = next(splitter.split(full_df, full_df[TARGET_COL]))

    train_df = full_df.iloc[train_idx].reset_index(drop=True)
    test_full = full_df.iloc[test_idx].reset_index(drop=True)

    train_df.insert(0, "PassengerId", np.arange(1, len(train_df) + 1))
    test_full.insert(0, "PassengerId", np.arange(len(train_df) + 1, len(full_df) + 1))

    # Reorder to exact Kaggle schema
    train_cols = ["PassengerId", TARGET_COL] + [c for c in KAGGLE_FEATURE_COLS if c != "PassengerId"]
    train_df = train_df[train_cols]
    holdout_labels = test_full[TARGET_COL].copy()
    test_df = test_full[KAGGLE_FEATURE_COLS].copy()

    train_df.to_csv(openml_train, index=False)
    test_df.to_csv(openml_test, index=False)
    pd.DataFrame({"PassengerId": test_df["PassengerId"], TARGET_COL: holdout_labels}).to_csv(
        openml_test_y, index=False
    )

    return TitanicDataset(
        train_df=train_df,
        test_df=test_df,
        source="openml_40945_demo_split",
        holdout_labels=holdout_labels,
    )

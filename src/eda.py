"""Exploratory Data Analysis (EDA) for the Kaggle Titanic dataset.

Produces quantitative summaries (dict + printed tables) and saves publication-grade
charts to outputs/figures/ using only the training set for target statistics
(never peeking at holdout labels).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _extract_title_for_eda(name_series: pd.Series) -> pd.Series:
    raw = name_series.fillna("").astype(str).str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    mapping = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
        "Lady": "Rare",
        "the Countess": "Rare",
        "Countess": "Rare",
        "Dona": "Rare",
        "Capt": "Rare",
        "Col": "Rare",
        "Don": "Rare",
        "Dr": "Rare",
        "Major": "Rare",
        "Rev": "Rare",
        "Sir": "Rare",
        "Jonkheer": "Rare",
    }
    mapped = raw.replace(mapping)
    return mapped.where(mapped.isin(["Mr", "Miss", "Mrs", "Master", "Rare"]), "Rare")


def run_eda(train_df: pd.DataFrame, test_df: pd.DataFrame, fig_dir: Path) -> dict[str, Any]:
    """Run comprehensive EDA on train_df (and feature-only checks on test_df)."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = train_df.copy()
    df["Title"] = _extract_title_for_eda(df["Name"])
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df["Deck"] = df["Cabin"].fillna("U").astype(str).str[0]
    df["Deck"] = df["Deck"].replace({"T": "A"})

    # Missing value summary
    feature_cols = [c for c in test_df.columns if c != "PassengerId"]
    missing_train = (train_df[feature_cols].isna().mean() * 100).round(2)
    missing_test = (test_df[feature_cols].isna().mean() * 100).round(2)
    missing_summary = pd.DataFrame(
        {"train_missing_%": missing_train, "test_missing_%": missing_test}
    )

    overall_survival = float(df["Survived"].mean())
    sex_survival = df.groupby("Sex")["Survived"].agg(["count", "mean"]).to_dict("index")
    pclass_survival = df.groupby("Pclass")["Survived"].agg(["count", "mean"]).to_dict("index")
    sex_pclass_survival = (
        df.groupby(["Sex", "Pclass"])["Survived"].mean().unstack().round(4).to_dict()
    )
    title_survival = df.groupby("Title")["Survived"].agg(["count", "mean"]).to_dict("index")
    cabin_survival = df.groupby("HasCabin")["Survived"].agg(["count", "mean"]).to_dict("index")
    family_survival = df.groupby("FamilySize")["Survived"].agg(["count", "mean"]).to_dict("index")

    # Figure 1: Missing values + Core Sex & Pclass survival
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    miss_plot = missing_summary[(missing_summary["train_missing_%"] > 0) | (missing_summary["test_missing_%"] > 0)]
    if len(miss_plot) > 0:
        miss_plot.plot(kind="bar", ax=axes[0], color=["#4C72B0", "#DD8452"])
        axes[0].set_title("Missing Values (%) - Train vs Test")
        axes[0].set_ylabel("Missing %")
        axes[0].tick_params(axis="x", rotation=30)
    else:
        axes[0].text(0.5, 0.5, "No Missing Values", ha="center", va="center")

    sns.barplot(data=df, x="Pclass", y="Survived", hue="Sex", ax=axes[1], palette="Set2", errorbar=None)
    axes[1].set_title("Survival Rate by Pclass & Sex")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Survival Rate")

    sns.histplot(
        data=df.dropna(subset=["Age"]),
        x="Age",
        hue="Survived",
        bins=25,
        kde=True,
        stat="density",
        common_norm=False,
        ax=axes[2],
        palette={0: "#C44E52", 1: "#55A868"},
    )
    axes[2].set_title("Age Distribution by Survival")

    plt.tight_layout()
    fig.savefig(fig_dir / "01_eda_overview.png", dpi=150)
    plt.close(fig)

    # Figure 2: Engineered domain signals (Title, FamilySize, Deck, LogFare)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

    title_order = ["Mrs", "Miss", "Master", "Rare", "Mr"]
    sns.barplot(
        data=df, x="Title", y="Survived", order=title_order, ax=axes[0, 0], color="#4C72B0", errorbar=None
    )
    axes[0, 0].set_title("Survival Rate by Extracted Title")
    axes[0, 0].set_ylim(0, 1.05)

    fam_df = df.copy()
    fam_df["FamBin"] = fam_df["FamilySize"].clip(upper=7)
    sns.barplot(data=fam_df, x="FamBin", y="Survived", ax=axes[0, 1], color="#55A868", errorbar=None)
    axes[0, 1].set_title("Survival Rate by FamilySize (7 = 7+)")
    axes[0, 1].set_ylim(0, 1.05)

    deck_order = ["B", "D", "E", "C", "F", "A", "G", "U"]
    deck_order = [d for d in deck_order if d in df["Deck"].unique()]
    sns.barplot(
        data=df, x="Deck", y="Survived", order=deck_order, ax=axes[1, 0], color="#8172B3", errorbar=None
    )
    axes[1, 0].set_title("Survival Rate by Cabin Deck (U = Unknown)")
    axes[1, 0].set_ylim(0, 1.05)

    fare_df = df.dropna(subset=["Fare"]).copy()
    fare_df["LogFare"] = np.log1p(fare_df["Fare"])
    sns.kdeplot(
        data=fare_df,
        x="LogFare",
        hue="Survived",
        fill=True,
        common_norm=False,
        ax=axes[1, 1],
        palette={0: "#C44E52", 1: "#55A868"},
    )
    axes[1, 1].set_title("Log(1 + Fare) Distribution by Survival")

    plt.tight_layout()
    fig.savefig(fig_dir / "02_eda_domain_signals.png", dpi=150)
    plt.close(fig)

    summary = {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "overall_survival_rate": round(overall_survival, 4),
        "missing_summary": missing_summary.to_dict("index"),
        "sex_survival": sex_survival,
        "pclass_survival": pclass_survival,
        "sex_pclass_survival": sex_pclass_survival,
        "title_survival": title_survival,
        "cabin_survival": cabin_survival,
        "family_survival": family_survival,
    }
    return summary

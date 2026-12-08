"""Side-by-side empirical comparison: Traditional Probability Theory vs Machine Learning on Titanic.

Evaluates all methods under identical 3x10 Repeated Stratified K-Fold splits using:
- Accuracy (decision quality)
- ROC-AUC (probability ranking quality)
- Log-Loss & Brier Score (probability calibration quality)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import TARGET_COL, load_titanic_data
from src.features import build_basic_preprocessor, build_engineered_feature_pipeline


class EmpiricalContingencyTableClassifier(ClassifierMixin, BaseEstimator):
    """Textbook empirical conditional probability table: P_hat(Y=1 | discrete cells).

    No parametric model, no feature interpolation — purely empirical frequency count
    per exact feature combination cell, falling back to global prior only when n_cell == 0.
    """

    def __init__(self, mode: str = "sex_pclass"):
        self.mode = mode

    def _make_keys(self, X: pd.DataFrame) -> pd.Series:
        sex = X["Sex"].fillna("male").astype(str).str.lower()
        if self.mode == "sex":
            return sex
        pclass = X["Pclass"].astype(int).astype(str)
        if self.mode == "sex_pclass":
            return sex + "|" + pclass
        if self.mode == "high_dim_6vars":
            age = pd.to_numeric(X["Age"], errors="coerce")
            age_bin = pd.cut(age, bins=[-1, 12, 25, 45, 120], labels=["child", "young", "adult", "senior"])
            age_str = age_bin.astype("object").fillna("missing").astype(str)
            fam = X["SibSp"].fillna(0).astype(int) + X["Parch"].fillna(0).astype(int) + 1
            fam_cat = pd.cut(fam, bins=[0, 1, 4, 20], labels=["alone", "small", "large"]).astype(str)
            has_cabin = X["Cabin"].notna().astype(int).astype(str)
            emb = X["Embarked"].fillna("M").astype(str)
            return sex + "|" + pclass + "|" + age_str + "|" + fam_cat + "|" + has_cabin + "|" + emb
        raise ValueError(f"Unknown mode: {self.mode}")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "EmpiricalContingencyTableClassifier":
        self.classes_ = np.array([0, 1])
        y_arr = np.asarray(y, dtype=float)
        self.prior_ = float(np.mean(y_arr))
        keys = self._make_keys(X)
        df = pd.DataFrame({"k": keys.values, "y": y_arr})
        agg = df.groupby("k")["y"].agg(["mean", "count"])
        self.cell_prob_ = agg["mean"].to_dict()
        self.cell_count_ = agg["count"].to_dict()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        keys = self._make_keys(X)
        # Clip away from exact 0/1 by 1e-4 only so log_loss is finite (shows extreme overconfidence)
        p1 = np.array(
            [np.clip(self.cell_prob_.get(k, self.prior_), 1e-4, 1.0 - 1e-4) for k in keys],
            dtype=float,
        )
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def measure_high_dim_sparsity(X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Measure how many cells are empty or sparse (n <= 2) in the 6-variable empirical table."""
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    unseen_rates, tiny_rates, active_cells = [], [], []
    for tr_idx, va_idx in skf.split(X, y):
        clf = EmpiricalContingencyTableClassifier(mode="high_dim_6vars")
        clf.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        va_keys = clf._make_keys(X.iloc[va_idx])
        counts = np.array([clf.cell_count_.get(k, 0) for k in va_keys])
        unseen_rates.append(float(np.mean(counts == 0)))
        tiny_rates.append(float(np.mean((counts > 0) & (counts <= 2))))
        active_cells.append(len(clf.cell_count_))
    # Theoretical combinations: Sex(2) x Pclass(3) x AgeBin(5 incl missing) x Fam(3) x Cabin(2) x Embarked(3) = 540
    return {
        "theoretical_cells": 2 * 3 * 5 * 3 * 2 * 3,
        "observed_cells_mean": float(np.mean(active_cells)),
        "val_unseen_cell_%": float(np.mean(unseen_rates) * 100),
        "val_tiny_cell_1to2_%": float(np.mean(tiny_rates) * 100),
    }


def _fe_pipe(clf: BaseEstimator, use_group: bool, scale: bool) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_engineered_feature_pipeline(use_group_survival=use_group, scale_numeric=scale)),
            ("clf", clf),
        ]
    )


def main() -> None:
    dataset = load_titanic_data(PROJECT_ROOT / "data")
    X_train = dataset.train_df.drop(columns=[TARGET_COL]).copy()
    y_train = dataset.train_df[TARGET_COL].astype(int).copy()
    X_test = dataset.test_df.copy()
    y_holdout = dataset.holdout_labels.astype(int).values if dataset.holdout_labels is not None else None

    sparsity = measure_high_dim_sparsity(X_train, y_train)
    print("=== High-Dim 6-Variable Contingency Table Sparsity (10-Fold Avg) ===")
    for k, v in sparsity.items():
        print(f"  {k}: {v:.2f}")

    models = [
        ("Traditional Prob", "1D Freq Table: P(Y|Sex)", EmpiricalContingencyTableClassifier("sex")),
        ("Traditional Prob", "2D Freq Table: P(Y|Sex, Pclass)", EmpiricalContingencyTableClassifier("sex_pclass")),
        ("Traditional Prob", "6D Freq Table (Empirical, No Smooth)", EmpiricalContingencyTableClassifier("high_dim_6vars")),
        (
            "Traditional Prob",
            "Naive Bayes (Raw 7 cols)",
            Pipeline([("prep", build_basic_preprocessor(scale_numeric=False)), ("clf", GaussianNB())]),
        ),
        (
            "Traditional Prob",
            "Naive Bayes (Domain FE)",
            _fe_pipe(GaussianNB(), use_group=False, scale=False),
        ),
        (
            "ML (Linear MAP)",
            "LogisticRegression (Raw 7 cols)",
            Pipeline([("prep", build_basic_preprocessor(scale_numeric=True)), ("clf", LogisticRegression(C=1.0, max_iter=1000))]),
        ),
        (
            "ML (Linear MAP)",
            "LogisticRegression (Domain FE)",
            _fe_pipe(LogisticRegression(C=0.4, max_iter=1000), use_group=False, scale=True),
        ),
        (
            "ML (Tree)",
            "HistGradientBoosting (Domain FE)",
            _fe_pipe(
                HistGradientBoostingClassifier(
                    max_iter=150, learning_rate=0.04, max_depth=3, max_leaf_nodes=8, min_samples_leaf=15, l2_regularization=2.0, random_state=42
                ),
                use_group=False,
                scale=False,
            ),
        ),
        (
            "ML + Bayes Group",
            "LogisticRegression (FE+Group)",
            _fe_pipe(LogisticRegression(C=0.4, max_iter=1000), use_group=True, scale=True),
        ),
        (
            "ML + Bayes Group",
            "Calibrated SVC RBF (FE+Group)",
            _fe_pipe(
                CalibratedClassifierCV(SVC(C=1.2, gamma="scale", kernel="rbf", random_state=42), cv=5, ensemble=False),
                use_group=True,
                scale=True,
            ),
        ),
        (
            "ML + Bayes Group",
            "Stacking Ensemble (FE+Group)",
            StackingClassifier(
                estimators=[
                    ("lr", _fe_pipe(LogisticRegression(C=0.4, max_iter=1000), use_group=True, scale=True)),
                    (
                        "svc",
                        _fe_pipe(
                            CalibratedClassifierCV(SVC(C=1.2, gamma="scale", kernel="rbf", random_state=42), cv=5, ensemble=False),
                            use_group=True,
                            scale=True,
                        ),
                    ),
                    (
                        "rf",
                        _fe_pipe(
                            RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=42, n_jobs=1),
                            use_group=True,
                            scale=False,
                        ),
                    ),
                    (
                        "hgbdt",
                        _fe_pipe(
                            HistGradientBoostingClassifier(
                                max_iter=150, learning_rate=0.04, max_depth=3, max_leaf_nodes=8, min_samples_leaf=15, l2_regularization=2.0, random_state=42
                            ),
                            use_group=True,
                            scale=False,
                        ),
                    ),
                ],
                final_estimator=LogisticRegression(C=0.3, max_iter=1000),
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                n_jobs=1,
            ),
        ),
    ]

    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)
    scoring = {
        "acc": "accuracy",
        "auc": "roc_auc",
        "logloss": "neg_log_loss",
        "brier": "neg_brier_score",
    }

    print("\n=== 3x10 Repeated Stratified CV: Traditional Probability vs ML ===")
    header = f"{'Category':17s} | {'Method':37s} | {'CV Acc':7s} | {'AUC':6s} | {'LogLoss':7s} | {'Brier':6s} | {'TrainAcc':8s} | {'HoldoutAcc':10s}"
    print(header)
    print("-" * len(header))

    for cat, name, model in models:
        res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1, return_train_score=True)
        cv_acc = float(np.mean(res["test_acc"]))
        cv_auc = float(np.mean(res["test_auc"]))
        cv_ll = float(-np.mean(res["test_logloss"]))
        cv_brier = float(-np.mean(res["test_brier"]))
        tr_acc = float(np.mean(res["train_acc"]))

        ho_str = "N/A"
        if y_holdout is not None:
            model.fit(X_train, y_train)
            ho_pred = model.predict(X_test)
            ho_acc = float(accuracy_score(y_holdout, ho_pred))
            ho_str = f"{ho_acc:.4f}"

        print(
            f"{cat:17s} | {name:37s} | {cv_acc:.4f}  | {cv_auc:.4f} | {cv_ll:7.4f} | {cv_brier:.4f} | {tr_acc:.4f}   | {ho_str}"
        )


if __name__ == "__main__":
    main()

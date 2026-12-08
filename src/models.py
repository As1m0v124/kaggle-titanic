"""Model definitions, cross-validation ablation harness, and ensembling for Titanic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.features import build_basic_preprocessor, build_engineered_feature_pipeline

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


class GenderRuleClassifier(ClassifierMixin, BaseEstimator):
    """Benchmark rule matching Kaggle's gender_submission.csv (female -> 1, male -> 0)."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GenderRuleClassifier":
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (X["Sex"].astype(str).str.lower() == "female").astype(int).to_numpy()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p1 = np.where(X["Sex"].astype(str).str.lower() == "female", 0.75, 0.20)
        return np.column_stack([1.0 - p1, p1])


@dataclass
class ExperimentSpec:
    stage: str
    name: str
    feature_set: str
    builder: Callable[[], BaseEstimator]


def _make_fe_pipe(estimator: BaseEstimator, use_group_survival: bool, scale_numeric: bool = True) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "prep",
                build_engineered_feature_pipeline(
                    use_group_survival=use_group_survival,
                    scale_numeric=scale_numeric,
                    group_smoothing=2.0,
                ),
            ),
            ("clf", estimator),
        ]
    )


def _build_base_models(use_group_survival: bool) -> list[tuple[str, Pipeline]]:
    models: list[tuple[str, Pipeline]] = [
        (
            "lr",
            _make_fe_pipe(
                LogisticRegression(C=0.4, max_iter=1000, random_state=42),
                use_group_survival=use_group_survival,
                scale_numeric=True,
            ),
        ),
        (
            "svc",
            _make_fe_pipe(
                CalibratedClassifierCV(
                    SVC(C=1.2, gamma="scale", kernel="rbf", random_state=42),
                    cv=5,
                    ensemble=False,
                ),
                use_group_survival=use_group_survival,
                scale_numeric=True,
            ),
        ),
        (
            "rf",
            _make_fe_pipe(
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=6,
                    min_samples_leaf=3,
                    max_features="sqrt",
                    random_state=42,
                    n_jobs=1,
                ),
                use_group_survival=use_group_survival,
                scale_numeric=False,
            ),
        ),
        (
            "et",
            _make_fe_pipe(
                ExtraTreesClassifier(
                    n_estimators=300,
                    max_depth=7,
                    min_samples_leaf=3,
                    max_features="sqrt",
                    random_state=42,
                    n_jobs=1,
                ),
                use_group_survival=use_group_survival,
                scale_numeric=False,
            ),
        ),
        (
            "gbdt",
            _make_fe_pipe(
                GradientBoostingClassifier(
                    n_estimators=120,
                    learning_rate=0.04,
                    max_depth=3,
                    min_samples_leaf=8,
                    subsample=0.8,
                    random_state=42,
                ),
                use_group_survival=use_group_survival,
                scale_numeric=False,
            ),
        ),
        (
            "hgbdt",
            _make_fe_pipe(
                HistGradientBoostingClassifier(
                    max_iter=150,
                    learning_rate=0.04,
                    max_depth=3,
                    max_leaf_nodes=8,
                    min_samples_leaf=15,
                    l2_regularization=2.0,
                    random_state=42,
                ),
                use_group_survival=use_group_survival,
                scale_numeric=False,
            ),
        ),
    ]

    if HAS_LGBM:
        models.append(
            (
                "lgbm",
                _make_fe_pipe(
                    LGBMClassifier(
                        n_estimators=120,
                        learning_rate=0.04,
                        num_leaves=8,
                        max_depth=3,
                        min_child_samples=15,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.75,
                        reg_alpha=0.5,
                        reg_lambda=2.0,
                        random_state=42,
                        verbose=-1,
                        n_jobs=1,
                    ),
                    use_group_survival=use_group_survival,
                    scale_numeric=False,
                ),
            )
        )

    if HAS_XGB:
        models.append(
            (
                "xgb",
                _make_fe_pipe(
                    XGBClassifier(
                        n_estimators=120,
                        learning_rate=0.04,
                        max_depth=3,
                        min_child_weight=5,
                        subsample=0.8,
                        colsample_bytree=0.75,
                        reg_alpha=0.5,
                        reg_lambda=2.0,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=1,
                    ),
                    use_group_survival=use_group_survival,
                    scale_numeric=False,
                ),
            )
        )

    return models


def _build_voting_ensemble(use_group_survival: bool) -> VotingClassifier:
    base_dict = dict(_build_base_models(use_group_survival))
    chosen = [
        ("lr", base_dict["lr"]),
        ("svc", base_dict["svc"]),
        ("rf", base_dict["rf"]),
        ("hgbdt", base_dict["hgbdt"]),
    ]
    if "lgbm" in base_dict:
        chosen.append(("lgbm", base_dict["lgbm"]))
    if "xgb" in base_dict:
        chosen.append(("xgb", base_dict["xgb"]))
    else:
        chosen.append(("gbdt", base_dict["gbdt"]))
    return VotingClassifier(estimators=chosen, voting="soft", n_jobs=1)


def _build_stacking_ensemble(use_group_survival: bool) -> StackingClassifier:
    base_dict = dict(_build_base_models(use_group_survival))
    chosen = [
        ("lr", base_dict["lr"]),
        ("svc", base_dict["svc"]),
        ("rf", base_dict["rf"]),
        ("hgbdt", base_dict["hgbdt"]),
    ]
    if "lgbm" in base_dict:
        chosen.append(("lgbm", base_dict["lgbm"]))
    if "xgb" in base_dict:
        chosen.append(("xgb", base_dict["xgb"]))
    else:
        chosen.append(("gbdt", base_dict["gbdt"]))
    return StackingClassifier(
        estimators=chosen,
        final_estimator=LogisticRegression(C=0.3, max_iter=1000, random_state=42),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=1,
    )


def get_experiment_suite() -> list[ExperimentSpec]:
    """Ordered ablation ladder from rule baseline -> raw ML -> FE -> GroupSurv -> Ensembles."""
    specs: list[ExperimentSpec] = [
        ExperimentSpec(
            stage="Stage 0: Rule Baseline",
            name="Gender Rule (female=1)",
            feature_set="Sex only",
            builder=lambda: GenderRuleClassifier(),
        ),
        ExperimentSpec(
            stage="Stage 1: Raw Baseline",
            name="Basic + LogisticRegression",
            feature_set="Raw (7 cols)",
            builder=lambda: Pipeline(
                [
                    ("prep", build_basic_preprocessor(scale_numeric=True)),
                    ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
                ]
            ),
        ),
        ExperimentSpec(
            stage="Stage 1: Raw Baseline",
            name="Basic + RandomForest",
            feature_set="Raw (7 cols)",
            builder=lambda: Pipeline(
                [
                    ("prep", build_basic_preprocessor(scale_numeric=False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=42, n_jobs=1
                        ),
                    ),
                ]
            ),
        ),
    ]

    # Stage 2: Domain FE across diverse model families
    label_map = {
        "lr": "LogisticRegression",
        "svc": "SVC (RBF)",
        "rf": "RandomForest",
        "et": "ExtraTrees",
        "gbdt": "GradientBoosting",
        "hgbdt": "HistGradientBoosting",
        "lgbm": "LightGBM",
        "xgb": "XGBoost",
    }
    for key, _ in _build_base_models(use_group_survival=False):
        specs.append(
            ExperimentSpec(
                stage="Stage 2: Domain FE",
                name=f"FE + {label_map[key]}",
                feature_set="Domain FE",
                builder=(lambda k=key: dict(_build_base_models(use_group_survival=False))[k]),
            )
        )

    # Stage 3: Domain FE + Fold-Safe Group Survival (controlled comparison)
    for key in ["lr", "svc", "rf", "hgbdt", "lgbm", "xgb"]:
        if key == "lgbm" and not HAS_LGBM:
            continue
        if key == "xgb" and not HAS_XGB:
            continue
        specs.append(
            ExperimentSpec(
                stage="Stage 3: FE + GroupSurv",
                name=f"FE+Group + {label_map[key]}",
                feature_set="Domain FE + LOO Group",
                builder=(lambda k=key: dict(_build_base_models(use_group_survival=True))[k]),
            )
        )

    # Stage 4: Ensembles (both with and without group survival)
    specs.extend(
        [
            ExperimentSpec(
                stage="Stage 4: Ensembling",
                name="FE + SoftVoting Ensemble",
                feature_set="Domain FE",
                builder=lambda: _build_voting_ensemble(use_group_survival=False),
            ),
            ExperimentSpec(
                stage="Stage 4: Ensembling",
                name="FE+Group + SoftVoting Ensemble",
                feature_set="Domain FE + LOO Group",
                builder=lambda: _build_voting_ensemble(use_group_survival=True),
            ),
            ExperimentSpec(
                stage="Stage 4: Ensembling",
                name="FE + Stacking Ensemble",
                feature_set="Domain FE",
                builder=lambda: _build_stacking_ensemble(use_group_survival=False),
            ),
            ExperimentSpec(
                stage="Stage 4: Ensembling",
                name="FE+Group + Stacking Ensemble",
                feature_set="Domain FE + LOO Group",
                builder=lambda: _build_stacking_ensemble(use_group_survival=True),
            ),
        ]
    )
    return specs


def evaluate_experiments(
    X: pd.DataFrame,
    y: pd.Series,
    specs: list[ExperimentSpec],
    n_splits: int = 10,
    n_repeats: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate all experiments under identical RepeatedStratifiedKFold splits."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows: list[dict[str, Any]] = []

    for spec in specs:
        model = spec.builder()
        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring={"acc": "accuracy", "auc": "roc_auc"},
            n_jobs=-1,
            return_train_score=True,
        )
        train_acc = float(np.mean(scores["train_acc"]))
        val_acc = float(np.mean(scores["test_acc"]))
        val_acc_std = float(np.std(scores["test_acc"]))
        val_auc = float(np.mean(scores["test_auc"]))
        gap = train_acc - val_acc

        rows.append(
            {
                "stage": spec.stage,
                "name": spec.name,
                "feature_set": spec.feature_set,
                "cv_acc_mean": val_acc,
                "cv_acc_std": val_acc_std,
                "cv_auc_mean": val_auc,
                "train_acc_mean": train_acc,
                "overfit_gap": gap,
            }
        )
        print(
            f"[{spec.stage:23s}] {spec.name:32s} | "
            f"CV Acc: {val_acc:.4f} +/- {val_acc_std:.4f} | "
            f"AUC: {val_auc:.4f} | Train: {train_acc:.4f} (Gap: {gap:+.4f})"
        )

    return pd.DataFrame(rows)


def compute_oof_diagnostics(
    X: pd.DataFrame,
    y: pd.Series,
    model_builder: Callable[[], BaseEstimator],
    n_splits: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 10-fold out-of-fold predictions and subgroup error analysis."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_proba = np.zeros(len(X), dtype=float)
    oof_pred = np.zeros(len(X), dtype=int)

    for tr_idx, va_idx in skf.split(X, y):
        model = model_builder()
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        probs = model.predict_proba(X.iloc[va_idx])[:, 1]
        oof_proba[va_idx] = probs
        oof_pred[va_idx] = (probs >= 0.5).astype(int)

    oof_acc = float(accuracy_score(y, oof_pred))
    oof_auc = float(roc_auc_score(y, oof_proba))

    diag_df = X[["Sex", "Pclass"]].copy()
    diag_df["y_true"] = y.values
    diag_df["y_pred"] = oof_pred
    diag_df["y_proba"] = oof_proba
    diag_df["correct"] = (diag_df["y_true"] == diag_df["y_pred"]).astype(int)

    subgroup = (
        diag_df.groupby(["Sex", "Pclass"])
        .agg(
            n=("y_true", "count"),
            actual_surv=("y_true", "mean"),
            pred_surv=("y_pred", "mean"),
            accuracy=("correct", "mean"),
            errors=("correct", lambda s: int((1 - s).sum())),
        )
        .reset_index()
    )

    tp = int(((diag_df["y_true"] == 1) & (diag_df["y_pred"] == 1)).sum())
    tn = int(((diag_df["y_true"] == 0) & (diag_df["y_pred"] == 0)).sum())
    fp = int(((diag_df["y_true"] == 0) & (diag_df["y_pred"] == 1)).sum())
    fn = int(((diag_df["y_true"] == 1) & (diag_df["y_pred"] == 0)).sum())

    return {
        "oof_acc": oof_acc,
        "oof_auc": oof_auc,
        "confusion": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        "subgroup_table": subgroup,
        "oof_proba": oof_proba,
        "oof_pred": oof_pred,
    }

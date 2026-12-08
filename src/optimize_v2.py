"""V2 Optimization: Compact low-variance features + Gated Woman-Child Group Calibration.

Directly addresses the 3 root causes discovered in our V1 CV-vs-LB diagnostic:
1. Feature bloat & spurious proxies (removed HasParentheses, NameLength, TicketPrefix,
   Title_Pclass, CabinCount -> cut ~74 sparse cols down to ~22 clean high-signal features).
2. Unlabeled manifest group-size correction for FarePerPerson (eliminates train/test shift
   in TicketGroupSize without touching any labels).
3. Decoupled Gated Woman-Child Group adjustment (strictly fold-safe):
   - Base ensemble uses ZERO target encoding -> preserves strong GroupKFold generalization.
   - Woman-Child group survival ONLY adjusts Women & Boys (female / Master), NEVER adult men.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import clean_ticket_key, extract_surname, extract_title

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


class CompactTitanicTransformer(BaseEstimator, TransformerMixin):
    """Compact, low-variance domain feature transformer (zero target encoding, no spurious text proxies)."""

    def __init__(self, manifest_ticket_counts: Optional[dict[str, int]] = None):
        # Optional unlabeled manifest ticket counts (uses ZERO labels; fixes train/test FarePerPerson shift)
        self.manifest_ticket_counts = manifest_ticket_counts

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "CompactTitanicTransformer":
        df = X.copy()
        title = extract_title(df["Name"])
        df["_Title"] = title

        self.global_age_median_ = float(df["Age"].median())
        self.title_age_medians_ = df.groupby("_Title")["Age"].median().to_dict()
        self.title_pclass_age_medians_ = df.groupby(["_Title", "Pclass"])["Age"].median().to_dict()

        self.global_fare_median_ = float(df["Fare"].median())
        self.pclass_fare_medians_ = df.groupby("Pclass")["Fare"].median().to_dict()

        emb_modes = df["Embarked"].dropna().mode()
        self.embarked_mode_ = str(emb_modes.iloc[0]) if len(emb_modes) > 0 else "S"

        if self.manifest_ticket_counts is not None:
            self.ticket_counts_ = dict(self.manifest_ticket_counts)
        else:
            self.ticket_counts_ = clean_ticket_key(df["Ticket"]).value_counts().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        out = pd.DataFrame(index=df.index)

        title = extract_title(df["Name"])
        sex = df["Sex"].fillna("male").astype(str).str.strip().str.lower()
        pclass = df["Pclass"].astype(int)
        sibsp = df["SibSp"].fillna(0).astype(int)
        parch = df["Parch"].fillna(0).astype(int)
        embarked = df["Embarked"].fillna(self.embarked_mode_).astype(str).str.strip()

        # Hierarchical Age imputation
        age_tp = pd.Series(
            [self.title_pclass_age_medians_.get((t, pc), np.nan) for t, pc in zip(title, pclass)],
            index=df.index,
            dtype=float,
        )
        age_t = title.map(self.title_age_medians_).astype(float)
        age = df["Age"].astype(float).fillna(age_tp).fillna(age_t).fillna(self.global_age_median_)

        # Fare imputation
        fare_pc = pclass.map(self.pclass_fare_medians_).astype(float)
        fare = df["Fare"].astype(float).fillna(fare_pc).fillna(self.global_fare_median_).clip(lower=0.0)

        family_size = sibsp + parch + 1
        ticket_keys = clean_ticket_key(df["Ticket"])
        ticket_freq = ticket_keys.map(lambda k: self.ticket_counts_.get(k, 1)).astype(int)
        group_size = np.maximum(family_size, ticket_freq)
        fare_per_person = fare / group_size

        family_cat = pd.cut(family_size, bins=[0, 1, 4, 20], labels=["Alone", "Small", "Large"]).astype(str)
        group_cat = pd.cut(group_size, bins=[0, 1, 4, 20], labels=["Solo", "SmallGrp", "LargeGrp"]).astype(str)

        has_cabin = df["Cabin"].notna().astype(int)

        # Clean compact numeric features (10)
        # Only set IsYoungChild=1 when Age is ACTUALLY observed <= 6 (avoid imputed Age triggering toddler boost)
        raw_age = df["Age"].astype(float)
        out["Pclass"] = pclass
        out["Age"] = age
        out["IsChild"] = (age <= 12.0).astype(int)
        out["IsYoungChild"] = (raw_age.notna() & (raw_age <= 6.0)).astype(int)
        out["FamilySize"] = family_size
        out["GroupSize"] = group_size
        out["IsAlone"] = (group_size == 1).astype(int)
        out["LogFarePerPerson"] = np.log1p(fare_per_person)
        out["LogFare"] = np.log1p(fare)
        out["HasCabin"] = has_cabin

        # Clean compact categorical features (6 -> ~20 one-hot cols)
        out["Sex"] = sex
        out["Title"] = title
        out["Embarked"] = embarked
        out["FamilyCategory"] = family_cat
        out["GroupCategory"] = group_cat
        out["Sex_Pclass"] = sex + "_" + pclass.astype(str)
        return out


COMPACT_NUM_COLS = [
    "Pclass",
    "Age",
    "IsChild",
    "IsYoungChild",
    "FamilySize",
    "GroupSize",
    "IsAlone",
    "LogFarePerPerson",
    "LogFare",
    "HasCabin",
]
COMPACT_CAT_COLS = [
    "Sex",
    "Title",
    "Embarked",
    "FamilyCategory",
    "GroupCategory",
    "Sex_Pclass",
]


def build_compact_preprocessor(
    scale_numeric: bool = True,
    manifest_ticket_counts: Optional[dict[str, int]] = None,
) -> Pipeline:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    col_tf = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), COMPACT_NUM_COLS),
            ("cat", Pipeline(cat_steps), COMPACT_CAT_COLS),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("fe", CompactTitanicTransformer(manifest_ticket_counts=manifest_ticket_counts)),
            ("prep", col_tf),
        ]
    )


class GatedWomanChildGroupClassifier(ClassifierMixin, BaseEstimator):
    """Decoupled two-stage model:
    Stage A: Clean base_estimator trained with ZERO target encoding (preserves GroupKFold generalization).
    Stage B: Strict Woman-Child Group adjustment learned ONLY on training fold:
      - Applies EXCLUSIVELY to Women & Boys (`Sex == 'female'` or `Title == 'Master'`).
      - NEVER touches adult men (fixes the Col. Astor / Mr. Compton bug).
      - Uses exact Ticket match (primary) or Surname+Pclass+Fare-bucket match (secondary).
      - In `mode='unanimous'`: flips 3rd-class women to 0 if ALL known WC peers in train died,
        and flips boys (`Master`) to 1 if ALL known WC peers in train survived (Chris Deotte rule).
      - In `mode='blend'`: smoothly blends base probability with Bayesian-smoothed WC group rate
        for women & boys who have >= 1 known WC peer in train.
    """

    def __init__(
        self,
        base_estimator: BaseEstimator,
        mode: str = "unanimous",
        blend_alpha: float = 0.5,
        smoothing: float = 1.0,
        min_peers_for_override: int = 1,
    ):
        self.base_estimator = base_estimator
        self.mode = mode
        self.blend_alpha = blend_alpha
        self.smoothing = smoothing
        self.min_peers_for_override = min_peers_for_override

    @staticmethod
    def _wc_keys(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sex = X["Sex"].fillna("male").astype(str).str.strip().str.lower().values
        title = extract_title(X["Name"]).values
        pclass = X["Pclass"].astype(int).values
        is_female = sex == "female"
        is_boy = title == "Master"
        is_wc = is_female | is_boy

        ticket_key = clean_ticket_key(X["Ticket"]).values
        surname = extract_surname(X["Name"]).values
        # Surname + Pclass + rounded Fare prevents false collisions of common surnames (Smith, Andersson)
        fare_round = np.round(pd.to_numeric(X["Fare"], errors="coerce").fillna(-1.0).values, 1)
        family_key = np.array([f"{s}_{pc}_{f}" for s, pc, f in zip(surname, pclass, fare_round)])
        return is_female, is_boy, is_wc, ticket_key, family_key

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GatedWomanChildGroupClassifier":
        self.classes_ = np.array([0, 1])
        self.base_ = clone(self.base_estimator)
        self.base_.fit(X, y)

        y_arr = np.asarray(y, dtype=float)
        is_female, is_boy, is_wc, ticket_key, family_key = self._wc_keys(X)
        wc_mask = is_wc
        self.wc_prior_ = float(y_arr[wc_mask].mean()) if wc_mask.any() else float(y_arr.mean())

        df_wc = pd.DataFrame(
            {
                "tk": ticket_key[wc_mask],
                "fk": family_key[wc_mask],
                "y": y_arr[wc_mask],
            }
        )
        self.tk_sum_ = df_wc.groupby("tk")["y"].sum().to_dict()
        self.tk_cnt_ = df_wc.groupby("tk")["y"].count().to_dict()
        self.fk_sum_ = df_wc.groupby("fk")["y"].sum().to_dict()
        self.fk_cnt_ = df_wc.groupby("fk")["y"].count().to_dict()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.base_.predict_proba(X)[:, 1].copy()
        is_female, is_boy, is_wc, ticket_key, family_key = self._wc_keys(X)
        pclass = X["Pclass"].astype(int).values

        for i in range(len(X)):
            # CRITICAL: NEVER modify adult men!
            if not is_wc[i]:
                continue

            tk = ticket_key[i]
            fk = family_key[i]
            if self.tk_cnt_.get(tk, 0) > 0:
                g_sum = self.tk_sum_[tk]
                g_cnt = self.tk_cnt_[tk]
            elif self.fk_cnt_.get(fk, 0) > 0:
                g_sum = self.fk_sum_[fk]
                g_cnt = self.fk_cnt_[fk]
            else:
                continue

            if self.mode == "unanimous":
                if g_cnt >= self.min_peers_for_override:
                    rate = g_sum / g_cnt
                    # Unanimous death among WC peers -> strong signal that this WC group perished
                    if rate == 0.0 and pclass[i] == 3:
                        proba[i] = min(proba[i], 0.12)
                    # Unanimous survival among WC peers -> strong signal that boy / 3rd-class woman survived
                    elif rate == 1.0 and (is_boy[i] or pclass[i] == 3):
                        proba[i] = max(proba[i], 0.88)
            elif self.mode == "blend":
                smooth_rate = (g_sum + self.smoothing * self.wc_prior_) / (g_cnt + self.smoothing)
                w = self.blend_alpha * (g_cnt / (g_cnt + 1.0))
                proba[i] = (1.0 - w) * proba[i] + w * smooth_rate

        proba = np.clip(proba, 1e-4, 1.0 - 1e-4)
        return np.column_stack([1.0 - proba, proba])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_compact_ensemble(manifest_ticket_counts: dict[str, int]) -> VotingClassifier:
    estimators = [
        (
            "lr",
            Pipeline(
                [
                    ("prep", build_compact_preprocessor(True, manifest_ticket_counts)),
                    ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
                ]
            ),
        ),
        (
            "svc",
            Pipeline(
                [
                    ("prep", build_compact_preprocessor(True, manifest_ticket_counts)),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            SVC(C=1.0, gamma="scale", kernel="rbf", random_state=42),
                            cv=5,
                            ensemble=False,
                        ),
                    ),
                ]
            ),
        ),
        (
            "rf",
            Pipeline(
                [
                    ("prep", build_compact_preprocessor(False, manifest_ticket_counts)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=400,
                            max_depth=5,
                            min_samples_leaf=3,
                            max_features="sqrt",
                            random_state=42,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
        ),
        (
            "et",
            Pipeline(
                [
                    ("prep", build_compact_preprocessor(False, manifest_ticket_counts)),
                    (
                        "clf",
                        ExtraTreesClassifier(
                            n_estimators=400,
                            max_depth=6,
                            min_samples_leaf=3,
                            max_features="sqrt",
                            random_state=42,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
        ),
        (
            "gbdt",
            Pipeline(
                [
                    ("prep", build_compact_preprocessor(False, manifest_ticket_counts)),
                    (
                        "clf",
                        GradientBoostingClassifier(
                            n_estimators=100,
                            learning_rate=0.04,
                            max_depth=3,
                            min_samples_leaf=10,
                            subsample=0.8,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
    ]
    if HAS_LGBM:
        estimators.append(
            (
                "lgbm",
                Pipeline(
                    [
                        ("prep", build_compact_preprocessor(False, manifest_ticket_counts)),
                        (
                            "clf",
                            LGBMClassifier(
                                n_estimators=100,
                                learning_rate=0.04,
                                num_leaves=7,
                                max_depth=3,
                                min_child_samples=18,
                                subsample=0.8,
                                subsample_freq=1,
                                colsample_bytree=0.8,
                                reg_alpha=0.5,
                                reg_lambda=2.0,
                                random_state=42,
                                verbose=-1,
                                n_jobs=1,
                            ),
                        ),
                    ]
                ),
            )
        )
    return VotingClassifier(estimators=estimators, voting="soft", n_jobs=1)


class PureWCGRuleClassifier(ClassifierMixin, BaseEstimator):
    """Interpretable Chris Deotte Woman-Child-Group (WCG) rule benchmark.

    Starts from Gender Rule (female=1, male=0) + Pclass 1/2 Master=1, then applies ONLY
    unanimous Woman-Child group survival evidence from the training fold:
    - Female whose WC peers in train all died -> 0
    - Boy (Master) whose WC peers in train all survived -> 1
    Zero complex ML parameters -> virtually zero risk of feature overfitting.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PureWCGRuleClassifier":
        self.classes_ = np.array([0, 1])
        y_arr = np.asarray(y, dtype=float)
        is_female, is_boy, is_wc, tk, fk = GatedWomanChildGroupClassifier._wc_keys(X)
        df = pd.DataFrame({"tk": tk[is_wc], "fk": fk[is_wc], "y": y_arr[is_wc]})
        self.tk_mean_ = df.groupby("tk")["y"].mean().to_dict()
        self.fk_mean_ = df.groupby("fk")["y"].mean().to_dict()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        is_female, is_boy, is_wc, tk, fk = GatedWomanChildGroupClassifier._wc_keys(X)
        pclass = X["Pclass"].astype(int).values
        p = np.where(is_female, 0.78, 0.16)
        # Pclass 1 & 2 boys had 100% survival in training data (12/12)
        p = np.where(is_boy & (pclass <= 2), 0.90, p)
        for i in range(len(X)):
            if not is_wc[i]:
                continue
            rate = self.tk_mean_.get(tk[i], self.fk_mean_.get(fk[i], np.nan))
            if not np.isnan(rate):
                if is_female[i] and rate == 0.0:
                    p[i] = 0.10
                elif is_boy[i] and rate == 1.0:
                    p[i] = 0.90
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class CompactPlusTransformer(CompactTitanicTransformer):
    """Compact V2 features + two domain interactions uncovered in train.csv error analysis:
    1. Sex_Pclass_Emb (captures Pclass 3 female Embarked S=37.5% vs C/Q=~70%)
    2. Title_Class (separates Master Pclass 1/2=100% from Master Pclass 3=39%)
    """

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = super().transform(X)
        out["Sex_Pclass_Emb"] = out["Sex"] + "_" + out["Pclass"].astype(str) + "_" + out["Embarked"]
        out["Title_Class"] = np.where(
            (out["Title"] == "Master") & (out["Pclass"] <= 2),
            "Master_12",
            np.where((out["Title"] == "Master") & (out["Pclass"] == 3), "Master_3", out["Title"]),
        )
        return out


def build_compact_plus_ensemble(manifest_ticket_counts: dict[str, int]) -> VotingClassifier:
    cat_cols = COMPACT_CAT_COLS + ["Sex_Pclass_Emb", "Title_Class"]

    def _prep(scale: bool) -> Pipeline:
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("scaler", StandardScaler()))
        col_tf = ColumnTransformer(
            transformers=[
                ("num", Pipeline(num_steps), COMPACT_NUM_COLS),
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    cat_cols,
                ),
            ],
            remainder="drop",
        )
        return Pipeline([("fe", CompactPlusTransformer(manifest_ticket_counts)), ("prep", col_tf)])

    estimators = [
        ("lr", Pipeline([("prep", _prep(True)), ("clf", LogisticRegression(C=0.4, max_iter=1000, random_state=42))])),
        (
            "svc",
            Pipeline(
                [
                    ("prep", _prep(True)),
                    ("clf", CalibratedClassifierCV(SVC(C=1.0, gamma="scale", kernel="rbf", random_state=42), cv=5, ensemble=False)),
                ]
            ),
        ),
        (
            "rf",
            Pipeline(
                [
                    ("prep", _prep(False)),
                    ("clf", RandomForestClassifier(n_estimators=400, max_depth=5, min_samples_leaf=3, max_features="sqrt", random_state=42, n_jobs=1)),
                ]
            ),
        ),
        (
            "et",
            Pipeline(
                [
                    ("prep", _prep(False)),
                    ("clf", ExtraTreesClassifier(n_estimators=400, max_depth=6, min_samples_leaf=3, max_features="sqrt", random_state=42, n_jobs=1)),
                ]
            ),
        ),
        (
            "gbdt",
            Pipeline(
                [
                    ("prep", _prep(False)),
                    ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=0.04, max_depth=3, min_samples_leaf=10, subsample=0.8, random_state=42)),
                ]
            ),
        ),
    ]
    if HAS_LGBM:
        estimators.append(
            (
                "lgbm",
                Pipeline(
                    [
                        ("prep", _prep(False)),
                        (
                            "clf",
                            LGBMClassifier(
                                n_estimators=100,
                                learning_rate=0.04,
                                num_leaves=7,
                                max_depth=3,
                                min_child_samples=18,
                                subsample=0.8,
                                subsample_freq=1,
                                colsample_bytree=0.8,
                                reg_alpha=0.5,
                                reg_lambda=2.0,
                                random_state=42,
                                verbose=-1,
                                n_jobs=1,
                            ),
                        ),
                    ]
                ),
            )
        )
    return VotingClassifier(estimators=estimators, voting="soft", n_jobs=1)


def main() -> None:
    tr = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    te = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")
    gs = pd.read_csv(PROJECT_ROOT / "data" / "gender_submission.csv")
    v1_sub = pd.read_csv(PROJECT_ROOT / "outputs" / "submission.csv")

    X_tr = tr.drop(columns=["Survived"]).copy()
    y_tr = tr["Survived"].astype(int).copy()

    # Unlabeled passenger manifest ticket counts (ZERO label info!)
    all_tickets = pd.concat([clean_ticket_key(tr["Ticket"]), clean_ticket_key(te["Ticket"])])
    manifest_ticket_counts = all_tickets.value_counts().to_dict()

    prep_check = build_compact_preprocessor(True, manifest_ticket_counts)
    dim = prep_check.fit_transform(X_tr, y_tr).shape[1]
    print(f"Compact V2 encoded dimensionality: {dim} features (down from 74 in V1!)")

    base_ens = build_compact_ensemble(manifest_ticket_counts)
    plus_ens = build_compact_plus_ensemble(manifest_ticket_counts)
    candidates = [
        ("Ref: Pure WCG Rule (Ultra-Low Variance)", PureWCGRuleClassifier()),
        ("V2-A: Compact SoftVoting (No TE)", base_ens),
        ("V2-B: Compact Voting + Gated WC (Unanimous)", GatedWomanChildGroupClassifier(base_ens, mode="unanimous", min_peers_for_override=1)),
        ("V2-C: Compact+Emb Voting (No TE)", plus_ens),
        ("V2-D: Compact+Emb Voting + Gated WC", GatedWomanChildGroupClassifier(plus_ens, mode="unanimous", min_peers_for_override=1)),
    ]

    rskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    groups = clean_ticket_key(tr["Ticket"])

    print("\n=== Dual Validation on Official Kaggle train.csv ===")
    print(f"{'Model':45s} | {'Rand 3x10 CV':16s} | {'GroupKF(Ticket)':15s} | {'CV AUC':7s} | {'LogLoss':7s} | {'TrainAcc':8s}")
    print("-" * 114)

    results = {}
    for name, model in candidates:
        res_r = cross_validate(
            model, X_tr, y_tr, cv=rskf,
            scoring={"acc": "accuracy", "auc": "roc_auc", "ll": "neg_log_loss"},
            n_jobs=-1, return_train_score=True,
        )
        res_g = cross_validate(
            model, X_tr, y_tr, cv=sgkf, groups=groups,
            scoring={"acc": "accuracy"},
            n_jobs=-1,
        )
        r_acc = float(np.mean(res_r["test_acc"]))
        r_std = float(np.std(res_r["test_acc"]))
        g_acc = float(np.mean(res_g["test_acc"]))
        r_auc = float(np.mean(res_r["test_auc"]))
        r_ll = float(-np.mean(res_r["test_ll"]))
        tr_acc = float(np.mean(res_r["train_acc"]))
        results[name] = (r_acc, g_acc, r_auc, r_ll, model)
        print(f"{name:45s} | {r_acc:.4f} +/- {r_std:.4f} | {g_acc:.4f}          | {r_auc:.4f}  | {r_ll:.4f}  | {tr_acc:.4f}")

    # Generate submissions for top clean candidates
    out_dir = PROJECT_ROOT / "outputs"
    for tag, cname in [
        ("submission_v2_pure_wcg.csv", "Ref: Pure WCG Rule (Ultra-Low Variance)"),
        ("submission_v2_wc_gated.csv", "V2-B: Compact Voting + Gated WC (Unanimous)"),
        ("submission_v2_plus_wc_gated.csv", "V2-D: Compact+Emb Voting + Gated WC"),
    ]:
        m = clone(results[cname][4])
        m.fit(X_tr, y_tr)
        pred = m.predict(te)
        sub = pd.DataFrame({"PassengerId": te["PassengerId"].astype(int), "Survived": pred.astype(int)})
        sub.to_csv(out_dir / tag, index=False)

        diff_gs = (sub["Survived"] != gs["Survived"]).sum()
        diff_v1 = (sub["Survived"] != v1_sub["Survived"]).sum()
        print(f"\n--- Saved outputs/{tag} (surv rate={sub['Survived'].mean():.4f}, flips vs Gender={diff_gs}, diff vs V1={diff_v1}) ---")

        df_chk = te.copy()
        df_chk["Title"] = extract_title(df_chk["Name"])
        df_chk["FamSize"] = df_chk["SibSp"] + df_chk["Parch"] + 1
        df_chk["GrpSize"] = np.maximum(df_chk["FamSize"], clean_ticket_key(df_chk["Ticket"]).map(manifest_ticket_counts))
        df_chk["Pred"] = pred
        flips = df_chk[df_chk["Pred"] != gs["Survived"]]
        print(flips.groupby(["Sex", "Pclass", "Title", "Pred"]).size())
        print("\nFlips detail:")
        print(flips[["PassengerId", "Sex", "Pclass", "Title", "Name", "Age", "GrpSize", "Ticket", "Pred"]].to_string(index=False))


if __name__ == "__main__":
    main()

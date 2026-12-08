"""Leak-free scikit-learn feature engineering pipelines for Kaggle Titanic.

Provides three progressive feature pipelines for controlled ablation studies:
1. Basic Baseline (`build_basic_preprocessor`): minimal raw features + global median/mode imputation.
2. Domain Feature Engineering (`TitanicDomainTransformer` + preprocessor): Title extraction,
   (Title, Pclass)-grouped Age imputation, FamilySize & FamilyCategory, HasCabin/Deck/CabinCount,
   FarePerPerson/LogFare, TicketGroupSize & TicketPrefix, Sex_Pclass interaction, NameLength.
3. Optional Fold-Safe Group Survival (`FoldSafeGroupSurvivalEncoder`): leave-one-out
   ticket & surname group survival features computed strictly inside each training fold.
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TITLE_MAP = {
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
VALID_TITLES = {"Mr", "Miss", "Mrs", "Master", "Rare"}


def extract_title(names: pd.Series) -> pd.Series:
    raw = names.fillna("").astype(str).str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    mapped = raw.replace(TITLE_MAP)
    return mapped.where(mapped.isin(VALID_TITLES), "Rare")


def extract_surname(names: pd.Series) -> pd.Series:
    return names.fillna("").astype(str).str.split(",").str[0].str.strip().str.lower()


def clean_ticket_prefix(tickets: pd.Series) -> pd.Series:
    def _parse(val: object) -> str:
        if pd.isna(val):
            return "NONE"
        s = str(val).strip()
        parts = s.split()
        if len(parts) <= 1:
            return "NONE"
        prefix = re.sub(r"[^A-Za-z]", "", "".join(parts[:-1])).upper()
        return prefix if prefix else "NONE"

    return tickets.map(_parse)


def clean_ticket_key(tickets: pd.Series) -> pd.Series:
    return tickets.fillna("MISSING").astype(str).str.strip().str.upper()


class TitanicDomainTransformer(BaseEstimator, TransformerMixin):
    """Fit-strictly-on-train domain feature engineering transformer."""

    def __init__(self, min_prefix_count: int = 12):
        self.min_prefix_count = min_prefix_count

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TitanicDomainTransformer":
        df = X.copy()
        title = extract_title(df["Name"])
        df["_Title"] = title

        # Hierarchical Age median imputation: (Title, Pclass) -> Title -> global
        self.global_age_median_ = float(df["Age"].median())
        self.title_age_medians_ = df.groupby("_Title")["Age"].median().to_dict()
        self.title_pclass_age_medians_ = df.groupby(["_Title", "Pclass"])["Age"].median().to_dict()

        # Fare median by Pclass -> global
        self.global_fare_median_ = float(df["Fare"].median())
        self.pclass_fare_medians_ = df.groupby("Pclass")["Fare"].median().to_dict()

        # Embarked mode
        emb_modes = df["Embarked"].dropna().mode()
        self.embarked_mode_ = str(emb_modes.iloc[0]) if len(emb_modes) > 0 else "S"

        # Ticket counts learned from training fold only (inductive)
        ticket_keys = clean_ticket_key(df["Ticket"])
        self.ticket_counts_ = ticket_keys.value_counts().to_dict()

        # Frequent ticket prefixes
        prefixes = clean_ticket_prefix(df["Ticket"])
        prefix_counts = prefixes.value_counts()
        self.frequent_prefixes_ = set(prefix_counts[prefix_counts >= self.min_prefix_count].index)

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

        # Age imputation (vectorized, index-safe)
        age_missing = df["Age"].isna().astype(int)
        age_tp_fill = pd.Series(
            [self.title_pclass_age_medians_.get((t, pc), np.nan) for t, pc in zip(title, pclass)],
            index=df.index,
            dtype=float,
        )
        age_t_fill = title.map(self.title_age_medians_).astype(float)
        age = df["Age"].astype(float).fillna(age_tp_fill).fillna(age_t_fill).fillna(self.global_age_median_)

        # Fare imputation (vectorized, index-safe)
        fare_pc_fill = pclass.map(self.pclass_fare_medians_).astype(float)
        fare = df["Fare"].astype(float).fillna(fare_pc_fill).fillna(self.global_fare_median_).clip(lower=0.0)

        # Family & ticket group size
        family_size = sibsp + parch + 1
        is_alone = (family_size == 1).astype(int)
        family_cat = pd.cut(
            family_size,
            bins=[0, 1, 4, 20],
            labels=["Alone", "Small", "Large"],
        ).astype(str)

        ticket_keys = clean_ticket_key(df["Ticket"])
        ticket_train_freq = ticket_keys.map(lambda k: self.ticket_counts_.get(k, 1)).astype(int)
        est_group_size = np.maximum(family_size, ticket_train_freq)
        fare_per_person = fare / est_group_size

        # Cabin & Deck features
        has_cabin = df["Cabin"].notna().astype(int)
        deck = df["Cabin"].fillna("U").astype(str).str.strip().str[0].replace({"T": "A"})
        deck = deck.where(deck.isin(["A", "B", "C", "D", "E", "F", "G", "U"]), "U")
        cabin_count = df["Cabin"].fillna("").astype(str).map(lambda s: len(s.split()) if s.strip() else 0)

        # Ticket prefix & Name signals
        prefixes = clean_ticket_prefix(df["Ticket"])
        ticket_prefix = prefixes.where(prefixes.isin(self.frequent_prefixes_), "OTHER")
        name_len = df["Name"].fillna("").astype(str).str.len()
        has_parentheses = df["Name"].fillna("").astype(str).str.contains(r"\(").astype(int)

        # Numeric features
        out["Pclass"] = pclass
        out["Age"] = age
        out["AgeIsMissing"] = age_missing
        out["IsChild"] = (age < 14.0).astype(int)
        out["IsYoungChild"] = (age < 6.0).astype(int)
        out["IsElderly"] = (age >= 60.0).astype(int)
        out["SibSp"] = sibsp
        out["Parch"] = parch
        out["FamilySize"] = family_size
        out["IsAlone"] = is_alone
        out["EstGroupSize"] = est_group_size
        out["Fare"] = fare
        out["LogFare"] = np.log1p(fare)
        out["FarePerPerson"] = fare_per_person
        out["LogFarePerPerson"] = np.log1p(fare_per_person)
        out["HasCabin"] = has_cabin
        out["CabinCount"] = cabin_count
        out["NameLength"] = name_len
        out["HasParentheses"] = has_parentheses

        # Categorical features
        out["Sex"] = sex
        out["Title"] = title
        out["Embarked"] = embarked
        out["FamilyCategory"] = family_cat
        out["Deck"] = deck
        out["TicketPrefix"] = ticket_prefix
        out["Sex_Pclass"] = sex + "_" + pclass.astype(str)
        out["Title_Pclass"] = title + "_" + pclass.astype(str)

        return out


class FoldSafeGroupSurvivalTransformer(BaseEstimator, TransformerMixin):
    """Fold-safe group survival encoder (Woman-Child / Ticket / Surname group signal).

    Key anti-leakage guarantee:
    - During `fit_transform(X_train, y_train)`, each training row's group survival
      rate is computed using Leave-One-Out (strictly excluding itself).
    - During `transform(X_val_or_test)`, group stats come strictly from `X_train`.
    - When a passenger has no matching group peers in `X_train`, falls back to
      the training prior and sets `HasGroupSurvSignal = 0`.
    """

    def __init__(self, smoothing: float = 2.0):
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FoldSafeGroupSurvivalTransformer":
        y_arr = np.asarray(y, dtype=float)
        self.prior_ = float(np.mean(y_arr))

        tickets = clean_ticket_key(X["Ticket"])
        surnames = extract_surname(X["Name"])
        pclass = X["Pclass"].astype(int).astype(str)
        title = extract_title(X["Name"])
        sex = X["Sex"].fillna("male").astype(str).str.strip().str.lower()
        is_wc = ((sex == "female") | (title == "Master")).to_numpy(dtype=bool)

        # Surname + Pclass avoids false collisions among unrelated common surnames in different classes
        surname_key = surnames + "_" + pclass

        df_tmp = pd.DataFrame(
            {
                "ticket": tickets.values,
                "surname_key": surname_key.values,
                "y": y_arr,
                "is_wc": is_wc,
            }
        )
        self.ticket_sum_ = df_tmp.groupby("ticket")["y"].sum().to_dict()
        self.ticket_cnt_ = df_tmp.groupby("ticket")["y"].count().to_dict()
        self.surname_sum_ = df_tmp.groupby("surname_key")["y"].sum().to_dict()
        self.surname_cnt_ = df_tmp.groupby("surname_key")["y"].count().to_dict()

        # Woman-Child group stats (classic Titanic domain signal: women & boys survive/perish as a unit)
        wc_df = df_tmp[df_tmp["is_wc"]]
        self.wc_prior_ = float(wc_df["y"].mean()) if len(wc_df) > 0 else self.prior_
        self.wc_ticket_sum_ = wc_df.groupby("ticket")["y"].sum().to_dict()
        self.wc_ticket_cnt_ = wc_df.groupby("ticket")["y"].count().to_dict()
        self.wc_surname_sum_ = wc_df.groupby("surname_key")["y"].sum().to_dict()
        self.wc_surname_cnt_ = wc_df.groupby("surname_key")["y"].count().to_dict()
        return self

    def _compute_features(
        self, X: pd.DataFrame, y_leave_out: Optional[np.ndarray] = None
    ) -> pd.DataFrame:
        tickets = clean_ticket_key(X["Ticket"]).values
        surnames = (extract_surname(X["Name"]) + "_" + X["Pclass"].astype(int).astype(str)).values
        title = extract_title(X["Name"])
        sex = X["Sex"].fillna("male").astype(str).str.strip().str.lower()
        is_wc = ((sex == "female") | (title == "Master")).to_numpy(dtype=bool)

        n = len(X)
        ticket_rate = np.full(n, self.prior_, dtype=float)
        surname_rate = np.full(n, self.prior_, dtype=float)
        group_rate = np.full(n, self.prior_, dtype=float)
        wc_group_rate = np.full(n, self.wc_prior_, dtype=float)
        has_signal = np.zeros(n, dtype=float)
        has_wc_signal = np.zeros(n, dtype=float)
        peer_count = np.zeros(n, dtype=float)

        for i in range(n):
            tk = tickets[i]
            sk = surnames[i]

            t_sum = self.ticket_sum_.get(tk, 0.0)
            t_cnt = self.ticket_cnt_.get(tk, 0)
            s_sum = self.surname_sum_.get(sk, 0.0)
            s_cnt = self.surname_cnt_.get(sk, 0)

            wt_sum = self.wc_ticket_sum_.get(tk, 0.0)
            wt_cnt = self.wc_ticket_cnt_.get(tk, 0)
            ws_sum = self.wc_surname_sum_.get(sk, 0.0)
            ws_cnt = self.wc_surname_cnt_.get(sk, 0)

            if y_leave_out is not None:
                # Exclude sample i itself (strict LOO on training fold)
                t_sum -= y_leave_out[i]
                t_cnt -= 1
                s_sum -= y_leave_out[i]
                s_cnt -= 1
                if is_wc[i]:
                    wt_sum -= y_leave_out[i]
                    wt_cnt -= 1
                    ws_sum -= y_leave_out[i]
                    ws_cnt -= 1

            if t_cnt > 0:
                ticket_rate[i] = (t_sum + self.smoothing * self.prior_) / (t_cnt + self.smoothing)
            if s_cnt > 0:
                surname_rate[i] = (s_sum + self.smoothing * self.prior_) / (s_cnt + self.smoothing)

            # Prefer exact ticket match; fallback to surname+pclass match
            if t_cnt > 0:
                group_rate[i] = ticket_rate[i]
                has_signal[i] = 1.0
                peer_count[i] = float(t_cnt)
            elif s_cnt > 0:
                group_rate[i] = surname_rate[i]
                has_signal[i] = 1.0
                peer_count[i] = float(s_cnt)

            if wt_cnt > 0:
                wc_group_rate[i] = (wt_sum + self.smoothing * self.wc_prior_) / (wt_cnt + self.smoothing)
                has_wc_signal[i] = 1.0
            elif ws_cnt > 0:
                wc_group_rate[i] = (ws_sum + self.smoothing * self.wc_prior_) / (ws_cnt + self.smoothing)
                has_wc_signal[i] = 1.0

        return pd.DataFrame(
            {
                "GroupSurvRate": group_rate,
                "TicketSurvRate": ticket_rate,
                "SurnameSurvRate": surname_rate,
                "WCGroupSurvRate": wc_group_rate,
                "HasGroupSurvSignal": has_signal,
                "HasWCGroupSurvSignal": has_wc_signal,
                "GroupPeerCount": peer_count,
            },
            index=X.index,
        )

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        if y is None:
            raise ValueError("y is required for fit_transform of FoldSafeGroupSurvivalTransformer")
        self.fit(X, y)
        return self._compute_features(X, y_leave_out=np.asarray(y, dtype=float))

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._compute_features(X, y_leave_out=None)


class CombinedTitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Combines domain features with optional fold-safe group survival features."""

    def __init__(self, use_group_survival: bool = False, group_smoothing: float = 2.0):
        self.use_group_survival = use_group_survival
        self.group_smoothing = group_smoothing

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "CombinedTitanicFeatureEngineer":
        self.domain_tf_ = TitanicDomainTransformer()
        self.domain_tf_.fit(X, y)
        if self.use_group_survival:
            if y is None:
                raise ValueError("y is required when use_group_survival=True")
            self.group_tf_ = FoldSafeGroupSurvivalTransformer(smoothing=self.group_smoothing)
            self.group_tf_.fit(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        self.domain_tf_ = TitanicDomainTransformer()
        dom = self.domain_tf_.fit_transform(X, y)
        if self.use_group_survival:
            if y is None:
                raise ValueError("y is required when use_group_survival=True")
            self.group_tf_ = FoldSafeGroupSurvivalTransformer(smoothing=self.group_smoothing)
            grp = self.group_tf_.fit_transform(X, y)
            return pd.concat([dom, grp], axis=1)
        return dom

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        dom = self.domain_tf_.transform(X)
        if self.use_group_survival:
            grp = self.group_tf_.transform(X)
            return pd.concat([dom, grp], axis=1)
        return dom


BASIC_NUM_COLS = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
BASIC_CAT_COLS = ["Sex", "Embarked"]

ENGINEERED_NUM_COLS = [
    "Pclass",
    "Age",
    "AgeIsMissing",
    "IsChild",
    "IsYoungChild",
    "IsElderly",
    "SibSp",
    "Parch",
    "FamilySize",
    "IsAlone",
    "EstGroupSize",
    "Fare",
    "LogFare",
    "FarePerPerson",
    "LogFarePerPerson",
    "HasCabin",
    "CabinCount",
    "NameLength",
    "HasParentheses",
]
GROUP_SURV_NUM_COLS = [
    "GroupSurvRate",
    "TicketSurvRate",
    "SurnameSurvRate",
    "WCGroupSurvRate",
    "HasGroupSurvSignal",
    "HasWCGroupSurvSignal",
    "GroupPeerCount",
]
ENGINEERED_CAT_COLS = [
    "Sex",
    "Title",
    "Embarked",
    "FamilyCategory",
    "Deck",
    "TicketPrefix",
    "Sex_Pclass",
    "Title_Pclass",
]


def build_basic_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Minimal raw-feature preprocessor for Exp 1 baseline."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), BASIC_NUM_COLS),
            ("cat", Pipeline(cat_steps), BASIC_CAT_COLS),
        ],
        remainder="drop",
    )


def build_engineered_feature_pipeline(
    use_group_survival: bool = False,
    scale_numeric: bool = True,
    group_smoothing: float = 2.0,
) -> Pipeline:
    """Full leak-free feature engineering + encoding pipeline."""
    num_cols = list(ENGINEERED_NUM_COLS) + (list(GROUP_SURV_NUM_COLS) if use_group_survival else [])
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    col_tf = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", Pipeline(cat_steps), ENGINEERED_CAT_COLS),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            (
                "fe",
                CombinedTitanicFeatureEngineer(
                    use_group_survival=use_group_survival,
                    group_smoothing=group_smoothing,
                ),
            ),
            ("preprocess", col_tf),
        ]
    )

"""Unit tests verifying leak-free behavior and edge-case resilience of the Titanic pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    FoldSafeGroupSurvivalTransformer,
    TitanicDomainTransformer,
    build_engineered_feature_pipeline,
)
from src.optimize_v2 import CompactTitanicTransformer
from src.optimize_v3 import EnhancedWCGRuleClassifier, build_wc_cluster_map


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4, 5],
            "Pclass": [1, 1, 3, 3, 2],
            "Name": [
                "Smith, Mr. John",
                "Smith, Mrs. Jane (Mary)",
                "Solo, Mr. Bob",
                "SoloChild, Master. Tim",
                "Noble, Countess. Alice",
            ],
            "Sex": ["male", "female", "male", "male", "female"],
            "Age": [35.0, np.nan, 25.0, np.nan, 40.0],
            "SibSp": [1, 1, 0, 0, 0],
            "Parch": [0, 0, 0, 0, 0],
            "Ticket": ["PC 12345", "PC 12345", "99999", "88888", "A/5 111"],
            "Fare": [100.0, 100.0, np.nan, 10.0, 30.0],
            "Cabin": ["C23 C25", "C23 C25", np.nan, np.nan, "T10"],
            "Embarked": ["C", "C", np.nan, "S", "Q"],
        }
    )


def test_fold_safe_group_survival_no_self_leakage() -> None:
    df = _sample_df()
    y = pd.Series([0, 1, 1, 0, 1])

    tf = FoldSafeGroupSurvivalTransformer(smoothing=2.0)
    out = tf.fit_transform(df, y)

    prior = y.mean()
    # Row 2 ("Solo, Mr. Bob") has no peers -> MUST NOT see his own y=1!
    assert out.loc[2, "HasGroupSurvSignal"] == 0.0
    assert np.isclose(out.loc[2, "GroupSurvRate"], prior)

    # Row 0 (Smith, y=0) has only 1 peer: Row 1 (Smith, y=1)
    expected_row0 = (1.0 + 2.0 * prior) / (1.0 + 2.0)
    assert out.loc[0, "HasGroupSurvSignal"] == 1.0
    assert np.isclose(out.loc[0, "GroupSurvRate"], expected_row0)

    # Row 1 (Smith, y=1) has only 1 peer: Row 0 (Smith, y=0)
    expected_row1 = (0.0 + 2.0 * prior) / (1.0 + 2.0)
    assert out.loc[1, "HasGroupSurvSignal"] == 1.0
    assert np.isclose(out.loc[1, "GroupSurvRate"], expected_row1)
    # Row 1 is the ONLY woman/child in ticket PC 12345 -> MUST NOT see her own y=1 in WCGroupSurvRate!
    assert out.loc[1, "HasWCGroupSurvSignal"] == 0.0
    assert np.isclose(out.loc[1, "WCGroupSurvRate"], tf.wc_prior_)
    # Row 0 (adult male Smith) DOES see his female peer Row 1 (y=1) in WCGroupSurvRate!
    expected_row0_wc = (1.0 + 2.0 * tf.wc_prior_) / (1.0 + 2.0)
    assert out.loc[0, "HasWCGroupSurvSignal"] == 1.0
    assert np.isclose(out.loc[0, "WCGroupSurvRate"], expected_row0_wc)

    # Transform on unseen test row sharing ticket PC 12345 sees BOTH Smith rows (sum=1, cnt=2)
    test_row = df.iloc[[0]].copy()
    test_out = tf.transform(test_row)
    expected_test = (1.0 + 2.0 * prior) / (2.0 + 2.0)
    assert np.isclose(test_out.loc[0, "GroupSurvRate"], expected_test)


def test_domain_transformer_handles_unseen_and_missing() -> None:
    df = _sample_df()
    y = pd.Series([0, 1, 1, 0, 1])

    pipe = build_engineered_feature_pipeline(use_group_survival=True, scale_numeric=True)
    X_tr = pipe.fit_transform(df, y)
    assert not np.isnan(X_tr).any()

    unseen = pd.DataFrame(
        {
            "PassengerId": [999],
            "Pclass": [3],
            "Name": ["Alien, Archduke. Zorg"],
            "Sex": ["male"],
            "Age": [np.nan],
            "SibSp": [0],
            "Parch": [0],
            "Ticket": ["NEWPREFIX 777"],
            "Fare": [np.nan],
            "Cabin": ["Z99"],
            "Embarked": [np.nan],
        }
    )
    X_te = pipe.transform(unseen)
    assert X_te.shape[1] == X_tr.shape[1]
    assert not np.isnan(X_te).any()


def test_v2_v3_observed_age_and_adult_male_guard() -> None:
    df = _sample_df()
    y = pd.Series([0, 1, 1, 0, 1])

    # 1. Missing Age on a Master boy MUST NOT trigger IsYoungChild=1 after median imputation
    compact = CompactTitanicTransformer()
    out_c = compact.fit_transform(df, y)
    assert out_c.loc[3, "IsYoungChild"] == 0, "Imputed Age must not falsely set IsYoungChild=1"

    # 2. Adult male (Row 0, Smith Mr. John) sharing ticket PC 12345 with surviving wife (Row 1)
    #    MUST NOT inherit wife's survival under EnhancedWCGRuleClassifier!
    cmap = build_wc_cluster_map(df)
    clf = EnhancedWCGRuleClassifier(cluster_map=cmap)
    clf.fit(df.iloc[[1, 2, 3, 4]], y.iloc[[1, 2, 3, 4]])  # train contains surviving wife on PC 12345
    pred_husband = clf.predict(df.iloc[[0]])[0]
    assert pred_husband == 0, "Adult male must NOT inherit wife's Woman-Child group survival"


if __name__ == "__main__":
    test_fold_safe_group_survival_no_self_leakage()
    test_domain_transformer_handles_unseen_and_missing()
    test_v2_v3_observed_age_and_adult_male_guard()
    print("All leak-free, V2/V3 guard & edge-case tests PASSED!")

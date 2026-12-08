"""V3 Optimization: Purity-Audited Woman-Child Clustering + High-Confidence Margin-Gated ML Hybrid.

Builds directly on our V2 Kaggle LB breakthrough (0.78708 -> 0.79665 -> 0.80382):
1. Upgrades Woman-Child group identification using 4 purity-audited (>95.5% in train.csv)
   keys linked via unlabeled-manifest Union-Find (zero label usage).
2. Evaluates Margin-Gated ML Hybrid: for passengers without training-fold WC peers,
   ONLY lets the Compact Zero-TE ML Ensemble override Gender Rule when calibrated
   probability clears a strict high-confidence margin (refusing 0.45-0.55 coin flips!).
3. Validates every candidate under BOTH Repeated StratifiedKFold (3x10) AND
   StratifiedGroupKFold (grouped by cluster) so gains are genuine and low-variance.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, cross_validate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import clean_ticket_key, extract_surname, extract_title
from src.optimize_v2 import PureWCGRuleClassifier, build_compact_ensemble


def build_wc_cluster_map(all_df: pd.DataFrame) -> dict[int, int]:
    """Link passengers into high-purity family/travel groups using ONLY unlabeled features.

    Uses the 4 keys audited on train.csv with >95.5% within-group survival purity:
      1. Exact Ticket (96.9% purity)
      2. Surname + Pclass + TicketStem (95.9% purity)
      3. Surname + Pclass + FareRound (95.9% purity)
      4. TicketStem + Pclass + FareExact + Embarked when FamSize > 1 or Fare > 15 (95.6% purity)
    """
    df = all_df.reset_index(drop=True).copy()
    pids = df["PassengerId"].astype(int).values
    n = len(df)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    tk = clean_ticket_key(df["Ticket"]).values
    tk_stem = np.array([s[:-1] if len(s) >= 4 else s for s in tk])
    sn = extract_surname(df["Name"]).values
    pc = df["Pclass"].astype(int).values
    fam = (df["SibSp"].fillna(0).astype(int) + df["Parch"].fillna(0).astype(int) + 1).values
    fare = pd.to_numeric(df["Fare"], errors="coerce").fillna(-1.0).values
    fare_r1 = np.round(fare, 1)
    fare_r4 = np.round(fare, 4)
    emb = df["Embarked"].fillna("M").astype(str).values

    # Group ONLY among the 4 purity-audited (>95.5% purity in train.csv) keys
    key_buckets: list[dict[str, list[int]]] = [{}, {}, {}, {}]
    for i in range(n):
        k1 = f"TK|{tk[i]}"
        key_buckets[0].setdefault(k1, []).append(i)

        if len(tk_stem[i]) >= 3:
            k2 = f"SNTK|{sn[i]}|{pc[i]}|{tk_stem[i]}"
            key_buckets[1].setdefault(k2, []).append(i)

        if fare[i] >= 0:
            k3 = f"SNFR|{sn[i]}|{pc[i]}|{fare_r1[i]}"
            key_buckets[2].setdefault(k3, []).append(i)

        if (fam[i] > 1 or fare[i] > 15.0) and len(tk_stem[i]) >= 3 and fare[i] >= 0:
            k4 = f"TKFR|{tk_stem[i]}|{pc[i]}|{fare_r4[i]}|{emb[i]}"
            key_buckets[3].setdefault(k4, []).append(i)

    for bucket in key_buckets:
        for idxs in bucket.values():
            if len(idxs) >= 2:
                first = idxs[0]
                for other in idxs[1:]:
                    union(first, other)

    return {int(pids[i]): int(find(i)) for i in range(n)}


class EnhancedWCGRuleClassifier(ClassifierMixin, BaseEstimator):
    """V3 Enhanced Woman-Child-Group classifier with optional high-confidence margin-gated ML."""

    def __init__(
        self,
        cluster_map: dict[int, int],
        base_estimator: Optional[BaseEstimator] = None,
        tau_low_female: Optional[float] = None,
        tau_high_boy: Optional[float] = None,
        flip_large_p3_female: bool = False,
        allow_p12_female_death_override: bool = True,
    ):
        self.cluster_map = cluster_map
        self.base_estimator = base_estimator
        self.tau_low_female = tau_low_female
        self.tau_high_boy = tau_high_boy
        self.flip_large_p3_female = flip_large_p3_female
        self.allow_p12_female_death_override = allow_p12_female_death_override

    def _get_clusters(self, X: pd.DataFrame) -> np.ndarray:
        pids = X["PassengerId"].astype(int).values
        return np.array([self.cluster_map.get(int(p), -int(p)) for p in pids], dtype=int)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "EnhancedWCGRuleClassifier":
        self.classes_ = np.array([0, 1])
        y_arr = np.asarray(y, dtype=float)
        sex = X["Sex"].fillna("male").astype(str).str.lower().values
        title = extract_title(X["Name"]).values
        is_wc = (sex == "female") | (title == "Master")
        clusters = self._get_clusters(X)

        df_wc = pd.DataFrame({"c": clusters[is_wc], "y": y_arr[is_wc]})
        agg = df_wc.groupby("c")["y"].agg(["mean", "count"])
        self.cluster_mean_ = agg["mean"].to_dict()
        self.cluster_cnt_ = agg["count"].to_dict()

        if self.base_estimator is not None:
            self.base_ = clone(self.base_estimator)
            self.base_.fit(X, y)
        else:
            self.base_ = None
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        sex = X["Sex"].fillna("male").astype(str).str.lower().values
        title = extract_title(X["Name"]).values
        pclass = X["Pclass"].astype(int).values
        fam = (X["SibSp"].fillna(0).astype(int) + X["Parch"].fillna(0).astype(int) + 1).values
        is_female = sex == "female"
        is_boy = title == "Master"
        is_wc = is_female | is_boy
        clusters = self._get_clusters(X)

        if self.base_ is not None:
            ml_proba = self.base_.predict_proba(X)[:, 1]
        else:
            ml_proba = None

        # Start with clean low-variance prior: female=1, Pclass 1/2 Master=1, others=0
        p = np.where(is_female, 0.78, 0.16)
        p = np.where(is_boy & (pclass <= 2), 0.90, p)

        for i in range(len(X)):
            # Step 1: High-purity Woman-Child Group evidence (ONLY for women & boys!)
            matched_unanimous = False
            if is_wc[i]:
                c = clusters[i]
                cnt = self.cluster_cnt_.get(c, 0)
                if cnt >= 1:
                    rate = self.cluster_mean_[c]
                    if is_female[i] and rate == 0.0:
                        if self.allow_p12_female_death_override or pclass[i] == 3:
                            p[i] = 0.08
                            matched_unanimous = True
                    elif is_boy[i] and rate == 1.0:
                        p[i] = 0.92
                        matched_unanimous = True
                    elif is_female[i] and rate == 1.0:
                        p[i] = 0.92
                        matched_unanimous = True
                    elif is_boy[i] and rate == 0.0 and pclass[i] == 3:
                        p[i] = 0.08
                        matched_unanimous = True

            if matched_unanimous:
                continue

            # Step 2 (optional): Pure domain rule for large 3rd-class families (train surv=11%)
            if self.flip_large_p3_female and is_female[i] and pclass[i] == 3 and fam[i] >= 5:
                p[i] = 0.18
                continue

            # Step 3 (optional): High-confidence margin-gated ML override ONLY when ML is very sure!
            if ml_proba is not None:
                if is_female[i] and self.tau_low_female is not None and ml_proba[i] <= self.tau_low_female:
                    p[i] = float(ml_proba[i])
                elif is_boy[i] and self.tau_high_boy is not None and ml_proba[i] >= self.tau_high_boy:
                    p[i] = float(ml_proba[i])

        p = np.clip(p, 1e-4, 1.0 - 1e-4)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def main() -> None:
    tr = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    te = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")
    gs = pd.read_csv(PROJECT_ROOT / "data" / "gender_submission.csv")
    v2_wcg = pd.read_csv(PROJECT_ROOT / "outputs" / "submission_v2_pure_wcg.csv")

    X_tr = tr.drop(columns=["Survived"]).copy()
    y_tr = tr["Survived"].astype(int).copy()

    all_unlabeled = pd.concat([X_tr, te], ignore_index=True)
    cluster_map = build_wc_cluster_map(all_unlabeled)
    manifest_tc = clean_ticket_key(all_unlabeled["Ticket"]).value_counts().to_dict()

    # Check purity of the unified Union-Find clusters on train.csv WC members
    tr_clusters = np.array([cluster_map[int(p)] for p in tr["PassengerId"]])
    is_wc_tr = (tr["Sex"] == "female") | (extract_title(tr["Name"]) == "Master")
    wc_df = pd.DataFrame({"c": tr_clusters[is_wc_tr], "y": y_tr.values[is_wc_tr]})
    grp = wc_df.groupby("c")["y"].agg(["count", "mean"])
    multi = grp[grp["count"] >= 2]
    purity = ((multi["mean"] == 0.0) | (multi["mean"] == 1.0)).mean()
    print(f"Unified V3 Cluster Audit (train WC): {len(multi)} multi-WC groups, {int(multi['count'].sum())} people, unanimous purity = {purity:.3f}")

    # Check how many test WC passengers link to a train WC peer under V3 clusters vs V2
    tr_wc_set = set(tr_clusters[is_wc_tr])
    te_clusters = np.array([cluster_map[int(p)] for p in te["PassengerId"]])
    is_wc_te = (te["Sex"] == "female") | (extract_title(te["Name"]) == "Master")
    te_linked = sum(1 for c, m in zip(te_clusters, is_wc_te) if m and c in tr_wc_set)
    print(f"Test WC passengers linked to >=1 Train WC peer via V3 clusters: {te_linked} / {int(is_wc_te.sum())}")

    base_ens = build_compact_ensemble(manifest_tc)

    candidates = [
        ("V2-Ref: Pure WCG (LB = 0.80382)", PureWCGRuleClassifier()),
        ("V3-A: Enhanced Cluster WCG (Pure)", EnhancedWCGRuleClassifier(cluster_map)),
        ("V3-A2: Enhanced WCG (P3 female only death)", EnhancedWCGRuleClassifier(cluster_map, allow_p12_female_death_override=False)),
        ("V3-B: Enhanced WCG + LargeFam(P3, >=5)", EnhancedWCGRuleClassifier(cluster_map, flip_large_p3_female=True)),
        ("V3-C1: Enhanced WCG + MarginML (0.25/0.80)", EnhancedWCGRuleClassifier(cluster_map, base_ens, tau_low_female=0.25, tau_high_boy=0.80)),
        ("V3-C2: Enhanced WCG + MarginML (0.30/0.80)", EnhancedWCGRuleClassifier(cluster_map, base_ens, tau_low_female=0.30, tau_high_boy=0.80)),
        ("V3-C3: Enhanced WCG + MarginML (0.35/0.75)", EnhancedWCGRuleClassifier(cluster_map, base_ens, tau_low_female=0.35, tau_high_boy=0.75)),
        ("V3-C4: Enhanced WCG + MarginML (0.35/None)", EnhancedWCGRuleClassifier(cluster_map, base_ens, tau_low_female=0.35, tau_high_boy=None)),
        ("V3-C5: Enhanced WCG + MarginML (0.40/0.80)", EnhancedWCGRuleClassifier(cluster_map, base_ens, tau_low_female=0.40, tau_high_boy=0.80)),
    ]

    rskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)

    print("\n=== Dual Validation on Official Kaggle train.csv ===")
    print(f"{'Model':45s} | {'Rand 3x10 CV':16s} | {'GroupKF(Clust)':14s} | {'CV AUC':7s} | {'LogLoss':7s}")
    print("-" * 102)

    fitted_specs = {}
    for name, model in candidates:
        rr = cross_validate(
            model, X_tr, y_tr, cv=rskf,
            scoring={"acc": "accuracy", "auc": "roc_auc", "ll": "neg_log_loss"},
            n_jobs=-1,
        )
        rg = cross_validate(
            model, X_tr, y_tr, cv=sgkf, groups=tr_clusters,
            scoring={"acc": "accuracy"},
            n_jobs=-1,
        )
        r_acc, r_std = float(rr["test_acc"].mean()), float(rr["test_acc"].std())
        g_acc = float(rg["test_acc"].mean())
        r_auc = float(rr["test_auc"].mean())
        r_ll = float(-rr["test_ll"].mean())
        fitted_specs[name] = (r_acc, g_acc, r_auc, r_ll, model)
        print(f"{name:45s} | {r_acc:.4f} +/- {r_std:.4f} | {g_acc:.4f}         | {r_auc:.4f}  | {r_ll:.4f}")

    # Save top clean V3 submissions and inspect exact diff vs V2-PureWCG (0.80382)!
    out_dir = PROJECT_ROOT / "outputs"
    for fname, cname in [
        ("submission_v3_wcg_pro.csv", "V3-A2: Enhanced WCG (P3 female only death)"),
        ("submission_v3_margin_hybrid.csv", "V3-C3: Enhanced WCG + MarginML (0.35/0.75)"),
        ("submission_v3_margin_conservative.csv", "V3-C4: Enhanced WCG + MarginML (0.35/None)"),
    ]:
        m = clone(fitted_specs[cname][4])
        m.fit(X_tr, y_tr)
        pred = m.predict(te)
        sub = pd.DataFrame({"PassengerId": te["PassengerId"].astype(int), "Survived": pred.astype(int)})
        sub.to_csv(out_dir / fname, index=False)

        diff_gs = int((sub["Survived"] != gs["Survived"]).sum())
        diff_v2 = int((sub["Survived"] != v2_wcg["Survived"]).sum())
        print(f"\n--- Saved outputs/{fname} (surv_rate={sub['Survived'].mean():.4f}, flips_vs_Gender={diff_gs}, diff_vs_V2_0.80382={diff_v2}) ---")
        if diff_v2 > 0:
            chk = te.copy()
            chk["Title"] = extract_title(chk["Name"])
            chk["FamSize"] = chk["SibSp"] + chk["Parch"] + 1
            chk["V2_Pred"] = v2_wcg["Survived"]
            chk["V3_Pred"] = pred
            changed = chk[chk["V2_Pred"] != chk["V3_Pred"]]
            print("Exact passenger changes vs V2-PureWCG (0.80382):")
            print(changed[["PassengerId", "Sex", "Pclass", "Title", "Name", "Age", "FamSize", "Ticket", "Fare", "V2_Pred", "V3_Pred"]].to_string(index=False))


if __name__ == "__main__":
    main()

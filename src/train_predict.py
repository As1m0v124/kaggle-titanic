"""End-to-end Kaggle Titanic pipeline: EDA -> Ablation CV -> Diagnostics -> Submission."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import TARGET_COL, load_titanic_data
from src.eda import run_eda
from src.models import (
    compute_oof_diagnostics,
    evaluate_experiments,
    get_experiment_suite,
)


def plot_model_comparison(results_df: pd.DataFrame, fig_path: Path) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plot_df = results_df.sort_values("cv_acc_mean", ascending=True).reset_index(drop=True)

    stage_colors = {
        "Stage 0: Rule Baseline": "#8C8C8C",
        "Stage 1: Raw Baseline": "#DD8452",
        "Stage 2: Domain FE": "#4C72B0",
        "Stage 3: FE + GroupSurv": "#8172B3",
        "Stage 4: Ensembling": "#55A868",
    }
    colors = [stage_colors.get(s, "#4C72B0") for s in plot_df["stage"]]

    fig, axes = plt.subplots(1, 2, figsize=(15, max(6.5, len(plot_df) * 0.38)), gridspec_kw={"width_ratios": [2.2, 1]})

    y_pos = np.arange(len(plot_df))
    axes[0].barh(y_pos, plot_df["cv_acc_mean"], xerr=plot_df["cv_acc_std"], color=colors, alpha=0.9, capsize=3)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_df["name"])
    axes[0].set_xlabel("Repeated 10-Fold CV Accuracy (mean +/- std)")
    axes[0].set_title("Ablation & Model Comparison (CV Accuracy)")
    min_x = max(0.70, plot_df["cv_acc_mean"].min() - 0.04)
    max_x = min(0.95, plot_df["cv_acc_mean"].max() + 0.04)
    axes[0].set_xlim(min_x, max_x)

    for i, (acc, auc) in enumerate(zip(plot_df["cv_acc_mean"], plot_df["cv_auc_mean"])):
        axes[0].text(acc + 0.002, i, f"{acc:.4f}", va="center", fontsize=8.5)

    axes[1].barh(y_pos, plot_df["overfit_gap"], color=colors, alpha=0.85)
    axes[1].axvline(0.0, color="black", linewidth=0.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("Train - CV Accuracy Gap")
    axes[1].set_title("Generalization Gap (Lower = Less Overfit)")

    plt.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def compute_cv_permutation_importance(
    X: pd.DataFrame,
    y: pd.Series,
    model_builder,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute leak-free permutation importance of RAW input columns on validation folds."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    feature_cols = [c for c in X.columns if c != "PassengerId"]
    importances = []

    for tr_idx, va_idx in skf.split(X, y):
        model = model_builder()
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        res = permutation_importance(
            model,
            X.iloc[va_idx],
            y.iloc[va_idx],
            scoring="accuracy",
            n_repeats=10,
            random_state=seed,
            n_jobs=1,
        )
        importances.append(res.importances_mean)

    imp_matrix = np.vstack(importances)
    df_imp = pd.DataFrame(
        {
            "column": X.columns,
            "importance_mean": imp_matrix.mean(axis=0),
            "importance_std": imp_matrix.std(axis=0),
        }
    )
    df_imp = df_imp[df_imp["column"].isin(feature_cols)].sort_values(
        "importance_mean", ascending=False
    )
    return df_imp.reset_index(drop=True)


def plot_diagnostics(subgroup_df: pd.DataFrame, perm_imp_df: pd.DataFrame, fig_path: Path) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    sub = subgroup_df.copy()
    sub["Group"] = sub["Sex"] + " / Pclass " + sub["Pclass"].astype(str)
    sns.barplot(data=sub, x="Group", y="accuracy", ax=axes[0], color="#4C72B0")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("OOF Accuracy by Sex x Pclass Subgroup")
    axes[0].tick_params(axis="x", rotation=25)
    for i, row in sub.iterrows():
        axes[0].text(i, row["accuracy"] + 0.02, f"{row['accuracy']:.2f}\n(err={int(row['errors'])})", ha="center", fontsize=8.5)

    imp_plot = perm_imp_df.sort_values("importance_mean", ascending=True)
    axes[1].barh(
        imp_plot["column"],
        imp_plot["importance_mean"],
        xerr=imp_plot["importance_std"],
        color="#55A868",
        capsize=3,
    )
    axes[1].axvline(0.0, color="black", linewidth=0.8)
    axes[1].set_title("Validation Permutation Importance (Raw Source Columns)")
    axes[1].set_xlabel("Accuracy Drop When Permuted")

    plt.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def validate_submission(sub_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    assert list(sub_df.columns) == ["PassengerId", "Survived"], f"Bad columns: {list(sub_df.columns)}"
    assert len(sub_df) == len(test_df), f"Expected {len(test_df)} rows, got {len(sub_df)}"
    assert (sub_df["PassengerId"].values == test_df["PassengerId"].values).all(), "PassengerId mismatch!"
    assert not sub_df["Survived"].isna().any(), "Submission contains NaN!"
    assert set(sub_df["Survived"].unique()).issubset({0, 1}), f"Non-binary values: {sub_df['Survived'].unique()}"


def write_markdown_report(
    report_path: Path,
    source: str,
    eda_summary: dict,
    results_df: pd.DataFrame,
    best_name: str,
    oof_diag: dict,
    perm_imp_df: pd.DataFrame,
    sub_survival_rate: float,
    blind_eval: dict | None,
) -> None:
    lines = [
        "# Kaggle Titanic Experiment Report",
        "",
        f"- **Data Source**: `{source}`",
        f"- **Train / Test Rows**: {eda_summary['n_train']} / {eda_summary['n_test']}",
        f"- **Train Survival Rate**: {eda_summary['overall_survival_rate']:.4f}",
        f"- **CV-Selected Best Model**: `{best_name}`",
        f"- **Test Submission Predicted Survival Rate**: {sub_survival_rate:.4f}",
        "",
        "## 1. Controlled Ablation & Cross-Validation Results (3x10 Repeated Stratified K-Fold)",
        "",
        "> **Note on Train Acc for LOO GroupSurv models**: During `fit_transform(X_train, y_train)`, each training row strictly excludes itself (Leave-One-Out). However, when `cross_validate` computes `train_score`, scikit-learn calls `predict(X_train)` -> `transform(X_train)` without leave-one-out, which artificially inflates `Train Acc` for GroupSurv rows. Both `CV Accuracy` and `Blind Holdout` are 100% leak-free.",
        "",
        "| Stage | Model | Features | CV Accuracy | Std | CV ROC-AUC | Train Acc | Overfit Gap |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in results_df.iterrows():
        mark = " **<-- BEST**" if r["name"] == best_name else ""
        lines.append(
            f"| {r['stage']} | {r['name']}{mark} | {r['feature_set']} | "
            f"{r['cv_acc_mean']:.4f} | {r['cv_acc_std']:.4f} | {r['cv_auc_mean']:.4f} | "
            f"{r['train_acc_mean']:.4f} | {r['overfit_gap']:+.4f} |"
        )

    cm = oof_diag["confusion"]
    lines.extend(
        [
            "",
            "## 2. Out-of-Fold Diagnostics (10-Fold StratifiedKFold)",
            "",
            f"- **OOF Accuracy**: {oof_diag['oof_acc']:.4f} | **OOF ROC-AUC**: {oof_diag['oof_auc']:.4f}",
            f"- **Confusion Matrix**: TN={cm['TN']}, FP={cm['FP']}, FN={cm['FN']}, TP={cm['TP']}",
            "",
            "### Subgroup Error Analysis (`Sex x Pclass`)",
            "",
            "| Sex | Pclass | Count | Actual Survival | Pred Survival | Accuracy | Errors |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, r in oof_diag["subgroup_table"].iterrows():
        lines.append(
            f"| {r['Sex']} | {int(r['Pclass'])} | {int(r['n'])} | "
            f"{r['actual_surv']:.3f} | {r['pred_surv']:.3f} | {r['accuracy']:.3f} | {int(r['errors'])} |"
        )

    lines.extend(
        [
            "",
            "### Validation Permutation Importance (Source Columns)",
            "",
            "| Column | Accuracy Drop (mean) | Std |",
            "| :--- | :---: | :---: |",
        ]
    )
    for _, r in perm_imp_df.iterrows():
        lines.append(f"| `{r['column']}` | {r['importance_mean']:+.4f} | {r['importance_std']:.4f} |")

    if blind_eval is not None:
        lines.extend(
            [
                "",
                "## 3. Blind 418-Row Holdout Verification (Simulated Kaggle Leaderboard)",
                "",
                "> Evaluated strictly ONCE after CV model selection; holdout labels were never used in EDA, FE, or tuning.",
                "",
                "| Model | Blind Holdout Accuracy | Blind Holdout ROC-AUC |",
                "| :--- | :---: | :---: |",
            ]
        )
        for name, metrics in blind_eval.items():
            auc_str = f"{metrics['auc']:.4f}" if metrics["auc"] is not None else "N/A"
            lines.append(f"| {name} | {metrics['acc']:.4f} | {auc_str} |")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    data_dir = PROJECT_ROOT / "data"
    out_dir = PROJECT_ROOT / "outputs"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Loading Data ===")
    dataset = load_titanic_data(data_dir)
    print(f"Loaded source: {dataset.source} | Train: {dataset.train_df.shape} | Test: {dataset.test_df.shape}")

    print("\n=== Step 2: Running EDA ===")
    eda_summary = run_eda(dataset.train_df, dataset.test_df, fig_dir)
    print(f"Overall train survival rate: {eda_summary['overall_survival_rate']:.4f}")
    print("Missing % summary:", json.dumps(eda_summary["missing_summary"], indent=2))

    X_train = dataset.train_df.drop(columns=[TARGET_COL]).copy()
    y_train = dataset.train_df[TARGET_COL].astype(int).copy()
    X_test = dataset.test_df.copy()

    print("\n=== Step 3: Running Leak-Free Ablation & Model Comparison (3x10 Repeated Stratified CV) ===")
    specs = get_experiment_suite()
    results_df = evaluate_experiments(X_train, y_train, specs, n_splits=10, n_repeats=3, seed=42)
    results_df.to_csv(out_dir / "cv_results.csv", index=False)

    # Select winner strictly by CV accuracy (tie-break by CV AUC)
    best_row = results_df.sort_values(
        ["cv_acc_mean", "cv_auc_mean"], ascending=[False, False]
    ).iloc[0]
    best_name = str(best_row["name"])
    best_spec = next(s for s in specs if s.name == best_name)
    print(
        f"\n>>> CV-Selected Winner: {best_name} "
        f"(CV Acc = {best_row['cv_acc_mean']:.4f} +/- {best_row['cv_acc_std']:.4f}, "
        f"AUC = {best_row['cv_auc_mean']:.4f})"
    )

    plot_model_comparison(results_df, fig_dir / "03_model_comparison.png")

    print("\n=== Step 4: OOF Diagnostics & Permutation Importance ===")
    oof_diag = compute_oof_diagnostics(X_train, y_train, best_spec.builder, n_splits=10, seed=42)
    print(f"10-Fold OOF Acc: {oof_diag['oof_acc']:.4f} | AUC: {oof_diag['oof_auc']:.4f} | CM: {oof_diag['confusion']}")
    print(oof_diag["subgroup_table"].to_string(index=False))

    perm_imp_df = compute_cv_permutation_importance(X_train, y_train, best_spec.builder, n_splits=5, seed=42)
    print("\nValidation Permutation Importance (Raw Source Columns):")
    print(perm_imp_df.to_string(index=False))
    plot_diagnostics(oof_diag["subgroup_table"], perm_imp_df, fig_dir / "04_diagnostics_importance.png")

    print("\n=== Step 5: Final Training & Submission Generation ===")
    final_model = best_spec.builder()
    final_model.fit(X_train, y_train)
    test_proba = final_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= 0.5).astype(int)

    sub_df = pd.DataFrame({"PassengerId": X_test["PassengerId"].astype(int), "Survived": test_pred})
    validate_submission(sub_df, X_test)
    sub_path = out_dir / "submission.csv"
    sub_df.to_csv(sub_path, index=False)
    sub_rate = float(sub_df["Survived"].mean())
    print(f"Saved validated submission to {sub_path} ({len(sub_df)} rows, pred survival rate = {sub_rate:.4f})")

    blind_eval = None
    if dataset.holdout_labels is not None:
        print("\n=== Step 6: One-Shot Blind Holdout Check (Simulated Kaggle Leaderboard) ===")
        y_holdout = dataset.holdout_labels.astype(int).values
        blind_eval = {}

        # Compare Gender Rule, Basic LR, Best Domain FE, and CV-Selected Winner strictly on blind holdout
        benchmark_names = [
            "Gender Rule (female=1)",
            "Basic + LogisticRegression",
            "FE + SoftVoting Ensemble",
            best_name,
        ]
        seen = set()
        for bname in benchmark_names:
            if bname in seen:
                continue
            seen.add(bname)
            bspec = next((s for s in specs if s.name == bname), None)
            if bspec is None:
                continue
            m = bspec.builder()
            m.fit(X_train, y_train)
            preds = m.predict(X_test)
            acc = float(accuracy_score(y_holdout, preds))
            auc = None
            if hasattr(m, "predict_proba"):
                auc = float(roc_auc_score(y_holdout, m.predict_proba(X_test)[:, 1]))
            blind_eval[bname] = {"acc": acc, "auc": auc}
            auc_str = f"{auc:.4f}" if auc is not None else "N/A"
            print(f"Blind Holdout | {bname:32s} | Acc: {acc:.4f} | AUC: {auc_str}")

    report_path = out_dir / "experiment_report.md"
    write_markdown_report(
        report_path=report_path,
        source=dataset.source,
        eda_summary=eda_summary,
        results_df=results_df,
        best_name=best_name,
        oof_diag=oof_diag,
        perm_imp_df=perm_imp_df,
        sub_survival_rate=sub_rate,
        blind_eval=blind_eval,
    )
    print(f"\nReport written to: {report_path}")


if __name__ == "__main__":
    main()

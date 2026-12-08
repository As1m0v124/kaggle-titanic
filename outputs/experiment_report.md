# Kaggle Titanic Experiment Report

- **Data Source**: `kaggle_official`
- **Train / Test Rows**: 891 / 418
- **Train Survival Rate**: 0.3838
- **CV-Selected Best Model**: `FE+Group + SoftVoting Ensemble`
- **Test Submission Predicted Survival Rate**: 0.3804

## 1. Controlled Ablation & Cross-Validation Results (3x10 Repeated Stratified K-Fold)

> **Note on Train Acc for LOO GroupSurv models**: During `fit_transform(X_train, y_train)`, each training row strictly excludes itself (Leave-One-Out). However, when `cross_validate` computes `train_score`, scikit-learn calls `predict(X_train)` -> `transform(X_train)` without leave-one-out, which artificially inflates `Train Acc` for GroupSurv rows. Both `CV Accuracy` and `Blind Holdout` are 100% leak-free.

| Stage | Model | Features | CV Accuracy | Std | CV ROC-AUC | Train Acc | Overfit Gap |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Stage 0: Rule Baseline | Gender Rule (female=1) | Sex only | 0.7867 | 0.0338 | 0.7669 | 0.7868 | +0.0000 |
| Stage 1: Raw Baseline | Basic + LogisticRegression | Raw (7 cols) | 0.7931 | 0.0356 | 0.8525 | 0.8020 | +0.0088 |
| Stage 1: Raw Baseline | Basic + RandomForest | Raw (7 cols) | 0.8238 | 0.0372 | 0.8652 | 0.8586 | +0.0348 |
| Stage 2: Domain FE | FE + LogisticRegression | Domain FE | 0.8286 | 0.0331 | 0.8860 | 0.8487 | +0.0201 |
| Stage 2: Domain FE | FE + SVC (RBF) | Domain FE | 0.8227 | 0.0337 | 0.8681 | 0.8609 | +0.0382 |
| Stage 2: Domain FE | FE + RandomForest | Domain FE | 0.8283 | 0.0319 | 0.8779 | 0.8662 | +0.0379 |
| Stage 2: Domain FE | FE + ExtraTrees | Domain FE | 0.8301 | 0.0302 | 0.8757 | 0.8565 | +0.0264 |
| Stage 2: Domain FE | FE + GradientBoosting | Domain FE | 0.8305 | 0.0327 | 0.8829 | 0.8835 | +0.0530 |
| Stage 2: Domain FE | FE + HistGradientBoosting | Domain FE | 0.8301 | 0.0334 | 0.8782 | 0.8738 | +0.0437 |
| Stage 2: Domain FE | FE + LightGBM | Domain FE | 0.8253 | 0.0365 | 0.8759 | 0.8687 | +0.0434 |
| Stage 3: FE + GroupSurv | FE+Group + LogisticRegression | Domain FE + LOO Group | 0.8470 | 0.0298 | 0.8972 | 0.9286 | +0.0816 |
| Stage 3: FE + GroupSurv | FE+Group + SVC (RBF) | Domain FE + LOO Group | 0.8507 | 0.0341 | 0.8854 | 0.9162 | +0.0654 |
| Stage 3: FE + GroupSurv | FE+Group + RandomForest | Domain FE + LOO Group | 0.8477 | 0.0349 | 0.8947 | 0.9108 | +0.0630 |
| Stage 3: FE + GroupSurv | FE+Group + HistGradientBoosting | Domain FE + LOO Group | 0.8429 | 0.0337 | 0.8961 | 0.9250 | +0.0821 |
| Stage 3: FE + GroupSurv | FE+Group + LightGBM | Domain FE + LOO Group | 0.8406 | 0.0352 | 0.8933 | 0.9241 | +0.0834 |
| Stage 4: Ensembling | FE + SoftVoting Ensemble | Domain FE | 0.8301 | 0.0327 | 0.8823 | 0.8715 | +0.0414 |
| Stage 4: Ensembling | FE+Group + SoftVoting Ensemble **<-- BEST** | Domain FE + LOO Group | 0.8507 | 0.0322 | 0.8985 | 0.9300 | +0.0792 |
| Stage 4: Ensembling | FE + Stacking Ensemble | Domain FE | 0.8320 | 0.0293 | 0.8827 | 0.8716 | +0.0396 |
| Stage 4: Ensembling | FE+Group + Stacking Ensemble | Domain FE + LOO Group | 0.8455 | 0.0333 | 0.8984 | 0.9327 | +0.0872 |

## 2. Out-of-Fold Diagnostics (10-Fold StratifiedKFold)

- **OOF Accuracy**: 0.8519 | **OOF ROC-AUC**: 0.8963
- **Confusion Matrix**: TN=499, FP=50, FN=82, TP=260

### Subgroup Error Analysis (`Sex x Pclass`)

| Sex | Pclass | Count | Actual Survival | Pred Survival | Accuracy | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| female | 1 | 94 | 0.968 | 1.000 | 0.968 | 3 |
| female | 2 | 76 | 0.921 | 1.000 | 0.921 | 6 |
| female | 3 | 144 | 0.500 | 0.667 | 0.764 | 34 |
| male | 1 | 122 | 0.369 | 0.131 | 0.648 | 43 |
| male | 2 | 108 | 0.157 | 0.083 | 0.907 | 10 |
| male | 3 | 347 | 0.135 | 0.055 | 0.896 | 36 |

### Validation Permutation Importance (Source Columns)

| Column | Accuracy Drop (mean) | Std |
| :--- | :---: | :---: |
| `Name` | +0.0740 | 0.0216 |
| `Sex` | +0.0630 | 0.0091 |
| `Ticket` | +0.0284 | 0.0158 |
| `Age` | +0.0088 | 0.0112 |
| `Parch` | +0.0016 | 0.0017 |
| `Fare` | +0.0003 | 0.0088 |
| `Embarked` | +0.0002 | 0.0032 |
| `Pclass` | -0.0002 | 0.0051 |
| `SibSp` | -0.0003 | 0.0066 |
| `Cabin` | -0.0018 | 0.0094 |

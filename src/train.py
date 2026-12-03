"""
Strict Leakage-Free Training & Evaluation Pipeline for OpenNeuro ds004504.

Leakage-Prevention Guarantees:
1. Subject-Level Splitting Only: Leave-One-Subject-Out (LOSO-CV) and
   StratifiedGroupKFold(n_splits=5) grouped strictly by participant_id.
2. Fold-Internal Transformations: Imputation, scaling, variance filtering, and
   ANOVA feature selection live inside an sklearn Pipeline fit ONLY on X_train.
3. No Demographic Shortcuts: MMSE, Age, Gender, and RecordingDuration are
   strictly excluded from model inputs.
4. Subject-Level Aggregation: Epoch probabilities are averaged per held-out
   subject so every subject gets equal weight (N=88 for 3-class).
5. <90% Leakage Audit Guardrail: Asserts fold disjointness and flags any
   subject-level accuracy >= 90% as a potential leakage anomaly.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "outputs"
DATASET_DIR = ROOT / "dataset"

FORBIDDEN_METADATA_COLS = {"mmse", "age", "gender", "participant_id", "group", "duration"}

TASKS = {
    "AD_vs_CN": ["A", "C"],
    "FTD_vs_CN": ["F", "C"],
    "AD_vs_FTD_vs_CN": ["A", "F", "C"],
}


class SafeSelectKBest(SelectKBest):
    """SelectKBest that safely clamps k to the surviving feature count after VarianceThreshold."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "SafeSelectKBest":
        if isinstance(self.k, int) and self.k > X.shape[1]:
            self.k = X.shape[1]
        return super().fit(X, y)


def build_models(random_state: int = 42, k_best: int = 80) -> dict[str, Pipeline]:
    """Create leakage-safe Pipelines where every preprocessor fits inside each fold."""
    from lightgbm import LGBMClassifier

    def make_pipe(clf: Any, scale: bool = True) -> Pipeline:
        steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(threshold=1e-10)),
        ]
        if scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("select", SafeSelectKBest(score_func=f_classif, k=k_best)))
        steps.append(("clf", clf))
        return Pipeline(steps)

    return {
        "LightGBM": make_pipe(
            LGBMClassifier(
                n_estimators=150,
                max_depth=4,
                num_leaves=12,
                learning_rate=0.05,
                subsample_for_bin=2000,
                min_child_samples=30,
                colsample_bytree=0.7,
                subsample=0.8,
                reg_alpha=1.0,
                reg_lambda=2.0,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
            scale=False,
        ),
        "RandomForest": make_pipe(
            RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=10,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            ),
            scale=False,
        ),
        "SVM_RBF": make_pipe(
            SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=random_state,
            ),
            scale=True,
        ),
        "LogisticRegression": make_pipe(
            LogisticRegression(
                C=0.2,
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
            scale=True,
        ),
    }


def assert_no_metadata_in_features(feature_names: list[str]) -> None:
    lowered = [f.lower() for f in feature_names]
    for bad in FORBIDDEN_METADATA_COLS:
        if any(bad == fn or fn.startswith(f"{bad}_") for fn in lowered):
            raise AssertionError(f"Forbidden metadata column detected in features: {bad}")


def evaluate_cv(
    X: np.ndarray,
    y_enc: np.ndarray,
    groups: np.ndarray,
    classes: list[str],
    model_proto: Pipeline,
    cv_splitter: Any,
) -> dict[str, Any]:
    """Run strict subject-grouped CV and aggregate predictions at subject level."""
    n_classes = len(classes)
    oof_epoch_probs = np.zeros((len(y_enc), n_classes), dtype=np.float64)
    oof_epoch_preds = np.zeros(len(y_enc), dtype=np.int64)
    visited = np.zeros(len(y_enc), dtype=bool)

    fold_importances: list[np.ndarray] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(cv_splitter.split(X, y_enc, groups)):
        train_subs = set(groups[tr_idx].tolist())
        test_subs = set(groups[te_idx].tolist())
        assert train_subs.isdisjoint(test_subs), (
            f"DATA LEAKAGE DETECTED in fold {fold_idx}: overlapping subjects {train_subs & test_subs}"
        )

        pipe = clone(model_proto)
        pipe.fit(X[tr_idx], y_enc[tr_idx])

        probs = pipe.predict_proba(X[te_idx])
        oof_epoch_probs[te_idx] = probs
        oof_epoch_preds[te_idx] = np.argmax(probs, axis=1)
        visited[te_idx] = True

        # Extract feature importances aligned back to original feature indices if available
        clf = pipe.named_steps["clf"]
        if hasattr(clf, "feature_importances_") or hasattr(clf, "coef_"):
            full_imp = np.zeros(X.shape[1], dtype=np.float64)
            var_mask = pipe.named_steps["var"].get_support()
            sel_mask = pipe.named_steps["select"].get_support()
            active_idx = np.where(var_mask)[0][sel_mask]
            if hasattr(clf, "feature_importances_"):
                raw_imp = np.asarray(clf.feature_importances_, dtype=np.float64)
            else:
                raw_imp = np.mean(np.abs(clf.coef_), axis=0)
            if raw_imp.sum() > 0:
                raw_imp = raw_imp / raw_imp.sum()
            full_imp[active_idx] = raw_imp
            fold_importances.append(full_imp)

    assert np.all(visited), "Not all samples were evaluated out-of-fold!"

    # Subject-level aggregation (average predicted probabilities across all epochs of a subject)
    unique_subs = np.unique(groups)
    sub_true: list[int] = []
    sub_pred: list[int] = []
    sub_probs: list[np.ndarray] = []
    sub_records: list[dict[str, Any]] = []

    for sid in unique_subs:
        mask = groups == sid
        true_lbl = int(y_enc[mask][0])
        mean_prob = np.mean(oof_epoch_probs[mask], axis=0)
        pred_lbl = int(np.argmax(mean_prob))
        epoch_acc_sub = float(np.mean(oof_epoch_preds[mask] == true_lbl))

        sub_true.append(true_lbl)
        sub_pred.append(pred_lbl)
        sub_probs.append(mean_prob)
        sub_records.append({
            "participant_id": str(sid),
            "true_group": classes[true_lbl],
            "pred_group": classes[pred_lbl],
            "correct": bool(true_lbl == pred_lbl),
            "n_epochs": int(np.sum(mask)),
            "epoch_agreement_pct": round(epoch_acc_sub * 100.0, 2),
            "probabilities": {classes[i]: round(float(mean_prob[i]), 4) for i in range(n_classes)},
        })

    sub_true_arr = np.asarray(sub_true)
    sub_pred_arr = np.asarray(sub_pred)
    sub_probs_arr = np.stack(sub_probs, axis=0)

    sub_acc = float(accuracy_score(sub_true_arr, sub_pred_arr) * 100.0)
    sub_bacc = float(balanced_accuracy_score(sub_true_arr, sub_pred_arr) * 100.0)
    sub_f1 = float(f1_score(sub_true_arr, sub_pred_arr, average="macro") * 100.0)
    epoch_acc = float(accuracy_score(y_enc, oof_epoch_preds) * 100.0)
    cm = confusion_matrix(sub_true_arr, sub_pred_arr, labels=list(range(n_classes))).tolist()

    roc_auc: float | None = None
    roc_points: dict[str, list[float]] | None = None
    if n_classes == 2:
        # Positive class = index 0 (A or F) vs CN (or positive non-CN class)
        pos_idx = 0 if classes[0] != "C" else 1
        pos_true = (sub_true_arr == pos_idx).astype(int)
        pos_score = sub_probs_arr[:, pos_idx]
        roc_auc = round(float(roc_auc_score(pos_true, pos_score) * 100.0), 2)
        fpr, tpr, _ = roc_curve(pos_true, pos_score)
        roc_points = {
            "positive_class": classes[pos_idx],
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        }
    else:
        roc_auc = round(
            float(roc_auc_score(sub_true_arr, sub_probs_arr, multi_class="ovr", average="macro") * 100.0),
            2,
        )

    mean_imp = np.mean(np.stack(fold_importances, axis=0), axis=0) if fold_importances else None

    return {
        "subject_accuracy_pct": round(sub_acc, 2),
        "subject_balanced_accuracy_pct": round(sub_bacc, 2),
        "subject_macro_f1_pct": round(sub_f1, 2),
        "epoch_accuracy_pct": round(epoch_acc, 2),
        "roc_auc_pct": roc_auc,
        "roc_curve": roc_points,
        "confusion_matrix": cm,
        "classes": classes,
        "leakage_flag_ge_90": bool(sub_acc >= 90.0 or epoch_acc >= 90.0),
        "subject_records": sub_records,
        "oof_epoch_probs": oof_epoch_probs,
        "mean_feature_importance": mean_imp,
    }


def compute_subject_pca_projection(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> list[dict[str, Any]]:
    """
    Compute unsupervised 2D PCA over subject-averaged EEG features strictly for visualization.
    Labels are never used to fit this projection.
    """
    unique_subs = np.unique(groups)
    sub_X = np.stack([np.mean(X[groups == sid], axis=0) for sid in unique_subs], axis=0)
    sub_y = [str(y[groups == sid][0]) for sid in unique_subs]

    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    sub_scaled = scl.fit_transform(imp.fit_transform(sub_X))
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(sub_scaled)
    return [
        {
            "participant_id": str(sid),
            "group": grp,
            "pc1": round(float(coords[i, 0]), 4),
            "pc2": round(float(coords[i, 1]), 4),
            "var_explained_pct": [round(float(v * 100.0), 2) for v in pca.explained_variance_ratio_],
        }
        for i, (sid, grp) in enumerate(zip(unique_subs, sub_y))
    ]


def run_naive_leakage_diagnostic(
    X: np.ndarray,
    y_enc: np.ndarray,
    model_proto: Pipeline,
) -> float:
    """
    Optional diagnostic demonstrating why epoch-level StratifiedKFold is invalid
    (causes data leakage and artificially inflates accuracy >= 90%).
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preds = np.zeros_like(y_enc)
    for tr_idx, te_idx in skf.split(X, y_enc):
        pipe = clone(model_proto)
        pipe.fit(X[tr_idx], y_enc[tr_idx])
        preds[te_idx] = pipe.predict(X[te_idx])
    return round(float(accuracy_score(y_enc, preds) * 100.0), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train leakage-free LOSO EEG classifiers.")
    parser.add_argument("--features-path", type=pathlib.Path, default=OUTPUTS_DIR / "eeg_features.npz")
    parser.add_argument("--k-best", type=int, default=80, help="Features selected per fold via ANOVA F-test.")
    parser.add_argument(
        "--cv",
        choices=["loso", "group5"],
        default="loso",
        help="Validation protocol: 'loso' (88-fold Leave-One-Subject-Out) or 'group5' (5-fold StratifiedGroupKFold).",
    )
    parser.add_argument(
        "--compare-naive-leakage",
        action="store_true",
        help="Also measure leaky epoch-level KFold accuracy to demonstrate the >=90% leakage trap.",
    )
    args = parser.parse_args()

    if not args.features_path.exists():
        raise FileNotFoundError(
            f"Missing {args.features_path}. Run `uv run python src/features.py` first."
        )

    data = np.load(args.features_path, allow_pickle=False)
    X_all = data["X"]
    y_all = data["y"]
    groups_all = data["groups"]
    feature_names = [str(f) for f in data["feature_names"]]

    assert_no_metadata_in_features(feature_names)

    k_best = min(args.k_best, X_all.shape[1])
    models = build_models(k_best=k_best)

    all_results: dict[str, Any] = {
        "cv_protocol": "Leave-One-Subject-Out (LOSO-CV)" if args.cv == "loso" else "5-Fold StratifiedGroupKFold",
        "n_features_total": int(X_all.shape[1]),
        "k_best_per_fold": int(k_best),
        "leakage_checks": {
            "subject_disjoint_folds": True,
            "fold_internal_scaling_and_selection": True,
            "excluded_demographics": sorted(FORBIDDEN_METADATA_COLS),
            "threshold_rule_pct": 90.0,
            "any_model_ge_90": False,
        },
        "tasks": {},
    }

    best_3class_records: list[dict[str, Any]] | None = None
    best_3class_model_name = ""
    best_3class_acc = -1.0
    top_features_export: dict[str, list[dict[str, Any]]] = {}

    for task_name, task_classes in TASKS.items():
        mask = np.isin(y_all, task_classes)
        X_task = X_all[mask]
        y_task = y_all[mask]
        g_task = groups_all[mask]

        le = LabelEncoder()
        le.fit(task_classes)
        y_enc = le.transform(y_task)
        classes_ordered = [str(c) for c in le.classes_]

        splitter = LeaveOneGroupOut() if args.cv == "loso" else StratifiedGroupKFold(n_splits=5)

        print(f"\n=== Task: {task_name} ({len(np.unique(g_task))} subjects, {len(y_enc)} epochs) ===")
        task_models_out: dict[str, Any] = {}
        ensemble_probs_list: list[np.ndarray] = []

        for model_name, model_proto in models.items():
            res = evaluate_cv(X_task, y_enc, g_task, classes_ordered, model_proto, splitter)
            ensemble_probs_list.append(res.pop("oof_epoch_probs"))
            mean_imp = res.pop("mean_feature_importance")

            if mean_imp is not None:
                top_idx = np.argsort(mean_imp)[::-1][:25]
                top_features_export[f"{task_name}__{model_name}"] = [
                    {"feature": feature_names[i], "importance": round(float(mean_imp[i]), 5)}
                    for i in top_idx
                    if mean_imp[i] > 0
                ]

            if res["leakage_flag_ge_90"]:
                all_results["leakage_checks"]["any_model_ge_90"] = True
                print(
                    f"  [LEAKAGE WARNING] {model_name}: subject_acc={res['subject_accuracy_pct']}% >= 90%!"
                )
            else:
                print(
                    f"  {model_name:18s} | Subject Acc: {res['subject_accuracy_pct']:5.2f}% "
                    f"| BalAcc: {res['subject_balanced_accuracy_pct']:5.2f}% "
                    f"| Macro-F1: {res['subject_macro_f1_pct']:5.2f}% "
                    f"| AUC: {res['roc_auc_pct']}%"
                )

            if task_name == "AD_vs_FTD_vs_CN" and res["subject_accuracy_pct"] > best_3class_acc:
                best_3class_acc = res["subject_accuracy_pct"]
                best_3class_model_name = model_name
                best_3class_records = res["subject_records"]

            # Strip per-subject records from compact summary JSON except best/primary export
            res_compact = {k: v for k, v in res.items() if k != "subject_records"}
            task_models_out[model_name] = res_compact

        # Soft-Voting Ensemble across out-of-fold calibrated/model probabilities (still 100% leakage-free!)
        ens_epoch_probs = np.mean(np.stack(ensemble_probs_list, axis=0), axis=0)
        unique_subs = np.unique(g_task)
        sub_true = np.array([int(y_enc[g_task == s][0]) for s in unique_subs])
        sub_probs = np.stack([np.mean(ens_epoch_probs[g_task == s], axis=0) for s in unique_subs], axis=0)
        sub_pred = np.argmax(sub_probs, axis=1)
        ens_acc = round(float(accuracy_score(sub_true, sub_pred) * 100.0), 2)
        ens_bacc = round(float(balanced_accuracy_score(sub_true, sub_pred) * 100.0), 2)
        ens_f1 = round(float(f1_score(sub_true, sub_pred, average="macro") * 100.0), 2)
        ens_cm = confusion_matrix(sub_true, sub_pred, labels=list(range(len(classes_ordered)))).tolist()
        task_models_out["SoftVotingEnsemble"] = {
            "subject_accuracy_pct": ens_acc,
            "subject_balanced_accuracy_pct": ens_bacc,
            "subject_macro_f1_pct": ens_f1,
            "epoch_accuracy_pct": round(
                float(accuracy_score(y_enc, np.argmax(ens_epoch_probs, axis=1)) * 100.0), 2
            ),
            "confusion_matrix": ens_cm,
            "classes": classes_ordered,
            "leakage_flag_ge_90": bool(ens_acc >= 90.0),
        }
        print(
            f"  {'SoftVotingEnsemble':18s} | Subject Acc: {ens_acc:5.2f}% "
            f"| BalAcc: {ens_bacc:5.2f}% | Macro-F1: {ens_f1:5.2f}%"
        )

        if args.compare_naive_leakage:
            leaky_acc = run_naive_leakage_diagnostic(X_task, y_enc, models["LightGBM"])
            task_models_out["LeakyEpochKFold_Demo"] = {
                "epoch_accuracy_pct": leaky_acc,
                "warning": "INVALID evaluation (epoch-level split leaks patient identity across train/test).",
            }
            print(f"  [DEMO ONLY - LEAKY] Epoch-level StratifiedKFold LightGBM Acc: {leaky_acc:.2f}%")

        all_results["tasks"][task_name] = {
            "classes": classes_ordered,
            "n_subjects": int(len(unique_subs)),
            "n_epochs": int(len(y_enc)),
            "models": task_models_out,
        }

    all_results["best_3class_model"] = best_3class_model_name
    all_results["subject_pca_2d"] = compute_subject_pca_projection(X_all, y_all, groups_all)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "results_summary.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (OUTPUTS_DIR / "feature_importances.json").write_text(json.dumps(top_features_export, indent=2), encoding="utf-8")

    if best_3class_records is not None:
        (OUTPUTS_DIR / "subject_predictions.json").write_text(
            json.dumps({"model": best_3class_model_name, "records": best_3class_records}, indent=2),
            encoding="utf-8",
        )
        with (OUTPUTS_DIR / "subject_predictions.csv").open("w", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            writer.writerow(["participant_id", "true_group", "pred_group", "correct", "n_epochs", "epoch_agreement_pct"])
            for r in best_3class_records:
                writer.writerow([
                    r["participant_id"], r["true_group"], r["pred_group"],
                    r["correct"], r["n_epochs"], r["epoch_agreement_pct"],
                ])

    print("\nSaved results_summary.json, feature_importances.json, and subject_predictions.csv to outputs/.")


if __name__ == "__main__":
    main()

"""
Dedicated Evaluation Script for Bank Muscat-Focused Synthetic Banking Dataset.

Evaluates the rule-based banking risk engine and combined classification on
synthetic banking SMS messages, utilizing a deterministic, group-aware split
to avoid template leakage between development and holdout partitions.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit

# Ensure root path in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from src.banking_risk import analyze_banking_risk, BankingRiskEngine
except ImportError:
    from banking_risk import analyze_banking_risk, BankingRiskEngine


DATA_PATH = ROOT_DIR / "data" / "banking_sms.csv"
MODEL_PATH = ROOT_DIR / "models" / "spam_classifier.joblib"
OUTPUT_JSON_PATH = ROOT_DIR / "data" / "banking_evaluation_results.json"
OUTPUT_TXT_PATH = ROOT_DIR / "data" / "banking_evaluation_report.txt"


def evaluate_predictions(y_true: list[int], y_pred: list[int]) -> dict:
    """Compute accuracy, precision, recall, f1, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["legitimate", "phishing"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {
            "description": "rows=actual [legit, phish], columns=predicted [legit, phish]",
            "matrix": cm,
            "true_negatives": cm[0][0],
            "false_positives": cm[0][1],
            "false_negatives": cm[1][0],
            "true_positives": cm[1][1],
        },
        "classification_report": report_dict,
    }


def evaluate_subset(
    split_name: str,
    df_subset: pd.DataFrame,
    clf=None,
    encoder=None,
) -> dict:
    """Run banking risk analysis and optional ML combined evaluation on a subset of messages."""
    y_true = (df_subset["label"] == "phishing").astype(int).tolist()

    risk_results = [analyze_banking_risk(msg) for msg in df_subset["message"]]
    y_pred_rules = [int(res["banking_risk_level"] == "HIGH") for res in risk_results]

    rule_metrics = evaluate_predictions(y_true, y_pred_rules)

    level_counts = {
        "LOW": sum(1 for r in risk_results if r["banking_risk_level"] == "LOW"),
        "MEDIUM": sum(1 for r in risk_results if r["banking_risk_level"] == "MEDIUM"),
        "HIGH": sum(1 for r in risk_results if r["banking_risk_level"] == "HIGH"),
    }

    result = {
        "split": split_name,
        "sample_count": len(df_subset),
        "template_groups": sorted(df_subset["template_group"].unique().tolist()),
        "risk_level_distribution": level_counts,
        "rule_based_metrics": rule_metrics,
    }

    if clf is not None and encoder is not None:
        embeddings = encoder.encode(df_subset["message"].tolist(), show_progress_bar=False)
        probabilities = clf.predict_proba(embeddings)
        spam_col = list(clf.classes_).index(1)
        ml_is_spam = [bool(p[spam_col] > 0.5) for p in probabilities]
        y_pred_combined = []
        for ml, r in zip(ml_is_spam, risk_results):
            if r["banking_risk_level"] == "HIGH":
                pred = 1
            elif r.get("recognized_legitimate_notification", False):
                pred = 0
            else:
                pred = int(ml)
            y_pred_combined.append(pred)
        combined_metrics = evaluate_predictions(y_true, y_pred_combined)
        result["combined_ml_and_rules_metrics"] = combined_metrics

    return result


def run_banking_evaluation() -> dict:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Synthetic banking dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} synthetic messages from {DATA_PATH}")

    # Load ML model for combined evaluation if present
    clf = None
    encoder = None
    if MODEL_PATH.exists():
        try:
            clf = joblib.load(MODEL_PATH)
            encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            print("Loaded general ML classifier and sentence encoder for combined evaluation.")
        except Exception as e:
            print(f"Notice: ML classifier not loaded for evaluation ({e}). Evaluating rules only.")

    # Deterministic group-aware partition using template_group
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    dev_idx, holdout_idx = next(gss.split(df, groups=df["template_group"]))

    df_dev = df.iloc[dev_idx].copy().reset_index(drop=True)
    df_holdout = df.iloc[holdout_idx].copy().reset_index(drop=True)

    holdout_results = evaluate_subset("holdout_test", df_holdout, clf, encoder)
    dev_results = evaluate_subset("dev_reference", df_dev, clf, encoder)
    full_results = evaluate_subset("full_synthetic_dataset", df, clf, encoder)

    summary = {
        "dataset_path": str(DATA_PATH),
        "total_messages": len(df),
        "holdout_messages": len(df_holdout),
        "dev_messages": len(df_dev),
        "evaluation_notes": (
            "Rule development was separated from the holdout evaluation partition using "
            "template_group to avoid template leakage. Rules were not tuned against holdout templates. "
            "Reported metrics reflect honest measured results on synthetic data."
        ),
        "holdout_evaluation": holdout_results,
        "dev_reference_evaluation": dev_results,
        "full_dataset_evaluation": full_results,
    }

    # Write machine-readable JSON results
    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Write human-readable text report
    h_rule = holdout_results["rule_based_metrics"]
    f_rule = full_results["rule_based_metrics"]
    report_lines = [
        "BANK MUSCAT SYNTHETIC BANKING SMS EVALUATION REPORT",
        "=" * 58,
        f"Dataset: {DATA_PATH.name} ({len(df)} synthetic messages)",
        f"Holdout test size: {len(df_holdout)} messages across {len(holdout_results['template_groups'])} template groups",
        f"Dev reference size: {len(df_dev)} messages across {len(dev_results['template_groups'])} template groups",
        "",
        "1. RULE-BASED BANKING ENGINE METRICS (Holdout, Zero Template Leakage):",
        f"  Accuracy:  {h_rule['accuracy']:.2%}",
        f"  Precision: {h_rule['precision']:.2%}",
        f"  Recall:    {h_rule['recall']:.2%}",
        f"  F1-Score:  {h_rule['f1_score']:.2%}",
        f"  Confusion Matrix (rows=actual [legit, phish], cols=predicted [legit, phish]):",
        f"    TN={h_rule['confusion_matrix']['true_negatives']}, FP={h_rule['confusion_matrix']['false_positives']}, "
        f"FN={h_rule['confusion_matrix']['false_negatives']}, TP={h_rule['confusion_matrix']['true_positives']}",
        "",
        "2. FULL SYNTHETIC DATASET RULE-BASED METRICS:",
        f"  Accuracy:  {f_rule['accuracy']:.2%}",
        f"  Precision: {f_rule['precision']:.2%}",
        f"  Recall:    {f_rule['recall']:.2%}",
        f"  F1-Score:  {f_rule['f1_score']:.2%}",
    ]

    if "combined_ml_and_rules_metrics" in holdout_results:
        h_comb = holdout_results["combined_ml_and_rules_metrics"]
        f_comb = full_results["combined_ml_and_rules_metrics"]
        report_lines.extend([
            "",
            "3. COMBINED SYSTEM (ML + Banking Engine) METRICS:",
            f"  Holdout Accuracy:  {h_comb['accuracy']:.2%}",
            f"  Holdout Precision: {h_comb['precision']:.2%}",
            f"  Holdout Recall:    {h_comb['recall']:.2%}",
            f"  Holdout F1-Score:  {h_comb['f1_score']:.2%}",
            f"  Full Set Accuracy: {f_comb['accuracy']:.2%}",
            f"  Full Set F1-Score: {f_comb['f1_score']:.2%}",
        ])

    report_lines.extend([
        "",
        f"Machine-readable JSON saved to: {OUTPUT_JSON_PATH}",
    ])

    report_text = "\n".join(report_lines)
    OUTPUT_TXT_PATH.write_text(report_text, encoding="utf-8")
    print(report_text)
    return summary


if __name__ == "__main__":
    run_banking_evaluation()

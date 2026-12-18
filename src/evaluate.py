from pathlib import Path
import sys
import argparse

import joblib
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from src.banking_risk import analyze_banking_risk
except ImportError:
    from banking_risk import analyze_banking_risk

DATA_PATH = ROOT / "data" / "SMSSpamCollection"
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"
OUTPUT_PATH = ROOT / "data" / "evaluation_results.txt"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def banking_risk_score(message: str) -> int:
    """Use the centralized banking risk engine."""
    return analyze_banking_risk(message)["risk_score"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate general SMS spam classifier")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force re-training the Logistic Regression classifier instead of loading existing model",
    )
    args = parser.parse_args()

    df = pd.read_csv(
        DATA_PATH,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
    ).dropna()

    labels = (df["label"] == "spam").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        labels,
        test_size=0.15,
        random_state=42,
        stratify=labels,
    )

    encoder = SentenceTransformer(MODEL_NAME)

    if MODEL_PATH.exists() and not args.retrain:
        print(f"Loading existing classifier from: {MODEL_PATH}")
        clf = joblib.load(MODEL_PATH)
    else:
        print("Training fresh Logistic Regression classifier...")
        print("Encoding training messages...")
        X_train_embeddings = encoder.encode(
            X_train.tolist(),
            show_progress_bar=True,
        )
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_train_embeddings, y_train)
        joblib.dump(clf, MODEL_PATH)
        print(f"Freshly trained model saved to: {MODEL_PATH}")

    print("Encoding test messages...")
    X_test_embeddings = encoder.encode(
        X_test.tolist(),
        show_progress_bar=True,
    )

    predictions = clf.predict(X_test_embeddings)

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["ham", "spam"],
        zero_division=0,
    )

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    accuracy = accuracy_score(y_test, predictions)

    output = [
        "SMS SPAM DETECTOR - EVALUATION REPORT",
        "=" * 42,
        f"Dataset: {DATA_PATH.name}",
        f"Total messages: {len(df)}",
        f"Held-out test messages: {len(X_test)}",
        "Evaluation method: Logistic Regression model on test partition (15%).",
        "Sentence Transformer embeddings are used as fixed features.",
        "",
        f"Accuracy: {accuracy:.4f} ({accuracy:.2%})",
        "",
        "Classification report:",
        report,
        "Confusion matrix (rows=actual [ham, spam], columns=predicted [ham, spam]):",
        str(cm),
        "",
        "BANKING RISK RULE SMOKE TEST",
        "=" * 42,
    ]

    banking_cases = [
        (
            "Normal account credit",
            "Your account has been credited with INR 2500. Available balance is INR 12500.",
            0,
        ),
        (
            "KYC and account threat",
            "Your account will be blocked. Update KYC at http://fake-bank.example immediately.",
            1,
        ),
        (
            "OTP phishing",
            "Your bank account will be suspended. Share your OTP immediately to avoid deactivation.",
            1,
        ),
        (
            "Reward bait",
            "Congratulations! You won a cash reward. Pay a processing fee to claim it.",
            1,
        ),
        (
            "Card debit alert",
            "Debit alert: INR 800 spent using your card at a merchant.",
            0,
        ),
    ]

    correct = 0
    for name, message, expected in banking_cases:
        score = banking_risk_score(message)
        predicted = int(score >= 20)
        correct += int(predicted == expected)
        output.append(
            f"{name}: expected={expected}, predicted={predicted}, risk_score={score}"
        )

    output.extend([
        f"Smoke-test agreement: {correct}/{len(banking_cases)} "
        f"({correct / len(banking_cases):.2%})",
        "",
        "These five synthetic cases are a smoke test, not a representative",
        "banking dataset or a reliable estimate of real-world accuracy.",
    ])

    text = "\n".join(output)
    OUTPUT_PATH.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

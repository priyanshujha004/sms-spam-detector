import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import joblib

# Ensure root directory is on sys.path for robust imports across runners
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from src.banking_risk import analyze_banking_risk
except ImportError:
    from banking_risk import analyze_banking_risk

app = FastAPI(
    title="Banking SMS Spam & Phishing Detector",
    description=(
        "Detects potential spam in SMS messages and provides "
        "Bank Muscat-focused banking risk and phishing indicators."
    ),
    version="2.0.0",
)

encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

model_path = os.environ.get(
    "MODEL_PATH",
    str(Path(__file__).resolve().parent.parent.parent / "models" / "spam_classifier.joblib"),
)
clf = joblib.load(model_path)


class MessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)


class PredictionResponse(BaseModel):
    message: str
    spam_probability: float
    ml_is_spam: bool
    is_spam: bool
    banking_risk_level: str
    risk_score: int
    risk_indicators: list[str]
    recommendation: str


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: MessageRequest):
    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=422,
            detail="Message cannot be empty."
        )

    # Path A: General SMS Machine Learning Classifier
    embedding = encoder.encode([message])
    probabilities = clf.predict_proba(embedding)[0]
    spam_index = list(clf.classes_).index(1)
    probability = float(probabilities[spam_index])
    ml_is_spam = probability > 0.5

    # Path B: Banking-Specific Risk Engine
    risk = analyze_banking_risk(message)

    # Combined classification decision:
    # 1. Strong banking risk/phishing evidence always takes precedence: HIGH risk -> is_spam = True
    # 2. Explicitly recognized legitimate notifications (e.g. authentic OTP delivery with safety warnings)
    #    safely resolve ML false positives -> is_spam = False
    # 3. Otherwise, follow the general ML classifier decision
    if risk["banking_risk_level"] == "HIGH":
        is_spam = True
    elif risk.get("recognized_legitimate_notification", False):
        is_spam = False
    else:
        is_spam = ml_is_spam

    return PredictionResponse(
        message=message,
        spam_probability=round(probability * 100, 2),
        ml_is_spam=ml_is_spam,
        is_spam=is_spam,
        banking_risk_level=risk["banking_risk_level"],
        risk_score=risk["risk_score"],
        risk_indicators=risk["risk_indicators"],
        recommendation=risk["recommendation"],
    )

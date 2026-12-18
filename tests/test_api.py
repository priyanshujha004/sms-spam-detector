"""
Integration tests for FastAPI endpoints in src/api/main.py.
"""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from src.api.main import app, PredictionResponse


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_predict_legitimate_banking_message(client: TestClient):
    payload = {
        "message": (
            "Dear Customer, your Account ending in 4102 has been credited with OMR 450.000 "
            "on 24-Oct-2026. Available balance: OMR 1,120.500. Bank Muscat."
        )
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    # Validate against Pydantic schema
    validated = PredictionResponse(**data)
    assert validated.message == payload["message"].strip()
    assert validated.banking_risk_level == "LOW"
    assert validated.is_spam is False
    assert validated.risk_score < 20
    assert isinstance(validated.spam_probability, float)
    assert isinstance(validated.risk_indicators, list)


def test_predict_phishing_message(client: TestClient):
    payload = {
        "message": (
            "Bank Muscat Alert: Your ATM debit card has been blocked. Urgent KYC verification "
            "required. Update your Civil ID at http://bit.ly/bm-kyc2026"
        )
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    validated = PredictionResponse(**data)
    assert validated.banking_risk_level == "HIGH"
    assert validated.is_spam is True
    assert validated.risk_score >= 45
    assert len(validated.risk_indicators) > 0


def test_predict_empty_message(client: TestClient):
    response = client.post("/predict", json={"message": ""})
    assert response.status_code == 422


def test_predict_whitespace_only_message(client: TestClient):
    response = client.post("/predict", json={"message": "    \n\t   "})
    assert response.status_code == 422
    assert "Message cannot be empty" in response.text


def test_predict_missing_message_payload(client: TestClient):
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_invalid_payload_type(client: TestClient):
    response = client.post("/predict", json={"message": 12345})
    # Fastapi/Pydantic returns 422 for non-string
    assert response.status_code == 422


def test_predict_max_length_validation(client: TestClient):
    # Message exceeding 5000 characters
    long_msg = "A" * 5001
    response = client.post("/predict", json={"message": long_msg})
    assert response.status_code == 422


def test_combined_decision_logic(client: TestClient):
    # Message that is high risk banking phishing should have is_spam=True
    phish_msg = (
        "Bank Muscat Fraud Unit: Your account is suspended. Reply with OTP immediately "
        "to avoid permanent cancellation."
    )
    res = client.post("/predict", json={"message": phish_msg}).json()
    assert res["banking_risk_level"] == "HIGH"
    assert res["is_spam"] is True

    # Legitimate OTP delivery should have is_spam=False and banking_risk_level="LOW"
    otp_msg = (
        "Your OTP for Bank Muscat Internet Banking login is 839201. Valid for 3 minutes. "
        "Do not share this OTP with anyone, including bank staff."
    )
    res_otp = client.post("/predict", json={"message": otp_msg}).json()
    assert res_otp["banking_risk_level"] == "LOW"
    assert res_otp["is_spam"] is False


def test_regression_persistent_legitimate_otp_false_positive(client: TestClient):
    """
    Regression test for the exact target message:
    'Your one-time password for the transaction is 482913. Valid for 5 minutes. Do not share this OTP with anyone.'
    Must return is_spam: false while preserving ML signals (spam_probability and ml_is_spam) for transparency.
    """
    msg = (
        "Your one-time password for the transaction is 482913. Valid for 5 minutes. "
        "Do not share this OTP with anyone."
    )
    res = client.post("/predict", json={"message": msg}).json()
    # Preserves ML probability transparency
    assert isinstance(res["spam_probability"], float)
    assert res["spam_probability"] > 50.0
    assert res["ml_is_spam"] is True
    # Combined decision correctly resolves to False
    assert res["is_spam"] is False
    assert res["banking_risk_level"] == "LOW"
    assert res["risk_score"] == 0
    assert len(res["risk_indicators"]) == 0


def test_regression_legitimate_otp_with_malicious_request_must_be_spam(client: TestClient):
    """
    Ensure legitimate-looking OTP wording does NOT override strong phishing evidence.
    """
    msg = (
        "Your one-time password for the transaction is 482913. Valid for 5 minutes. "
        "Click http://bankmuscat-auth.xyz/verify to confirm or your card will be blocked."
    )
    res = client.post("/predict", json={"message": msg}).json()
    assert res["banking_risk_level"] == "HIGH"
    assert res["is_spam"] is True


def test_regression_otp_disclosure_phishing_must_be_spam(client: TestClient):
    msg = (
        "Bank Muscat: Your account is on hold. Reply with your OTP code 482913 "
        "immediately to avoid permanent deactivation."
    )
    res = client.post("/predict", json={"message": msg}).json()
    assert res["banking_risk_level"] == "HIGH"
    assert res["is_spam"] is True


def test_regression_ordinary_credit_debit_alerts_are_not_spam(client: TestClient):
    credit_msg = (
        "Dear Customer, your Account ending in 4102 has been credited with OMR 450.000 "
        "on 24-Oct-2026. Available balance: OMR 1,120.500. Bank Muscat."
    )
    res_credit = client.post("/predict", json={"message": credit_msg}).json()
    assert res_credit["is_spam"] is False
    assert res_credit["banking_risk_level"] == "LOW"

    debit_msg = (
        "Bank Muscat Debit Card ending 5519 was used for POS purchase of OMR 18.700 "
        "at Lulu Hypermarket on 25-Oct. Avail Bal: OMR 345.200."
    )
    res_debit = client.post("/predict", json={"message": debit_msg}).json()
    assert res_debit["is_spam"] is False
    assert res_debit["banking_risk_level"] == "LOW"

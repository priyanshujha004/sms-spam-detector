"""
Automated Unit Tests for Bank Muscat Banking Risk Detection Engine.
"""

from __future__ import annotations

import pytest

from src.banking_risk import (
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    RECOMMENDATION_HIGH,
    RECOMMENDATION_LOW,
    RECOMMENDATION_MEDIUM,
    RISK_LEVEL_HIGH,
    RISK_LEVEL_LOW,
    RISK_LEVEL_MEDIUM,
    BankingRiskEngine,
    analyze_banking_risk,
)


@pytest.fixture
def engine():
    return BankingRiskEngine()


# -------------------------------------------------------------
# 1. HIGH-Risk Phishing Messages
# -------------------------------------------------------------
def test_high_risk_kyc_and_suspension_threat():
    msg = (
        "Dear Bank Muscat customer, your account has been suspended due to expired "
        "Civil ID. Update KYC immediately at http://bm-kyc-update.xyz"
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_HIGH
    assert result["risk_score"] >= HIGH_RISK_THRESHOLD
    assert any("suspension" in ind.lower() for ind in result["risk_indicators"])
    assert any("kyc" in ind.lower() for ind in result["risk_indicators"])
    assert result["recommendation"] == RECOMMENDATION_HIGH


def test_high_risk_impersonation_and_credential_theft():
    msg = (
        "Bank Muscat Fraud Unit: Transaction of OMR 450 is pending. Please provide "
        "OTP to cancel fraudulent charge immediately."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_HIGH
    assert result["risk_score"] >= HIGH_RISK_THRESHOLD
    assert any("credentials" in ind.lower() for ind in result["risk_indicators"])
    assert any("impersonation" in ind.lower() for ind in result["risk_indicators"])


# -------------------------------------------------------------
# 2. MEDIUM-Risk Suspicious Messages
# -------------------------------------------------------------
def test_medium_risk_suspicious_message():
    msg = (
        "Bank Muscat Customer Notice: Urgent announcement regarding online banking. "
        "Please visit https://www.bankmuscat.com/update for details."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_MEDIUM
    assert MEDIUM_RISK_THRESHOLD <= result["risk_score"] < HIGH_RISK_THRESHOLD
    assert result["recommendation"] == RECOMMENDATION_MEDIUM


# -------------------------------------------------------------
# 3. LOW-Risk Legitimate Messages
# -------------------------------------------------------------
def test_low_risk_legitimate_credit_alert():
    msg = (
        "Dear Customer, your Account ending in 4102 has been credited with OMR 450.000 "
        "on 24-Oct-2026. Available balance: OMR 1,120.500. Bank Muscat."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_LOW
    assert result["risk_score"] < MEDIUM_RISK_THRESHOLD
    assert len(result["risk_indicators"]) == 0
    assert result["recommendation"] == RECOMMENDATION_LOW


def test_low_risk_legitimate_debit_alert():
    msg = (
        "Bank Muscat Debit Card ending 5519 was used for POS purchase of OMR 18.700 "
        "at Lulu Hypermarket on 25-Oct. Avail Bal: OMR 345.200."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_LOW
    assert result["risk_score"] < MEDIUM_RISK_THRESHOLD
    assert len(result["risk_indicators"]) == 0


def test_low_risk_legitimate_balance_notification():
    msg = (
        "Dear Customer, available balance in your Bank Muscat Account 4920 is "
        "OMR 890.350. Ledger balance: OMR 890.350."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_LOW
    assert result["risk_score"] == 0


# -------------------------------------------------------------
# 4. Legitimate OTP Delivery vs OTP Disclosure Requests
# -------------------------------------------------------------
def test_legitimate_otp_delivery_does_not_trigger_theft():
    msg = (
        "Your OTP for Bank Muscat Internet Banking login is 839201. Valid for 3 minutes. "
        "Do not share this OTP with anyone, including bank staff."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_LOW
    assert not any("credentials" in ind.lower() for ind in result["risk_indicators"])


def test_otp_disclosure_request_triggers_theft():
    msg = (
        "Bank Muscat: Your account is on hold. Reply with your 6-digit OTP immediately "
        "to avoid permanent deactivation."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_HIGH
    assert any("credentials" in ind.lower() for ind in result["risk_indicators"])


# -------------------------------------------------------------
# 5. Messages Containing URLs
# -------------------------------------------------------------
def test_legitimate_url_scores_low_or_medium_not_automatic_high():
    msg = (
        "Discover the benefits of green home financing. Explore solar energy financing "
        "solutions at https://www.bankmuscat.com. Terms apply."
    )
    result = analyze_banking_risk(msg)
    # Generic URL without phishing indicators should be LOW risk
    assert result["banking_risk_level"] == RISK_LEVEL_LOW
    assert result["risk_score"] == 10
    assert any("unverified url" in ind.lower() for ind in result["risk_indicators"])


def test_suspicious_shortener_url_triggers_higher_weight():
    msg = (
        "Bank Muscat: Urgent update to mobile banking terms. Log in to your account through "
        "http://bit.ly/bankmuscat-login to agree and keep access."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_HIGH
    assert any("suspicious or deceptive url" in ind.lower() for ind in result["risk_indicators"])


# -------------------------------------------------------------
# 6. Fake Account Suspension Threats & Unverified Call Scams
# -------------------------------------------------------------
def test_fake_card_suspension_with_whatsapp_number():
    msg = (
        "Bank Muscat: Dear customer your ATM card has been blocked. For assistance and "
        "reactivating card contact bank support WhatsApp +96891238472."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_HIGH
    assert any("suspension" in ind.lower() for ind in result["risk_indicators"])
    assert any("whatsapp" in ind.lower() or "mobile" in ind.lower() for ind in result["risk_indicators"])


# -------------------------------------------------------------
# 7. Reward & Payment Scams
# -------------------------------------------------------------
def test_fake_reward_with_advance_fee():
    msg = (
        "Bank Muscat: Your mobile number won 25,000 OMR Ramadan cash reward! Pay 30 OMR "
        "processing fee to release funds. Call 94810293 to claim."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_HIGH
    assert any("prizes" in ind.lower() or "reward" in ind.lower() for ind in result["risk_indicators"])


def test_safe_account_transfer_scam():
    msg = (
        "Bank Muscat Security: Your account is compromised. Transfer your money immediately "
        "to CBO secure safe account IBAN OM8901234567890 to protect funds."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_HIGH
    assert any("transfer funds" in ind.lower() for ind in result["risk_indicators"])


# -------------------------------------------------------------
# 8. Educational Security Bulletin
# -------------------------------------------------------------
def test_security_awareness_advisory_is_low_risk():
    msg = (
        "Bank Muscat Security Alert: Bank Muscat will never call or SMS asking for your "
        "OTP, PIN, password, or card CVV. Stay vigilant against fraud."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_LOW
    assert not any("credentials" in ind.lower() for ind in result["risk_indicators"])


# -------------------------------------------------------------
# 9. Regression Tests for Legitimate Notification Signals
# -------------------------------------------------------------
def test_regression_legitimate_otp_with_safety_advisory():
    """Verify exact target message is recognized as legitimate notification with 0 risk score."""
    msg = (
        "Your one-time password for the transaction is 482913. Valid for 5 minutes. "
        "Do not share this OTP with anyone."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_LOW
    assert result["risk_score"] == 0
    assert result["recognized_legitimate_notification"] is True
    assert len(result["risk_indicators"]) == 0


def test_regression_legitimate_otp_combined_with_malicious_request():
    """Ensure legitimate-looking OTP wording NEVER overrides strong phishing evidence."""
    msg = (
        "Your one-time password for the transaction is 482913. Valid for 5 minutes. "
        "Click http://bankmuscat-auth.xyz/verify to confirm or your card will be blocked."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_HIGH
    assert result["recognized_legitimate_notification"] is False
    assert any("suspicious or deceptive url" in ind.lower() for ind in result["risk_indicators"])
    assert any("suspension" in ind.lower() for ind in result["risk_indicators"])


def test_regression_otp_disclosure_phishing_not_legitimate():
    msg = (
        "Bank Muscat Alert: Your account is on hold. Reply with your OTP code 482913 "
        "immediately to avoid permanent deactivation."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_HIGH
    assert result["recognized_legitimate_notification"] is False
    assert any("credentials" in ind.lower() for ind in result["risk_indicators"])


def test_regression_ordinary_credit_alert_recognized():
    msg = (
        "Dear Customer, your Account ending in 4102 has been credited with OMR 450.000 "
        "on 24-Oct-2026. Available balance: OMR 1,120.500. Bank Muscat."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_LOW
    assert result["risk_score"] == 0
    assert result["recognized_legitimate_notification"] is True


def test_regression_ordinary_debit_alert_recognized():
    msg = (
        "Bank Muscat Debit Card ending 5519 was used for POS purchase of OMR 18.700 "
        "at Lulu Hypermarket on 25-Oct. Avail Bal: OMR 345.200."
    )
    result = analyze_banking_risk(msg)
    assert result["banking_risk_level"] == RISK_LEVEL_LOW
    assert result["risk_score"] == 0
    assert result["recognized_legitimate_notification"] is True

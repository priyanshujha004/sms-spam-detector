"""
Bank Muscat-Focused Banking Risk Detection Engine.

Analyzes SMS text for indicators of banking fraud, phishing, credential theft,
account threats, and social engineering in a Bank Muscat banking context.
"""

from __future__ import annotations

import re
from typing import TypedDict


# --- Threshold Constants ---
HIGH_RISK_THRESHOLD: int = 45
MEDIUM_RISK_THRESHOLD: int = 20

# --- Weight Constants ---
WEIGHT_CREDENTIAL_THEFT: int = 40
WEIGHT_ACCOUNT_SUSPENSION_THREAT: int = 25
WEIGHT_KYC_VERIFICATION_PRESSURE: int = 25
WEIGHT_BANK_IMPERSONATION: int = 20
WEIGHT_SUSPICIOUS_URL: int = 20
WEIGHT_UNVERIFIED_GENERIC_URL: int = 10
WEIGHT_PRIZE_REWARD_BAIT: int = 25
WEIGHT_PAYMENT_TRANSFER_PRESSURE: int = 25
WEIGHT_UNAUTHORIZED_ACTIVITY_PANIC: int = 25
WEIGHT_URGENCY_PRESSURE: int = 10
WEIGHT_SUSPICIOUS_CONTACT_CHANNEL: int = 20

# --- Risk Levels ---
RISK_LEVEL_LOW: str = "LOW"
RISK_LEVEL_MEDIUM: str = "MEDIUM"
RISK_LEVEL_HIGH: str = "HIGH"

# --- Recommendations ---
RECOMMENDATION_HIGH: str = (
    "High risk of banking phishing or credential theft. Do not click links, call "
    "unverified numbers, or disclose OTPs, PINs, or credentials. Verify directly "
    "through official Bank Muscat channels (e.g., mobile banking app or call 24795555)."
)
RECOMMENDATION_MEDIUM: str = (
    "Suspicious banking indicators detected. Exercise caution and do not disclose "
    "sensitive details or click unverified links. Independently verify the request "
    "through Bank Muscat's official app or verified contact center."
)
RECOMMENDATION_LOW: str = (
    "No high-risk banking fraud indicators detected by current rules. Always ensure "
    "messages are from legitimate bank channels before acting on financial requests."
)


class BankingRiskResult(TypedDict):
    banking_risk_level: str
    risk_score: int
    risk_indicators: list[str]
    recommendation: str
    recognized_legitimate_notification: bool


# -------------------------------------------------------------
# Regular Expressions for Legitimate Banking Signals
# -------------------------------------------------------------

# Legitimate OTP delivery patterns (identifies explicit code issuance)
LEGITIMATE_OTP_DELIVERY_REGEX = re.compile(
    r"(?:\b(?:your\s+)?(?:one[- ]time\s+(?:password|passcode)|otp|verification\s+code|security\s+code)\b.{0,45}\b(?:is\s*[:\s]?\s*\d{4,8}|:\s*\d{4,8})\b)"
    r"|(?:\b\d{4,8}\s+is\s+your\s+(?:one[- ]time\s+(?:password|passcode)|otp|verification\s+code|code)\b)"
    r"|(?:\buse\s+(?:verification\s+code|code|otp)?\s*\d{4,8}\s+to\s+(?:authenticate|verify|complete|login)\b)"
    r"|(?:\botp\s+(?:for\s+[\w\s]{1,30})?\d{4,8}\s+for\s+(?:online\s+payment|transaction|transfer)\b)"
    r"|(?:\botp\s+\d{4,8}\s+for\b)",
    re.IGNORECASE,
)

# Legitimate OTP context markers: validity period, transaction context, or safety advisories
LEGITIMATE_OTP_CONTEXT_REGEX = re.compile(
    r"(?:\bvalid\s+for\s+\d+\s*(?:mins?|minutes?|seconds?|secs?)\b)"
    r"|(?:\bfor\s+(?:the\s+)?(?:transaction|transfer|payment|login|beneficiary|purchase|profile\s+update|registration)\b)"
    r"|(?:\b(?:do\s+not|never)\s+share\b|\bwill\s+never\s+ask\b|\bnever\s+disclose\b|\bkeep\s+(?:this\s+code\s+)?confidential\b)",
    re.IGNORECASE,
)

# Legitimate transaction alerts (credit/debit notifications)
LEGITIMATE_TX_ALERT_REGEX = re.compile(
    r"(?:\b(?:account|acct|card)\b.{0,40}\b(?:credited|debited)\s+(?:with|for)\s+(?:omr|inr|usd|\$|aed|ro)\b)"
    r"|(?:\b(?:salary\s+credit|inward\s+remittance|cash\s+deposit|pos\s+purchase|atm\s+withdrawal)\b.{0,40}\b(?:of\s+)?(?:omr|inr|usd|\$|aed|ro)\b)",
    re.IGNORECASE,
)


# -------------------------------------------------------------
# Regular Expressions for Fraud Pattern Detection
# -------------------------------------------------------------

# URL detection patterns
URL_REGEX = re.compile(
    r"https?://\S+|www\.\S+|\b[a-zA-Z0-9-]+\.(?:com|net|org|info|xyz|top|site|click|online|live|club|co|vip|biz|tk|cc|rest|app)\b(?:/[^\s]*)?",
    re.IGNORECASE,
)
SUSPICIOUS_URL_SHORTENER_REGEX = re.compile(
    r"\b(?:bit\.ly|tinyurl\.com|t\.co|is\.gd|cutt\.ly|rb\.gy|shorturl\.at|goo\.gl|tiny\.cc)\b",
    re.IGNORECASE,
)
SUSPICIOUS_TLD_REGEX = re.compile(
    r"\.(?:xyz|top|site|click|online|live|club|work|vip|tk|cc|buzz|link|rest|app)(?:/|\b)",
    re.IGNORECASE,
)
IP_ADDRESS_URL_REGEX = re.compile(
    r"https?://(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/\S*)?",
    re.IGNORECASE,
)
DECEPTIVE_BANK_DOMAIN_REGEX = re.compile(
    r"(?:bankmuscat|muscatbank|muscat-bank|bank-muscat|oman-bank|cbo-oman)[^.\s/]*\.(?:xyz|top|site|click|info|net|org|live|online|tk|cc|vip)",
    re.IGNORECASE,
)

# Protective OTP warning regex - legitimate bank messages advising user NOT to share credentials
PROTECTIVE_OTP_ADVISORY_REGEX = re.compile(
    r"(?:\b(?:do\s+not|never|will\s+never|should\s+not|don't)\s+(?:share|disclose|give|provide|tell|reveal|send)\b.{0,40}\b(?:otp|password|pin|cvv|code|secret)\b)"
    r"|(?:\b(?:otp|password|pin|cvv|code)\b.{0,40}\b(?:do\s+not|never|will\s+never|don't)\s+(?:share|disclose|give|reveal)\b)"
    r"|(?:\b(?:bank\s*muscat|bank)\s+(?:will\s+never|does\s+not)\s+ask\b)"
    r"|(?:\b(?:beware\s+of|stay\s+vigilant\s+against)\s+fraud\b)",
    re.IGNORECASE,
)

# Active credential solicitation regex - asking user to share, send, or submit credentials
ACTIVE_CREDENTIAL_THEFT_REGEX = re.compile(
    r"(?:\b(?:please|kindly|urgently)?\s*(?:share|send|provide|submit|reply\s+with|enter|forward|disclose)\b.{0,50}\b(?:otp|one[- ]time\s+password|pin|password|passcode|cvv|security\s+code|card\s+details|login\s+details|credentials)\b)"
    r"|(?:\b(?:otp|one[- ]time\s+password|pin|password|passcode|cvv|security\s+code)\b.{0,50}\b(?:is\s+required|must\s+be\s+sent|to\s+unblock|to\s+cancel|to\s+verify|to\s+avoid\s+block|for\s+verification)\b)"
    r"|(?:\b(?:send|share)\s+your\s+(?:6[- ]digit|4[- ]digit)\s+code\b)",
    re.IGNORECASE,
)

# External login portal / Web credential harvesting
WEB_CREDENTIAL_PHISHING_REGEX = re.compile(
    r"(?:\b(?:log\s*in|sign\s*in|re-?authenticat(?:e|ion)|enter\s+credentials|verify\s+(?:login|credentials|account|card|phone|profile)|download\s+and\s+verify)\b.{0,70}(?:https?://|www\.|bit\.ly|tinyurl|\.xyz|\.top|\.site|\.online|\.click|\.club|\.live|\.app|\.cc|\.tk))"
    r"|(?:\b(?:https?://|www\.|bit\.ly|tinyurl|\.xyz|\.top|\.site|\.online|\.click|\.club|\.live|\.app|\.cc|\.tk)\S*\b.{0,70}\b(?:to\s+(?:log\s*in|sign\s*in|agree|verify|unblock|authenticate|keep\s+access|avoid\s+account\s+suspension|prevent\s+account\s+block))\b)",
    re.IGNORECASE,
)

# Account/card suspension or deactivation threats
ACCOUNT_SUSPENSION_REGEX = re.compile(
    r"(?:\b(?:account|card|debit\s*card|atm\s*card|banking\s*services?|online\s*banking)\b.{0,50}\b(?:blocked|suspend(?:ed)?|deactivat(?:ed|ion)?|frozen|restrict(?:ed)?|disabled|locked|terminated|cancelled)\b)"
    r"|(?:\b(?:blocked|suspend(?:ed)?|deactivat(?:ed|ion)?|frozen|restrict(?:ed)?|disabled|locked)\b.{0,50}\b(?:account|card|bank|services?)\b)"
    r"|(?:\b(?:account|card)\b.{0,40}\b(?:will\s+be\s+(?:closed|suspended|blocked|deactivated)|has\s+been\s+restricted|temporary\s+block)\b)"
    r"|(?:\b(?:avoid|prevent)\s+(?:permanent\s+deactivation|account\s+suspension|account\s+block|card\s+cancellation)\b)",
    re.IGNORECASE,
)

# Urgent KYC or Civil ID verification requests
KYC_VERIFICATION_REGEX = re.compile(
    r"(?:\b(?:kyc|know\s*your\s*customer|civil\s*id|resident\s*card|national\s*id)\b.{0,60}\b(?:update|updat(?:ed|ing)?|verify|verification|expire(?:d)?|suspend(?:ed)?|renewal|renew|submit|upload)\b)"
    r"|(?:\b(?:update|verify|renew|upload)\b.{0,60}\b(?:kyc|civil\s*id|resident\s*card|national\s*id)\b)",
    re.IGNORECASE,
)

# Bank Impersonation / Fraud unit / Authority pressure
BANK_IMPERSONATION_REGEX = re.compile(
    r"(?:\b(?:bank\s*muscat|bankmuscat|muscat\s*bank)\b.{0,50}\b(?:fraud(?:\s*(?:dept|department|team|unit|prevention))?|security(?:\s*(?:officer|desk|team|unit|division|department|alert))?|customer\s*(?:care|support|helpline)|head\s*office|central\s*bank|cbo|it\s*security)\b)"
    r"|(?:\b(?:cbo|central\s*bank\s*of\s*oman|royal\s*oman\s*police|rop)\b.{0,60}\b(?:bank\s*muscat|bank\s*account|debit\s*card|banking)\b)"
    r"|(?:\b(?:official\s+notice|bank\s+security\s+alert|security\s+department)\b.{0,40}\b(?:action\s+required|immediate\s+action)\b)",
    re.IGNORECASE,
)

# Fraudulent rewards, lottery, and prize bait
PRIZE_REWARD_REGEX = re.compile(
    r"(?:\b(?:congratulations|awarded|selected)\b.{0,75}\b(?:won|winner|reward|cash\s*prize|gift|omr|rials?|lottery|lucky\s*draw)\b)"
    r"|(?:\b(?:you\s+have\s+won|claim\s+reward|cashback\s+reward|anniversary\s+(?:draw|prize|reward)|ramadan\s+(?:promotion|prize)|lucky\s+draw\s+winner|special\s+grant)\b)"
    r"|(?:\b(?:transfer\s+fee|processing\s+fee|clearance\s+fee)\b.{0,50}\b(?:claim|release|receive|prize|loan)\b)"
    r"|(?:\b(?:instant\s*loan|pre[- ]approved\s*loan)\b.{0,50}\b(?:zero\s*interest|no\s*documents?|transfer\s*fee)\b)"
    r"|(?:\b(?:points|loyalty\s*points)\b.{0,50}\b(?:convert(?:ed)?|redeem|claim)\b.{0,30}\b(?:cash|omr)\b)",
    re.IGNORECASE,
)

# Payment and transfer pressure / Safe account scam
PAYMENT_TRANSFER_SCAM_REGEX = re.compile(
    r"(?:\b(?:transfer|move|send|pay)\b.{0,30}\b(?:money|funds|balance|all\s+funds)\b.{0,70}\b(?:safe|reserve|secure|investigation|safety|clearing|unknown)\s*(?:account|safe\s*account)?\b)"
    r"|(?:\b(?:transfer\s*(?:money|funds|all\s+funds)|send\s*money|pay\s*now|move\s+your\s+balance)\b.{0,70}\b(?:safe\s*account|reserve\s*account|secure\s*account|investigation\s*account|safety\s*account|clearing\s*account|unknown\s*account)\b)"
    r"|(?:\b(?:transfer\s+all\s+funds|move\s+your\s+balance|send\s+money)\b.{0,60}\b(?:protect|safety|security|seizure|court\s+freeze)\b)"
    r"|(?:\b(?:processing\s*fee|clearance\s*fee|activation\s*fee|cancellation\s*processing\s*fee|release\s*fee)\b.{0,50}\b(?:pay|required|stop|clear|restore)\b)",
    re.IGNORECASE,
)

# Unauthorized transaction panicbait
UNAUTHORIZED_PANIC_REGEX = re.compile(
    r"(?:\b(?:unauthorized\s+(?:transaction|activity|charge|debit|payment|login)|fraudulent\s+(?:activity|transaction)|suspicious\s+transaction)\b.{0,70}\b(?:if\s+not\s+you|did\s+not\s+authorize|cancel|dispute|call|click|contact)\b)"
    r"|(?:\b(?:payment\s+of\s+omr|purchase\s+of\s+omr|wire\s+transfer\s+of\s+omr|debited\s+from\s+bank\s*muscat)\b.{0,70}\b(?:if\s+(?:you\s+)?did\s+not\s+authorize|if\s+not\s+you|cancel\s+immediately|dispute|stop\s+payment)\b)"
    r"|(?:\b(?:card\s+cloning|unauthorized\s+device|login\s+attempt\s+from)\b)",
    re.IGNORECASE,
)

# Urgent or pressuring language
URGENCY_PRESSURE_REGEX = re.compile(
    r"\b(?:urgent|urgently|immediately|within\s+\d+\s+hours?|within\s+\d+\s+minutes?|act\s+now|final\s+warning|account\s+will\s+be\s+terminated|deadline|action\s+required\s+within|before\s+midnight)\b",
    re.IGNORECASE,
)

# Directing to unverified personal mobile / WhatsApp instead of official bank numbers
SUSPICIOUS_CONTACT_CHANNEL_REGEX = re.compile(
    r"(?:\b(?:whatsapp|call|contact)\b.{0,30}\b(?:at|\:|\s)\s*(?:\+?968\s*)?[79]\d{7}\b)"
    r"|(?:\b(?:contact\s+(?:manager|agent|support|officer|desk)|helpline)\b.{0,30}\b(?:whatsapp|[79]\d{7})\b)",
    re.IGNORECASE,
)


class BankingRiskEngine:
    """Rule-based security and fraud-pattern analyzer for banking SMS messages."""

    def __init__(
        self,
        high_threshold: int = HIGH_RISK_THRESHOLD,
        medium_threshold: int = MEDIUM_RISK_THRESHOLD,
    ) -> None:
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold

    def analyze(self, message: str) -> BankingRiskResult:
        """
        Evaluate an SMS message for Bank Muscat and general banking fraud patterns.

        Returns a structured result containing:
          - banking_risk_level: "LOW", "MEDIUM", or "HIGH"
          - risk_score: integer between 0 and 100
          - risk_indicators: list of matched descriptive indicator labels
          - recommendation: guidance for customer protection
        """
        text = message.strip()
        indicators: list[str] = []
        score: int = 0

        # Check for protective/educational context (e.g. Bank Muscat warning users NOT to share OTP)
        has_protective_warning = bool(PROTECTIVE_OTP_ADVISORY_REGEX.search(text))

        # 1. OTP and Credential Theft
        # Distinguish legitimate OTP delivery (protective warnings) from active solicitation
        is_credential_solicitation = bool(ACTIVE_CREDENTIAL_THEFT_REGEX.search(text))

        if is_credential_solicitation and not has_protective_warning:
            indicators.append("Request to disclose sensitive credentials (OTP, PIN, password, or CVV)")
            score += WEIGHT_CREDENTIAL_THEFT

        # 2. Web Credential Harvesting / External Login Portal
        if WEB_CREDENTIAL_PHISHING_REGEX.search(text):
            indicators.append("Directs user to an external link or portal to log in, authenticate, or submit credentials")
            score += WEIGHT_CREDENTIAL_THEFT

        # 3. Account Blocking and Suspension Threats
        if ACCOUNT_SUSPENSION_REGEX.search(text) and not has_protective_warning:
            indicators.append("Threat of account, card, or banking service suspension")
            score += WEIGHT_ACCOUNT_SUSPENSION_THREAT

        # 4. Urgent KYC / Civil ID Verification Phishing
        if KYC_VERIFICATION_REGEX.search(text) and not has_protective_warning:
            indicators.append("Urgent request to update or verify KYC / Civil ID")
            score += WEIGHT_KYC_VERIFICATION_PRESSURE

        # 5. Bank Impersonation / Fraud unit authority pressure
        if BANK_IMPERSONATION_REGEX.search(text) and not has_protective_warning:
            indicators.append("Impersonation of bank security, fraud department, or official authority")
            score += WEIGHT_BANK_IMPERSONATION

        # 6. Suspicious URLs and Domains
        url_matches = URL_REGEX.findall(text)
        if url_matches:
            is_suspicious_url = False
            for url in url_matches:
                if (
                    SUSPICIOUS_URL_SHORTENER_REGEX.search(url)
                    or SUSPICIOUS_TLD_REGEX.search(url)
                    or IP_ADDRESS_URL_REGEX.search(url)
                    or DECEPTIVE_BANK_DOMAIN_REGEX.search(url)
                ):
                    is_suspicious_url = True
                    break

            if is_suspicious_url:
                indicators.append(
                    "Contains a suspicious or deceptive URL pattern (shortener, suspicious domain, or IP address)"
                )
                score += WEIGHT_SUSPICIOUS_URL
            else:
                indicators.append("Contains an unverified URL or domain requiring caution")
                score += WEIGHT_UNVERIFIED_GENERIC_URL

        # 7. Fraudulent Rewards, Lotteries, and Financial Offers
        if PRIZE_REWARD_REGEX.search(text) and not has_protective_warning:
            indicators.append("Baiting with fraudulent prizes, lottery, cashback, or loan offers")
            score += WEIGHT_PRIZE_REWARD_BAIT

        # 8. Payment and Transfer Scams (Safe account / Fee scam)
        if PAYMENT_TRANSFER_SCAM_REGEX.search(text) and not has_protective_warning:
            indicators.append("Urgent pressure to transfer funds or pay fees to unverified accounts")
            score += WEIGHT_PAYMENT_TRANSFER_PRESSURE

        # 9. Unauthorized Activity Panic
        if UNAUTHORIZED_PANIC_REGEX.search(text) and not has_protective_warning:
            indicators.append("Manufactured panic over unauthorized transactions requiring immediate action")
            score += WEIGHT_UNAUTHORIZED_ACTIVITY_PANIC

        # 10. Urgent or Pressuring Language
        if URGENCY_PRESSURE_REGEX.search(text) and not has_protective_warning:
            indicators.append("Urgent or pressuring language designed to force immediate action")
            score += WEIGHT_URGENCY_PRESSURE

        # 11. Suspicious Contact Channel
        if SUSPICIOUS_CONTACT_CHANNEL_REGEX.search(text):
            indicators.append("Directs to unverified personal mobile or WhatsApp for bank support")
            score += WEIGHT_SUSPICIOUS_CONTACT_CHANNEL

        # Cap score at 100
        score = min(score, 100)

        # Assign risk level and guidance
        if score >= self.high_threshold:
            level = RISK_LEVEL_HIGH
            recommendation = RECOMMENDATION_HIGH
        elif score >= self.medium_threshold:
            level = RISK_LEVEL_MEDIUM
            recommendation = RECOMMENDATION_MEDIUM
        else:
            level = RISK_LEVEL_LOW
            recommendation = RECOMMENDATION_LOW

        is_legitimate_notif = is_recognized_legitimate_notification(
            message=text,
            risk_score=score,
            indicators=indicators,
        )

        return {
            "banking_risk_level": level,
            "risk_score": score,
            "risk_indicators": indicators,
            "recommendation": recommendation,
            "recognized_legitimate_notification": is_legitimate_notif,
        }


def is_recognized_legitimate_notification(
    message: str,
    risk_score: int,
    indicators: list[str],
) -> bool:
    """
    Conservative detector for recognized legitimate banking notifications (e.g. OTP delivery, transaction alerts).

    Strict Safety Invariant:
    Legitimate-notification recognition NEVER overrides phishing evidence, including
    requests to disclose OTPs, external login links, account suspension threats,
    or impersonation combined with urgent demands.
    """
    text = message.strip()

    # Rule 1: Any detected risk indicator or non-zero score immediately disqualifies
    if risk_score > 0 or len(indicators) > 0:
        return False

    # Rule 2: Active phishing signals or credential solicitations immediately disqualify
    # Strip protective advisories to verify whether active credential theft remains
    stripped_advisories = PROTECTIVE_OTP_ADVISORY_REGEX.sub("", text)
    has_active_theft = bool(ACTIVE_CREDENTIAL_THEFT_REGEX.search(stripped_advisories))

    if (
        has_active_theft
        or WEB_CREDENTIAL_PHISHING_REGEX.search(text)
        or ACCOUNT_SUSPENSION_REGEX.search(text)
        or KYC_VERIFICATION_REGEX.search(text)
        or PAYMENT_TRANSFER_SCAM_REGEX.search(text)
        or UNAUTHORIZED_PANIC_REGEX.search(text)
        or SUSPICIOUS_CONTACT_CHANNEL_REGEX.search(text)
        or SUSPICIOUS_URL_SHORTENER_REGEX.search(text)
        or IP_ADDRESS_URL_REGEX.search(text)
        or SUSPICIOUS_TLD_REGEX.search(text)
        or DECEPTIVE_BANK_DOMAIN_REGEX.search(text)
    ):
        return False

    # Rule 3: Legitimate OTP delivery must have explicit code issuance and authenticating context
    has_otp_issuance = bool(LEGITIMATE_OTP_DELIVERY_REGEX.search(text))
    has_otp_context = bool(LEGITIMATE_OTP_CONTEXT_REGEX.search(text))
    if has_otp_issuance and has_otp_context:
        return True

    # Rule 4: Genuine debit/credit alerts with zero risk indicators
    if bool(LEGITIMATE_TX_ALERT_REGEX.search(text)):
        return True

    return False


# Default singleton instance
_DEFAULT_ENGINE = BankingRiskEngine()


def analyze_banking_risk(message: str) -> BankingRiskResult:
    """Analyze an SMS message using the default BankingRiskEngine instance."""
    return _DEFAULT_ENGINE.analyze(message)

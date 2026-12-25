import re

from backend.app.schemas.sensitivity import SensitivityReason

SENSITIVE_CONTEXT_PATTERNS = (
    (
        SensitivityReason.AUTHENTICATION_CREDENTIAL,
        re.compile(
            r"\b(?:otp|pin|cvv|passcode|password|"
            r"verification code|security code|"
            r"authentication code)"
            r"\s*(?:is\b|:|=)",
            re.IGNORECASE,
        ),
    ),
    (
        SensitivityReason.FINANCIAL_IDENTIFIER,
        re.compile(
            r"\b(?:account|card|transaction|"
            r"payment|bank|customer)"
            r"\s+(?:number|id|reference|ending|"
            r"ending in|ending with)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SensitivityReason.PERSONAL_IDENTIFIER,
        re.compile(
            r"\b(?:passport|national id|nric|"
            r"aadhaar|identity card|tax id|"
            r"date of birth|phone number|"
            r"mobile number|postal code)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SensitivityReason.PRIVATE_FINANCIAL_AMOUNT,
        re.compile(
            r"\b(?:account balance|available balance|"
            r"current balance|outstanding balance|"
            r"salary|net worth|credit limit|"
            r"loan balance|portfolio value)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SensitivityReason.PRIVATE_TRANSACTION,
        re.compile(
            r"\b(?:debited|credited|charged|"
            r"withdrawn|deposited|transferred|"
            r"received|spent|paid|"
            r"transaction amount|payment received)\b",
            re.IGNORECASE,
        ),
    ),
)


AMOUNT_CONTEXT_PATTERNS = (
    (
        SensitivityReason.ADVERTISED_EARNINGS,
        re.compile(
            r"\b(?:earn|earning|earnings|"
            r"potential income|daily income|"
            r"weekly income|monthly income)"
            r"\s*(?:up to\s+|of\s+)?$",
            re.IGNORECASE,
        ),
    ),
    (
        SensitivityReason.ADVERTISED_FEE,
        re.compile(
            r"\b(?:registration|processing|"
            r"activation|application|delivery|"
            r"membership|joining|service)"
            r"\s+fee\s*(?:of\s+|is\s+|:\s*)?$",
            re.IGNORECASE,
        ),
    ),
    (
        SensitivityReason.ADVERTISED_REWARD,
        re.compile(
            r"\b(?:win|reward|prize|bonus|"
            r"cashback|discount)"
            r"\s*(?:of\s+|up to\s+)?$",
            re.IGNORECASE,
        ),
    ),
)


INVESTMENT_RETURN_PATTERN = re.compile(
    r"\b(?:guaranteed\s+)?"
    r"(?:(?:daily|weekly|monthly|annual)\s+)?"
    r"(?:returns?|interest|profit)"
    r"\s*(?:of\s+|up to\s+)?$",
    re.IGNORECASE,
)


PROMOTIONAL_PREFIX_PATTERN = re.compile(
    r"\b(?:discount|cashback|offer|"
    r"save|saving|up to)"
    r"\s*(?:of\s+)?$",
    re.IGNORECASE,
)


PROMOTIONAL_SUFFIX_PATTERN = re.compile(
    r"^\s*%\s*(?:cashback|discount|off|savings)\b",
    re.IGNORECASE,
)


TASK_PREFIX_PATTERN = re.compile(
    r"\b(?:complete|finish|perform|"
    r"submit|do)\s+$",
    re.IGNORECASE,
)


TASK_SUFFIX_PATTERN = re.compile(
    r"^\s+(?:tasks?|assignments?)\b",
    re.IGNORECASE,
)


CREDENTIAL_LENGTH_PATTERN = re.compile(
    r"^\s*[- ]?\s*digits?\s+"
    r"(?:otp|pin|passcode|"
    r"verification code|security code)\b",
    re.IGNORECASE,
)


DURATION_CONTEXT_PATTERN = re.compile(
    r"\b(?:expires?|expiry|valid|"
    r"deadline|complete|respond|reply|"
    r"verify|payment|offer|ends?|"
    r"limited time)\b",
    re.IGNORECASE,
)
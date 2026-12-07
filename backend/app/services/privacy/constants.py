PRESIDIO_ENTITIES = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
)

PROTECTED_TERMINOLOGY = frozenset({
    "otp",
    "pin",
    "cvv",
    "atm",
    "sgd",
    "usd",
    "inr",
})

SPAN_PRIORITY = {
    "URL": 900,
    "CREDENTIAL": 800,
    "CREDIT_CARD": 700,
    "EMAIL_ADDRESS": 600,
    "PHONE_NUMBER": 500,
    "PERSON": 400,
    "AMOUNT": 300,
    "DURATION": 200,
    "NUMBER": 100,
    "URL_REFERENCE": 850,
}

REDACTION_PLACEHOLDERS = {
    "URL": "[URL]",
    "CREDENTIAL": "[CREDENTIAL]",
    "CREDIT_CARD": "[CREDIT_CARD]",
    "EMAIL_ADDRESS": "[EMAIL_ADDRESS]",
    "PHONE_NUMBER": "[REDACTED_NUMBER]",
    "PERSON": "[PERSON]",
    "AMOUNT": "[AMOUNT]",
    "NUMBER": "[REDACTED_NUMBER]",
    "URL_REFERENCE": "[REDACTED_REFERENCE]",
}

DURATION_UNIT_SECONDS = {
    "second": 1,
    "minute": 60,
    "hour": 3600,
    "day": 86400,
    "week": 604800,
    "month": 2592000,
    "year": 31536000,
}

NUMERIC_CREDENTIAL_KEYWORDS = frozenset({
    "otp",
    "pin",
    "cvv",
    "passcode",
    "verification code",
    "authentication code",
    "security code",
})
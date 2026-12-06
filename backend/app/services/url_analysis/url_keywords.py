
URL_KEYWORD_CATEGORIES = {
    "authentication": frozenset({
        "login",
        "signin",
        "password",
        "otp",
        "pin",
    }),
    "verification": frozenset({
        "verify",
        "verification",
        "validate",
        "confirm",
    }),
    "financial": frozenset({
        "bank",
        "banking",
        "payment",
        "transfer",
        "wallet",
    }),
    "security": frozenset({
        "secure",
        "security",
        "protection",
    }),
    "account_management": frozenset({
        "account",
        "update",
        "recovery",
        "reset",
    }),
    "incentives": frozenset({
        "reward",
        "bonus",
        "prize",
        "cashback",
    }),
    "urgency": frozenset({
        "urgent",
        "immediate",
        "now",
        "expires",
    }),
}


ALLOWED_URL_KEYWORDS = frozenset(
    keyword
    for keywords in URL_KEYWORD_CATEGORIES.values()
    for keyword in keywords
)
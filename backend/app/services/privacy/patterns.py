import re

NUMBER_PATTERN = re.compile(r"\d+")

DURATION_PATTERN = re.compile(
    r"\b(?:within|in|after|before|for)\s+"
    r"(?P<duration>"
    r"\d+\s*"
    r"(?:seconds?|minutes?|hours?|days?|"
    r"weeks?|months?|years?)"
    r")\b",
    re.IGNORECASE,
)

DURATION_VALUE_PATTERN = re.compile(
    r"(?P<value>\d+)\s*"
    r"(?P<unit>seconds?|minutes?|hours?|days?|"
    r"weeks?|months?|years?)",
    re.IGNORECASE,
)

CREDENTIAL_KEYWORDS = (
    r"(?:"
    r"otp|"
    r"pin|"
    r"password|"
    r"passcode|"
    r"cvv|"
    r"verification\s+code|"
    r"authentication\s+code|"
    r"security\s+code|"
    r"access\s+token|"
    r"refresh\s+token|"
    r"authentication\s+token|"
    r"session\s+(?:id|token)|"
    r"api\s+key|"
    r"recovery\s+code|"
    r"backup\s+code|"
    r"client\s+secret"
    r")"
)

CREDENTIAL_PATTERN = re.compile(
    rf"\b{CREDENTIAL_KEYWORDS}\s*"
    r"(?:is\s+|:\s*|=\s*)"
    r"(?P<credential>[^\s,;]+)",
    re.IGNORECASE,
)

AMOUNT_VALUE = r"\d+(?:,\d{3})*(?:\.\d+)?"

CURRENCY_SYMBOLS = r"[$€£₹¥]"

CURRENCY_CODES = (
    r"(?:SGD|USD|INR|EUR|GBP|IDR|MYR|AUD|JPY|CNY)"
)

CURRENCY_WORDS = (
    r"(?:dollars?|rupees?|euros?|pounds?|"
    r"rupiah|ringgit|yen|yuan)"
)

AMOUNT_PATTERN = re.compile(
    rf"{CURRENCY_SYMBOLS}\s*{AMOUNT_VALUE}"
    rf"|\b{CURRENCY_CODES}\s*{AMOUNT_VALUE}"
    rf"|\b{AMOUNT_VALUE}\s*{CURRENCY_CODES}\b"
    rf"|\b{AMOUNT_VALUE}\s*{CURRENCY_WORDS}\b",
    re.IGNORECASE,
)

URL_PLACEHOLDER_PATTERN = re.compile(
    r"\[URL(?:_[0-9]+)?\]",
    flags=re.IGNORECASE,
)
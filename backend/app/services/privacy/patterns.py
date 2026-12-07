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

CREDENTIAL_SEPARATOR = r"[\s_-]+"

CREDENTIAL_KEYWORDS = (
    r"(?:"
    r"otp|"
    r"pin|"
    r"password|"
    r"passcode|"
    r"cvv|"
    rf"verification{CREDENTIAL_SEPARATOR}code|"
    rf"authentication{CREDENTIAL_SEPARATOR}code|"
    rf"security{CREDENTIAL_SEPARATOR}code|"
    rf"access{CREDENTIAL_SEPARATOR}token|"
    rf"refresh{CREDENTIAL_SEPARATOR}token|"
    rf"authentication{CREDENTIAL_SEPARATOR}token|"
    rf"session{CREDENTIAL_SEPARATOR}id|"
    rf"session{CREDENTIAL_SEPARATOR}token|"
    rf"api{CREDENTIAL_SEPARATOR}key|"
    rf"recovery{CREDENTIAL_SEPARATOR}code|"
    rf"backup{CREDENTIAL_SEPARATOR}code|"
    rf"client{CREDENTIAL_SEPARATOR}secret"
    r")"
)

CREDENTIAL_PATTERN = re.compile(
    rf"\b(?P<keyword>{CREDENTIAL_KEYWORDS})[ \t]*"
    r"(?:is[ \t]+|:[ \t]*|=[ \t]*)"
    r"(?P<credential>[^\s,;]+)",
    flags=re.IGNORECASE,
)

QUOTED_CREDENTIAL_PATTERN = re.compile(
    rf"\b{CREDENTIAL_KEYWORDS}[ \t]*"
    r"(?:is[ \t]+|:[ \t]*|=[ \t]*)"
    r"(?P<quote>['\"])"
    r"(?P<credential>[^\r\n]+?)"
    r"(?P=quote)",
    flags=re.IGNORECASE,
)

STRUCTURED_CREDENTIAL_PATTERN = re.compile(
    rf"\b{CREDENTIAL_KEYWORDS}[ \t]*"
    r"[:=][ \t]*"
    r"(?![ \t'\"])"
    r"(?P<credential>[^,\r\n;]+?)"
    rf"(?=[ \t]+\b{CREDENTIAL_KEYWORDS}"
    r"[ \t]*[:=]|[,;\r\n]|$)",
    flags=re.IGNORECASE,
)

AUTHORIZATION_HEADER_PATTERN = re.compile(
    r"\bauthorization[ \t]*:[ \t]*"
    r"(?:bearer|basic)[ \t]+"
    r"(?P<credential>[A-Za-z0-9._~+/-]+=*)",
    flags=re.IGNORECASE,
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
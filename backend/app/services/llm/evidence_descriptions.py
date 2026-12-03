
TEXT_EVIDENCE_DESCRIPTIONS = {
    "urgency": (
        "Language creating pressure to act quickly"
    ),
    "threats": (
        "Threatening language or negative consequences"
    ),
    "sensitive_information_request": (
        "Request for sensitive information"
    ),
    "transaction_request": (
        "Financial transaction request"
    ),
    "secrecy_request": (
        "Request to maintain secrecy"
    ),
}


URL_EVIDENCE_DESCRIPTIONS = {
    "insecure_scheme": (
        "URL explicitly uses HTTP instead of HTTPS"
    ),
    "ip_based_hostname": (
        "URL uses an IP address as its hostname"
    ),
    "embedded_userinfo": (
        "URL contains embedded user information"
    ),
    "non_standard_port": (
        "URL specifies a non-default port"
    ),
    "invalid_hostname": (
        "Hostname validation failed"
    ),
    "url_parsing_failure": (
        "URL parsing failed"
    ),
    "unrecognized_public_suffix": (
        "Hostname has no recognized public suffix "
        "in the available Public Suffix List"
    ),
    "suspicious_script_combination": (
        "Domain label contains potentially deceptive "
        "combinations of Unicode scripts"
    ),
    "url_shortener": (
        "Known URL shortening service"
    ),
    "excessive_subdomains": (
        "Hostname contains multiple nested subdomains"
    ),
    "contextual_keyword_combination": (
        "Hostname combines multiple contextual keywords "
        "from different categories"
    ),
}

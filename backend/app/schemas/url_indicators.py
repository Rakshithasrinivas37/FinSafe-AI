from typing import Literal

from pydantic import BaseModel

URLIndicatorCategory = Literal[
    "insecure_scheme",
    "ip_based_hostname",
    "embedded_userinfo",
    "non_standard_port",
    "invalid_hostname",
    "url_parsing_failure",
    "unrecognized_public_suffix",
    "suspicious_script_combination",
    "url_shortener",
    "excessive_subdomains",
    "contextual_keyword_combination",
]

class DetectedURLIndicator(BaseModel):
    category: URLIndicatorCategory
    evidence: str
    description: str

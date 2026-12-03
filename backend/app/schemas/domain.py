
from typing import Literal

from pydantic import BaseModel


class DomainInfo(BaseModel):
    hostname: str

    host_type: Literal[
        "domain",
        "ip_address",
        "localhost",
        "unresolved_domain",
        "invalid_hostname",
    ]

    subdomain: str = ""
    domain: str = ""
    public_suffix: str = ""
    registered_domain: str | None = None

    is_private_suffix: bool = False
    ip_version: Literal[4, 6] | None = None

    original_hostname: str | None = None
    unicode_hostname: str | None = None
    is_internationalized: bool = False
    validation_error: str | None = None


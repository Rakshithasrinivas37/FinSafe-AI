
from pydantic import BaseModel


class NormalizedHostname(BaseModel):
    original_hostname: str

    ascii_hostname: str | None = None
    unicode_hostname: str | None = None

    is_valid: bool
    is_ip_address: bool = False
    is_internationalized: bool = False

    validation_error: str | None = None

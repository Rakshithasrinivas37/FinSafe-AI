from pydantic import BaseModel


class ParsedURL(BaseModel):
    original_url: str
    scheme: str
    hostname: str
    port: int | None = None
    path: str = ""
    query: str = ""
    fragment: str = ""
    has_userinfo: bool = False
    has_explicit_scheme: bool = True

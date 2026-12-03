
import ipaddress

import tldextract

from backend.app.schemas.domain import DomainInfo
from backend.app.services.url_analysis.hostname_normalizer import (
    normalize_hostname,
)

extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    cache_dir=None,
    include_psl_private_domains=True,
)


def extract_domain_info(hostname: str) -> DomainInfo:
    """Extract domain information from a normalized hostname."""

    normalized = normalize_hostname(hostname)

    # Step 1: Handle invalid hostnames.
    if not normalized.is_valid or normalized.ascii_hostname is None:
        return DomainInfo(
            hostname=hostname,
            original_hostname=hostname,
            host_type="invalid_hostname",
            validation_error=normalized.validation_error,
        )

    hostname = normalized.ascii_hostname

    common_fields = {
        "hostname": hostname,
        "original_hostname": normalized.original_hostname,
        "unicode_hostname": normalized.unicode_hostname,
        "is_internationalized": normalized.is_internationalized,
    }

    # Step 2: Handle IP addresses.
    if normalized.is_ip_address:
        ip = ipaddress.ip_address(hostname)

        return DomainInfo(
            **common_fields,
            host_type="ip_address",
            ip_version=ip.version,
        )

    # Step 3: Handle localhost.
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return DomainInfo(
            **common_fields,
            host_type="localhost",
        )

    # Step 4: Extract domain components.
    result = extractor(hostname)

    registered_domain = (
        result.top_domain_under_public_suffix or None
    )

    return DomainInfo(
        **common_fields,
        host_type=(
            "domain"
            if registered_domain
            else "unresolved_domain"
        ),
        subdomain=result.subdomain,
        domain=result.domain,
        public_suffix=result.suffix,
        registered_domain=registered_domain,
        is_private_suffix=result.is_private,
    )


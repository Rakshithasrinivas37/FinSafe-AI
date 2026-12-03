import ipaddress

import idna

from backend.app.schemas.hostname import NormalizedHostname


def normalize_hostname(hostname: str) -> NormalizedHostname:
    """Normalize and validate a hostname without network requests."""

    original_hostname = hostname
    hostname = hostname.strip()

    # Step 1: Handle empty hostnames.
    if not hostname:
        return NormalizedHostname(
            original_hostname=original_hostname,
            is_valid=False,
            validation_error="Hostname is empty",
        )

    # Step 2: Handle IPv4 and IPv6 addresses.
    try:
        ip = ipaddress.ip_address(hostname)
        normalized_ip = str(ip)

        return NormalizedHostname(
            original_hostname=original_hostname,
            ascii_hostname=normalized_ip,
            unicode_hostname=normalized_ip,
            is_valid=True,
            is_ip_address=True,
        )

    except ValueError:
        pass

    # Step 3: Validate and normalize domain names.
    try:
        ascii_hostname = idna.encode(
            hostname,
            uts46=True,
            std3_rules=True,
        ).decode("ascii")

        # Remove a single trailing DNS root dot.
        ascii_hostname = ascii_hostname.removesuffix(".")

        unicode_hostname = idna.decode(ascii_hostname)

        is_internationalized = any(
            label.startswith("xn--")
            for label in ascii_hostname.split(".")
        )

        return NormalizedHostname(
            original_hostname=original_hostname,
            ascii_hostname=ascii_hostname,
            unicode_hostname=unicode_hostname,
            is_valid=True,
            is_internationalized=is_internationalized,
        )

    except idna.IDNAError as error:
        return NormalizedHostname(
            original_hostname=original_hostname,
            is_valid=False,
            validation_error=str(error),
        )

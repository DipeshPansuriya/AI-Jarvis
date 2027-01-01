"""Which peer addresses may be reached. A leaf module: it imports nothing from jarvis."""

from __future__ import annotations

import ipaddress

def _non_global(ip) -> bool:
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return not ip.is_global or ip.is_multicast


def peer_ip_blocked(ip: str) -> bool:
    """True when a connected peer address is not globally routable (or not an IP).

    Empty means the backend could not see it: nothing to re-check, not blocked.
    """
    text = str(ip or "").strip().strip("[]").split("%")[0]
    if not text:
        return False
    try:
        return _non_global(ipaddress.ip_address(text))
    except ValueError:
        return True

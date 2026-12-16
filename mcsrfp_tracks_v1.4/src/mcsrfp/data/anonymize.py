"""Pseudonymization (SPEC 4.3).

A player pseudonym is the first 10 hex characters of HMAC-SHA256(salt, uuid) with the
uuid normalized (lowercase, no dashes). The salt is a random hex string stored in
`data/private/salt.txt`; it is created once and never rotated, so pseudonyms are stable
across manifest rebuilds.

The truth table and the salt are the ONLY places where a pseudonym can be linked back to
a real account. Nothing outside `data/private/` may contain a UUID or nickname.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from pathlib import Path

SALT_FILENAME = "salt.txt"
PSEUDO_HEX_LEN = 10


def normalize_uuid(u: str) -> str:
    return str(u).replace("-", "").lower()


def load_or_create_salt(private_dir: str | Path) -> str:
    """Return the hex salt, generating 32 random bytes on first use (exclusive create)."""
    private_dir = Path(private_dir)
    path = private_dir / SALT_FILENAME
    if path.exists():
        salt = path.read_text(encoding="utf-8").strip()
        if len(salt) != 64 or any(c not in "0123456789abcdef" for c in salt):
            raise ValueError(f"Corrupt salt file: {path}")
        return salt
    private_dir.mkdir(parents=True, exist_ok=True)
    salt = secrets.token_hex(32)
    with path.open("x", encoding="utf-8") as f:
        f.write(salt + "\n")
    return salt


def pseudo_id(salt: str, uuid: str) -> str:
    """First 10 hex chars of HMAC-SHA256(salt, normalized uuid)."""
    digest = hmac.new(salt.encode("utf-8"), normalize_uuid(uuid).encode("utf-8"),
                      hashlib.sha256).hexdigest()
    return digest[:PSEUDO_HEX_LEN]

"""API key material: generation, strict parsing, hashing and constant-time verification.

Key format (fixed length, 64 characters)::

    rfk_<key_id: 16 lowercase hex>_<secret: 43 url-safe base64 chars>

* ``key_id`` (64 random bits) is a *non-secret* lookup identifier. It is stored in plain
  text, may appear in logs and audit records, and identifies a credential to operators.
* ``secret`` carries 256 bits from ``secrets.token_urlsafe``. It is never stored or logged.
* Only ``SHA-256(full key)`` is persisted. A slow password hash (bcrypt/argon2) is not
  needed for 256-bit random secrets: offline brute force of the digest is infeasible,
  and a fast hash keeps per-request verification cheap.
"""

import hashlib
import hmac
import re
import secrets

API_KEY_PREFIX = "rfk"
KEY_ID_HEX_LENGTH = 16
SECRET_BYTES = 32
HASH_ALGORITHM = "sha256"
API_KEY_LENGTH = len(API_KEY_PREFIX) + 1 + KEY_ID_HEX_LENGTH + 1 + 43

_API_KEY_RE = re.compile(r"rfk_([0-9a-f]{16})_([A-Za-z0-9_-]{43})")
_KEY_ID_RE = re.compile(r"[0-9a-f]{16}")
# Constant digest compared when a key id is unknown, so timing matches a real check.
_DUMMY_HASH = hashlib.sha256(b"ragforge-dummy-api-key").hexdigest()


def looks_like_managed_key(token: str) -> bool:
    """True when ``token`` claims the managed format (cheap prefix test, not validation)."""
    return token.startswith(API_KEY_PREFIX + "_")


def is_valid_key_id(key_id: str) -> bool:
    return _KEY_ID_RE.fullmatch(key_id) is not None


def generate_key_id() -> str:
    return secrets.token_hex(KEY_ID_HEX_LENGTH // 2)


def generate_api_key(key_id: str | None = None) -> tuple[str, str]:
    """Return ``(key_id, full_api_key)`` built from a CSPRNG."""
    kid = key_id if key_id is not None else generate_key_id()
    if not is_valid_key_id(kid):
        raise ValueError("Invalid key id.")
    return kid, f"{API_KEY_PREFIX}_{kid}_{secrets.token_urlsafe(SECRET_BYTES)}"


def parse_api_key(token: str) -> str | None:
    """Return the key id of a well-formed managed key, else ``None``.

    Length is checked before the (anchored, linear) regex so oversized headers are
    rejected without further work.
    """
    if len(token) != API_KEY_LENGTH:
        return None
    match = _API_KEY_RE.fullmatch(token)
    return match.group(1) if match else None


def hash_api_key(token: str) -> str:
    """Hex SHA-256 digest of the full key (binds key id and secret together)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_api_key(token: str, stored_hash: str | None) -> bool:
    """Constant-time comparison of ``token``'s digest with ``stored_hash``.

    With ``stored_hash`` ``None`` (unknown key id) a dummy digest is still compared so
    the unknown-key path performs the same work as a wrong-secret path.
    """
    computed = hash_api_key(token)
    expected = stored_hash if stored_hash is not None else _DUMMY_HASH
    matches = hmac.compare_digest(computed.encode("ascii"), expected.encode("ascii"))
    return matches and stored_hash is not None


def redact_api_key(token: str) -> str:
    """Log-safe representation: the key id only (or a fixed marker)."""
    key_id = parse_api_key(token)
    return f"{API_KEY_PREFIX}_{key_id}_***" if key_id else "<unparseable-key>"


__all__ = [
    "API_KEY_LENGTH",
    "API_KEY_PREFIX",
    "HASH_ALGORITHM",
    "generate_api_key",
    "generate_key_id",
    "hash_api_key",
    "is_valid_key_id",
    "looks_like_managed_key",
    "parse_api_key",
    "redact_api_key",
    "verify_api_key",
]

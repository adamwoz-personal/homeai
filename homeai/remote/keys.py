# Copyright (c) 2026 Adam Wosotowsky
# SPDX-License-Identifier: BUSL-1.1
# Licensed under the Business Source License 1.1; see LICENSE at the
# repository root. Converts to Apache-2.0 on 2030-09-15.
"""The gateway's secrets and settings, and the pairing code (ANDROID_APP_V1_PLAN steps 2-3).

``~/.config/homeai/remote/`` (directory 700, files 600, never logged or printed):
- ``noise_static``: home's Noise private key, hex. Losing it means re-pairing every phone, not losing data.
- ``relay_key``: what home shows the relay on ``/home``. The relay keeps only its sha256 (``relay_key_sha256``).
- ``relay_url``: e.g. ``wss://jarvis.wosotowsky.org`` (not secret).

The pairing code (shown as a QR by ``homeai-user pair``) holds the relay URL, home's *public* key and the username:
nothing secret. It is what stops a hostile relay pretending to be home; the password is still needed.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

DEFAULT_DIR = Path.home() / ".config" / "homeai" / "remote"
DEFAULT_RELAY = "wss://jarvis.wosotowsky.org"
PAIR_VERSION = 1


def _private_file(path: Path, make) -> str:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.parent.stat().st_mode & 0o077:      # only when needed: the gateway's sandbox sees this folder read-only
        os.chmod(path.parent, 0o700)
    if not path.exists():
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(make() + "\n")
    if path.stat().st_mode & 0o077:
        raise PermissionError(f"{path} must be readable by its owner only (chmod 600)")
    return path.read_text().strip()


def noise_private(d: Path = DEFAULT_DIR) -> bytes:
    return bytes.fromhex(_private_file(d / "noise_static", lambda: secrets.token_bytes(32).hex()))


def noise_public(private: bytes) -> bytes:
    return X25519PrivateKey.from_private_bytes(private).public_key().public_bytes_raw()


def relay_key(d: Path = DEFAULT_DIR) -> str:
    return _private_file(d / "relay_key", lambda: secrets.token_hex(32))


def relay_key_sha256(d: Path = DEFAULT_DIR) -> str:
    """What the relay's ``--key-sha256-file`` holds; safe to copy to the EC2."""
    return hashlib.sha256(relay_key(d).encode()).hexdigest()


def relay_url(d: Path = DEFAULT_DIR) -> str:
    path = d / "relay_url"
    return path.read_text().strip() if path.exists() else DEFAULT_RELAY


def pair_code(username: str, relay: str, home_public: bytes) -> str:
    """The QR's text. Compact JSON; the app checks ``v``."""
    return json.dumps({"v": PAIR_VERSION, "relay": relay, "key": home_public.hex(), "user": username},
                      separators=(",", ":"))


def parse_pair_code(text: str) -> dict:
    """Used by tests and the Python client; the app has its own copy, checked by the shared vectors."""
    data = json.loads(text)
    if data.get("v") != PAIR_VERSION or not str(data.get("relay", "")).startswith("wss://") \
            or len(bytes.fromhex(data.get("key", ""))) != 32 or not data.get("user"):
        raise ValueError("not a HomeAI pairing code")
    return data

"""Model integrity verification at start-up."""
from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path


class IntegrityError(RuntimeError):
    pass


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sign_manifest(manifest: dict, key: bytes) -> str:
    payload = json.dumps({k: v for k, v in manifest.items() if k != "signature"}, sort_keys=True).encode()
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def verify_model(model_path: str | Path, manifest: dict, key: bytes) -> None:
    """Raise IntegrityError unless the manifest signature and the file hash match.

    The production design uses asymmetric signatures anchored in the HSM; HMAC
    is used here to keep the synthetic demo dependency-free.
    """
    expected_sig = sign_manifest(manifest, key)
    if not hmac.compare_digest(expected_sig, manifest.get("signature", "")):
        raise IntegrityError("manifest signature invalid")
    if sha256_file(model_path) != manifest.get("sha256"):
        raise IntegrityError("model hash mismatch")

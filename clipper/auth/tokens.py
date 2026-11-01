"""Token files under tokens/ (0600). Values are registered for log redaction."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from ..logging_setup import register_secret

SECRET_FIELDS = ("access_token", "refresh_token", "token", "client_secret", "id_token")


def token_path(tokens_dir: str | Path, name: str) -> Path:
    return Path(tokens_dir) / f"{name}.json"


def load_token(tokens_dir: str | Path, name: str) -> Optional[dict[str, Any]]:
    p = token_path(tokens_dir, name)
    if not p.is_file():
        return None
    data = json.loads(p.read_text())
    for k in SECRET_FIELDS:
        if isinstance(data.get(k), str):
            register_secret(data[k])
    return data


def save_token(tokens_dir: str | Path, name: str, data: dict[str, Any]) -> Path:
    d = Path(tokens_dir)
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(d, 0o700)
    except OSError:
        pass
    p = token_path(d, name)
    tmp = p.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, p)
    os.chmod(p, 0o600)
    for k in SECRET_FIELDS:
        if isinstance(data.get(k), str):
            register_secret(data[k])
    return p

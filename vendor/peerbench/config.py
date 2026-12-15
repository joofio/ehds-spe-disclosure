"""Configuration loading (frozen dataclasses)."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CODE_DIR = Path(__file__).resolve().parent.parent


class Section:
    """Read-only attribute view over a dict (nested)."""

    def __init__(self, d: dict):
        object.__setattr__(self, "_d", d)

    def __getattr__(self, k):
        d = object.__getattribute__(self, "_d")
        if k in d:
            v = d[k]
            return Section(v) if isinstance(v, dict) else v
        raise AttributeError(k)

    def __setattr__(self, k, v):
        raise AttributeError("Config is read-only")

    def __getitem__(self, k):
        v = self._d[k]
        return Section(v) if isinstance(v, dict) else v

    def to_dict(self):
        return copy.deepcopy(self._d)


@dataclass(frozen=True)
class Config:
    raw: Any
    hash: str
    base_dir: Path

    def __getattr__(self, k):
        if k in ("raw", "hash", "base_dir"):
            raise AttributeError(k)
        if k in self.raw:
            v = self.raw[k]
            return Section(v) if isinstance(v, dict) else v
        raise AttributeError(k)

    # path helpers
    def path(self, key: str) -> Path:
        p = Path(self.raw["paths"][key]).expanduser()
        return p if p.is_absolute() else (self.base_dir / p).resolve()

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, quick: bool = False, overrides: dict | None = None) -> Config:
    path = Path(path) if path else CODE_DIR / "config" / "default.yaml"
    raw = yaml.safe_load(path.read_text())
    quick_over = raw.pop("quick", {})
    if quick:
        raw = _merge(raw, quick_over)
    if overrides:
        raw = _merge(raw, overrides)
    h = hashlib.sha256(json.dumps(raw, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return Config(raw=raw, hash=h, base_dir=path.resolve().parent.parent)

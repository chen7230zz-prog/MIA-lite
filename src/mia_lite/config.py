"""Configuration objects and defaults for MemAudit-Lite.

All parameters that can influence an audit result live here and are serialised
into every audit report so that a run can be reproduced from its manifest.
"""
from __future__ import annotations

import copy
import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "scoring": {
        "alpha": 0.8,
        "half_life_days": 30.0,
        "keyword_mode": "overlap",
        "min_score": 0.0,
    },
    "selection": {
        "budget": 200,
        "top_k": 10,
    },
    "tokenizer": {
        "mode": "tiktoken",
        "encoding": "cl100k_base",
    },
    "time": {
        "timezone": "UTC",
    },
}


class ConfigError(ValueError):
    """Raised when a configuration value is invalid."""


@dataclass(frozen=True)
class ScoringConfig:
    alpha: float = 0.8
    half_life_days: float = 30.0
    keyword_mode: str = "overlap"
    min_score: float = 0.0

    @property
    def beta(self) -> float:
        return 1.0 - self.alpha

    def validate(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            raise ConfigError(f"alpha must be in [0, 1], got {self.alpha}")
        if self.half_life_days <= 0:
            raise ConfigError(
                f"half_life_days must be > 0, got {self.half_life_days}"
            )
        if self.keyword_mode not in {"overlap", "idf", "idf_len"}:
            raise ConfigError(
                "keyword_mode must be one of overlap, idf, idf_len; "
                f"got {self.keyword_mode!r}"
            )
        if not 0.0 <= self.min_score <= 1.0:
            raise ConfigError(f"min_score must be in [0, 1], got {self.min_score}")


@dataclass(frozen=True)
class SelectionConfig:
    budget: int = 200
    top_k: int = 10

    def validate(self) -> None:
        if self.budget < 0:
            raise ConfigError(f"budget must be >= 0, got {self.budget}")
        if self.top_k < 0:
            raise ConfigError(f"top_k must be >= 0, got {self.top_k}")


@dataclass(frozen=True)
class TokenizerConfig:
    mode: str = "tiktoken"
    encoding: str = "cl100k_base"

    def validate(self) -> None:
        if self.mode not in {"tiktoken", "char"}:
            raise ConfigError(
                f"tokenizer.mode must be 'tiktoken' or 'char', got {self.mode!r}"
            )


@dataclass(frozen=True)
class AuditConfig:
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    timezone: str = "UTC"

    def validate(self) -> None:
        self.scoring.validate()
        self.selection.validate()
        self.tokenizer.validate()
        if not self.timezone:
            raise ConfigError("timezone must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "scoring": {
                "alpha": self.scoring.alpha,
                "beta": round(self.scoring.beta, 12),
                "half_life_days": self.scoring.half_life_days,
                "keyword_mode": self.scoring.keyword_mode,
                "min_score": self.scoring.min_score,
            },
            "selection": {
                "budget": self.selection.budget,
                "top_k": self.selection.top_k,
            },
            "tokenizer": {
                "mode": self.tokenizer.mode,
                "encoding": self.tokenizer.encoding,
            },
            "time": {"timezone": self.timezone},
        }

    def with_overrides(
        self,
        *,
        alpha: float | None = None,
        half_life_days: float | None = None,
        keyword_mode: str | None = None,
        budget: int | None = None,
        top_k: int | None = None,
        tokenizer_mode: str | None = None,
        encoding: str | None = None,
    ) -> AuditConfig:
        cfg = deepcopy(self.to_dict())
        if alpha is not None:
            cfg["scoring"]["alpha"] = float(alpha)
        if half_life_days is not None:
            cfg["scoring"]["half_life_days"] = float(half_life_days)
        if keyword_mode is not None:
            cfg["scoring"]["keyword_mode"] = keyword_mode
        if budget is not None:
            cfg["selection"]["budget"] = int(budget)
        if top_k is not None:
            cfg["selection"]["top_k"] = int(top_k)
        if tokenizer_mode is not None:
            cfg["tokenizer"]["mode"] = tokenizer_mode
        if encoding is not None:
            cfg["tokenizer"]["encoding"] = encoding
        new = config_from_dict(cfg)
        new.validate()
        return new


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def config_from_dict(data: dict[str, Any] | None = None) -> AuditConfig:
    merged = _deep_merge(DEFAULT_CONFIG, data or {})
    scoring = merged.get("scoring", {})
    selection = merged.get("selection", {})
    tokenizer = merged.get("tokenizer", {})
    time_cfg = merged.get("time", {})
    cfg = AuditConfig(
        scoring=ScoringConfig(
            alpha=float(scoring.get("alpha", 0.8)),
            half_life_days=float(scoring.get("half_life_days", 30.0)),
            keyword_mode=str(scoring.get("keyword_mode", "overlap")),
            min_score=float(scoring.get("min_score", 0.0)),
        ),
        selection=SelectionConfig(
            budget=int(selection.get("budget", 200)),
            top_k=int(selection.get("top_k", 10)),
        ),
        tokenizer=TokenizerConfig(
            mode=str(tokenizer.get("mode", "tiktoken")),
            encoding=str(tokenizer.get("encoding", "cl100k_base")),
        ),
        timezone=str(time_cfg.get("timezone", "UTC")),
    )
    cfg.validate()
    return cfg


def load_config(path: str | Path | None = None) -> AuditConfig:
    data: dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"config file not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"invalid JSON config {p}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError("config root must be a JSON object")
    return config_from_dict(data)

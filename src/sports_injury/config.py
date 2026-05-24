from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AppConfig:
    """Typed access to YAML configuration."""

    raw: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AppConfig":
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
        return cls(raw=data)

    def get(self, dotted_key: str, default: Any = None) -> Any:
        current: Any = self.raw
        for key in dotted_key.split("."):
            if not isinstance(current, dict) or key not in current:
                return default
            current = current[key]
        return current

    @property
    def random_state(self) -> int:
        return int(self.get("project.random_state", 42))

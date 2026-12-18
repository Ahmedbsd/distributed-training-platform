from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
DEFAULT_PARAMS = PROJECT_ROOT / "params.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    return load_yaml(path)


def load_params(path: str | Path = DEFAULT_PARAMS) -> dict[str, Any]:
    return load_yaml(path)


def resolve_path(relative: str | Path) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else PROJECT_ROOT / path

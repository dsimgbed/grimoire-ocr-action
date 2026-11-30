"""Repo-level OCR configuration (.grimoire/ocr.yml) and named prompts."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml

from .ocr import USER_PROMPT_TEMPLATE


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class RepoConfig:
    model: str
    default_prompt: str
    prompts: dict[str, Path]


def load_repo_config(root: Path) -> RepoConfig:
    root = Path(root)
    path = root / ".grimoire" / "ocr.yml"
    if not path.is_file():
        raise ConfigError(f"missing config file: {path}")
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}") from e
    if not isinstance(doc, dict):
        raise ConfigError(f"{path} must contain a mapping")
    model = doc.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ConfigError("'model' must be a non-empty string")
    raw_prompts = doc.get("prompts")
    if not isinstance(raw_prompts, dict) or not raw_prompts:
        raise ConfigError("'prompts' must be a non-empty mapping of name to file path")
    prompts: dict[str, Path] = {}
    for name, rel in raw_prompts.items():
        if not isinstance(rel, str) or not rel:
            raise ConfigError(f"prompt '{name}' must have a file path")
        p = root / rel
        if not p.is_file():
            raise ConfigError(f"prompt file for '{name}' not found: {p}")
        prompts[str(name)] = p
    default = doc.get("default_prompt")
    if not isinstance(default, str) or default not in prompts:
        raise ConfigError(
            f"default_prompt {default!r} is not one of the prompts: {', '.join(prompts)}"
        )
    return RepoConfig(model=model, default_prompt=default, prompts=prompts)


def resolve_prompt(cfg: RepoConfig, name: str) -> tuple[str, str]:
    chosen = name or cfg.default_prompt
    if chosen not in cfg.prompts:
        raise ConfigError(
            f"unknown prompt {chosen!r}; available prompts: {', '.join(cfg.prompts)}"
        )
    try:
        return chosen, cfg.prompts[chosen].read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"cannot read prompt file for {chosen!r}: {e}") from e


def prompt_sha256(system_prompt: str) -> str:
    return hashlib.sha256(
        (system_prompt + "\n--\n" + USER_PROMPT_TEMPLATE).encode("utf-8")
    ).hexdigest()

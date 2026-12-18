"""Shared class-taxonomy helpers used by adapters and provenance records."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import yaml


CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "class_mappings.yaml"


def load_class_mapping(path: Path = CONFIG_PATH) -> Dict[str, Any]:
    with path.open() as stream:
        return yaml.safe_load(stream) or {}


def taxonomy_version(path: Path = CONFIG_PATH) -> str:
    return str(load_class_mapping(path).get("taxonomy_version", "unknown"))


def canonical_classes(path: Path = CONFIG_PATH) -> Dict[int, str]:
    values = load_class_mapping(path).get("canonical", {})
    return {int(key): str(value) for key, value in values.items()}


def source_classes(mapping: Dict[Any, Any]) -> list[int]:
    return sorted({int(value) for value in mapping.values()})


def dataset_mapping(dataset: str, path: Path = CONFIG_PATH) -> Dict[Any, Any]:
    """Return the configured source-to-project mapping for one adapter."""
    section = load_class_mapping(path).get(dataset, {}) or {}
    return section.get("coco_to_project", section.get("name_to_project", {})) or {}

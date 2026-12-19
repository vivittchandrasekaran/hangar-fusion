"""Configuration loading (sensor specs, robots, installation layout)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    with open(CONFIG_DIR / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def sensors() -> dict:
    return load("sensors")["sensors"]


def robots() -> dict:
    return load("robots")


def simulation() -> dict:
    return load("simulation")


def sensor_count() -> int:
    return sum(item["count"] for item in load("sensors")["inventory"])

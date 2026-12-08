"""Configuration loader and core typed data models for osa_hb_attr."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class RespiratoryEvent:
    """Single standardized respiratory event anchored to recording start (seconds)."""

    event_id: int
    start_sec: float
    end_sec: float
    event_type: str  # One of: OA, CA, MA, HYP
    sleep_stage_at_end: int = -1
    valid_for_hb: bool = True

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


@dataclass
class SpO2Record:
    """Unified 1 Hz SpO2 recording container independent of source PhysioNet dataset."""

    subject_id: str
    dataset: str
    spo2_raw: np.ndarray          # float32, shape (T,), 1 Hz
    spo2_clean: np.ndarray        # float32, shape (T,), 1 Hz (long gaps = NaN)
    is_artifact: np.ndarray       # bool, shape (T,)
    sleep_stage: np.ndarray       # int8, shape (T,)
    is_sleep: np.ndarray          # bool, shape (T,)
    events: list[RespiratoryEvent] = field(default_factory=list)
    fs_hz: float = 1.0

    @property
    def duration_hours(self) -> float:
        return len(self.spo2_clean) / (3600.0 * self.fs_hz)

    @property
    def tst_hours(self) -> float:
        return float(np.sum(self.is_sleep)) / (3600.0 * self.fs_hz)

    @property
    def valid_events(self) -> list[RespiratoryEvent]:
        return [ev for ev in self.events if ev.valid_for_hb]

    @property
    def ahi(self) -> float:
        if self.tst_hours <= 0:
            return float("nan")
        return len(self.valid_events) / self.tst_hours


@dataclass
class HBResult:
    """Standardized output container for any Hypoxic Burden algorithm."""

    method: str
    hb_pct_min_per_h: float
    event_areas_pct_sec: np.ndarray
    event_windows: list[tuple[int, int]]  # (left_sec, right_sec) per valid event
    search_window_sec: tuple[int, int] | None = None
    overlap_event_ratio: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def load_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load YAML pipeline configuration."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

"""PhysioNet UCDDB (St. Vincent's / UCD Sleep Apnea Database) parser and Parquet I/O."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from osa_hb_attr.config import RespiratoryEvent, SpO2Record
from osa_hb_attr.preprocessing.spo2_clean import clean_spo2, downsample_to_1hz_median

# Official 25 subject IDs in PhysioNet UCDDB v1.0.0
UCDDB_SUBJECTS: list[str] = [
    "ucddb002", "ucddb003", "ucddb005", "ucddb006", "ucddb007",
    "ucddb008", "ucddb009", "ucddb010", "ucddb011", "ucddb012",
    "ucddb013", "ucddb014", "ucddb015", "ucddb017", "ucddb018",
    "ucddb019", "ucddb020", "ucddb021", "ucddb022", "ucddb023",
    "ucddb024", "ucddb025", "ucddb026", "ucddb027", "ucddb028",
]

# UCDDB R&K stage encoding -> Unified encoding (0=W, 1=N1, 2=N2, 3=N3/N4, 4=REM, -1=Unknown)
_UCDDB_STAGE_MAP: dict[int, int] = {
    0: 0,   # Wake
    1: 4,   # REM
    2: 1,   # Stage 1
    3: 2,   # Stage 2
    4: 3,   # Stage 3
    5: 3,   # Stage 4
    6: -1,  # Artifact
    7: -1,  # Indeterminate
}

# Canonical respiratory event type mapping
_UCDDB_EVENT_MAP: dict[str, str] = {
    "APNEA-O": "OA",
    "APNEA-C": "CA",
    "APNEA-M": "MA",
    "HYP-O": "HYP",
    "HYP-C": "HYP",
    "HYP-M": "HYP",
}

_TIME_LINE_RE = re.compile(
    r"^\s*(\d{2}):(\d{2}):(\d{2})\s+(\S+)(?:\s+(PB|CS))?\s+(\d+(?:\.\d+)?)\b"
)


def parse_ucddb_stage(stage_path: Path, n_seconds: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse UCDDB 30-second epoch sleep stage file into 1 Hz arrays."""
    raw_codes: list[int] = []
    with stage_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            tok = line.strip()
            if not tok:
                continue
            try:
                raw_codes.append(int(tok))
            except ValueError:
                continue

    unified_epochs = np.array(
        [_UCDDB_STAGE_MAP.get(c, -1) for c in raw_codes], dtype=np.int8
    )
    stage_1hz = np.repeat(unified_epochs, 30)

    if len(stage_1hz) >= n_seconds:
        stage_1hz = stage_1hz[:n_seconds]
    else:
        pad = np.full(n_seconds - len(stage_1hz), -1, dtype=np.int8)
        stage_1hz = np.concatenate([stage_1hz, pad])

    is_sleep = np.isin(stage_1hz, [1, 2, 3, 4])
    return stage_1hz, is_sleep


def parse_ucddb_respevt(
    respevt_path: Path,
    rec_start_sec_of_day: float,
    n_seconds: int,
    sleep_stage: np.ndarray,
    spo2_clean: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[list[RespiratoryEvent], dict[str, int]]:
    """Parse UCDDB `_respevt.txt` into standardized RespiratoryEvent objects.

    Handles wall-clock midnight wrap-around (e.g., 23:45:00 -> 00:15:00) and optional PB/CS tags.
    """
    max_nan_ratio = float(cfg["preprocessing"]["max_event_window_nan_ratio"])
    raw_type_counts: Counter[str] = Counter()
    events: list[RespiratoryEvent] = []

    with respevt_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = _TIME_LINE_RE.match(line)
            if not m:
                continue
            hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
            raw_type = m.group(4).upper()
            duration = float(m.group(6))
            raw_type_counts[raw_type] += 1

            # Normalize event type (ignore POSSIBLE or non-apnea/hypopnea markers)
            mapped_type = _UCDDB_EVENT_MAP.get(raw_type)
            if mapped_type is None:
                continue
            if duration <= 0:
                continue

            tod = hh * 3600.0 + mm * 60.0 + ss
            rel_start = tod - rec_start_sec_of_day
            # Midnight wrap-around: recording started in evening (e.g., 22:00) and event is at 01:00
            if rel_start < -3600.0:
                rel_start += 86400.0
            rel_end = rel_start + duration

            if rel_start < 0 or rel_end >= n_seconds:
                continue

            start_idx = int(round(rel_start))
            end_idx = int(round(rel_end))
            stage_at_end = int(sleep_stage[min(end_idx, n_seconds - 1)])
            # AASM standard: respiratory events begin in sleep and frequently terminate with
            # a brief arousal/wake epoch; count as sleep event if any portion overlaps sleep.
            span_lo = max(0, min(start_idx, n_seconds - 1))
            span_hi = min(n_seconds, max(end_idx + 1, span_lo + 1))
            in_sleep = bool(np.any(np.isin(sleep_stage[span_lo:span_hi], [1, 2, 3, 4])))

            # Check SpO2 completeness in local window [-30, +60]s around t_end
            w_lo = max(0, end_idx - 30)
            w_hi = min(n_seconds, end_idx + 60)
            win_slice = spo2_clean[w_lo:w_hi]
            nan_ratio = float(np.mean(~np.isfinite(win_slice))) if win_slice.size > 0 else 1.0
            valid = in_sleep and (nan_ratio <= max_nan_ratio)

            events.append(
                RespiratoryEvent(
                    event_id=len(events),
                    start_sec=rel_start,
                    end_sec=rel_end,
                    event_type=mapped_type,
                    sleep_stage_at_end=stage_at_end,
                    valid_for_hb=valid,
                )
            )

    # Sort strictly by event termination time (t_end)
    events.sort(key=lambda e: (e.end_sec, e.start_sec))
    events = [
        RespiratoryEvent(
            event_id=idx,
            start_sec=e.start_sec,
            end_sec=e.end_sec,
            event_type=e.event_type,
            sleep_stage_at_end=e.sleep_stage_at_end,
            valid_for_hb=e.valid_for_hb,
        )
        for idx, e in enumerate(events)
    ]
    return events, dict(raw_type_counts)


def _find_spo2_channel(ch_names: list[str]) -> str:
    for ch in ch_names:
        low = ch.lower().strip()
        if "spo2" in low or "sao2" in low or "ox" in low:
            return ch
    raise ValueError(f"No SpO2/SaO2 channel found in EDF channels: {ch_names}")


def _read_edf_spo2_channel(rec_path: Path) -> tuple[np.ndarray, float, str, float, str]:
    """Read only the SpO2 channel and recording start time directly from standard EDF (`.rec`).

    Returns:
        signal_phys: 1D float64 SpO2 array in physical units (%)
        fs_hz: Sampling frequency (Hz)
        ch_label: Matched channel label
        rec_start_tod: Recording start time of day in seconds
        rec_start_str: Recording start time formatted as HH:MM:SS
    """
    with rec_path.open("rb") as f:
        hdr = f.read(256)
        start_time_raw = hdr[176:184].decode("ascii", errors="ignore").strip()
        parts = start_time_raw.replace(":", ".").split(".")
        hh, mm, ss = int(parts[0]), int(parts[1]), int(parts[2])
        rec_start_tod = hh * 3600.0 + mm * 60.0 + ss
        rec_start_str = f"{hh:02d}:{mm:02d}:{ss:02d}"

        hdr_bytes = int(hdr[184:192].decode("ascii").strip())
        n_records = int(hdr[236:244].decode("ascii").strip())
        dur_record = float(hdr[244:252].decode("ascii").strip())
        ns = int(hdr[252:256].decode("ascii").strip())

        ch_hdr = f.read(ns * 256)
        labels = [ch_hdr[i * 16 : (i + 1) * 16].decode("ascii").strip() for i in range(ns)]
        phys_min = [
            float(ch_hdr[ns * 104 + i * 8 : ns * 104 + (i + 1) * 8].decode("ascii").strip())
            for i in range(ns)
        ]
        phys_max = [
            float(ch_hdr[ns * 112 + i * 8 : ns * 112 + (i + 1) * 8].decode("ascii").strip())
            for i in range(ns)
        ]
        dig_min = [
            float(ch_hdr[ns * 120 + i * 8 : ns * 120 + (i + 1) * 8].decode("ascii").strip())
            for i in range(ns)
        ]
        dig_max = [
            float(ch_hdr[ns * 128 + i * 8 : ns * 128 + (i + 1) * 8].decode("ascii").strip())
            for i in range(ns)
        ]
        n_samps = [
            int(ch_hdr[ns * 216 + i * 8 : ns * 216 + (i + 1) * 8].decode("ascii").strip())
            for i in range(ns)
        ]

        spo2_ch = _find_spo2_channel(labels)
        ch_idx = labels.index(spo2_ch)
        samples_per_rec = sum(n_samps)
        ch_offset = sum(n_samps[:ch_idx])
        ch_nsamp = n_samps[ch_idx]

        f.seek(hdr_bytes)
        raw_bytes = f.read()

    raw_i16 = np.frombuffer(raw_bytes, dtype="<i2")
    avail_recs = len(raw_i16) // samples_per_rec
    if n_records > 0:
        avail_recs = min(avail_recs, n_records)
    mat = raw_i16[: avail_recs * samples_per_rec].reshape(avail_recs, samples_per_rec)
    dig = mat[:, ch_offset : ch_offset + ch_nsamp].reshape(-1).astype(np.float64)

    scale = (phys_max[ch_idx] - phys_min[ch_idx]) / (dig_max[ch_idx] - dig_min[ch_idx])
    phys = (dig - dig_min[ch_idx]) * scale + phys_min[ch_idx]
    fs_hz = ch_nsamp / dur_record
    return phys, fs_hz, spo2_ch, rec_start_tod, rec_start_str


def load_ucddb_record(
    subject_id: str,
    raw_dir: str | Path,
    cfg: dict[str, Any],
) -> tuple[SpO2Record, dict[str, Any]]:
    """Load one UCDDB subject from `.rec` (EDF), `_respevt.txt`, and `_stage.txt`."""
    raw_path = Path(raw_dir)
    rec_path = raw_path / f"{subject_id}.rec"
    evt_path = raw_path / f"{subject_id}_respevt.txt"
    stg_path = raw_path / f"{subject_id}_stage.txt"

    data, fs_orig, spo2_ch, rec_start_tod, rec_start_str = _read_edf_spo2_channel(rec_path)
    spo2_1hz = downsample_to_1hz_median(data, fs_orig)
    spo2_clean, is_artifact = clean_spo2(spo2_1hz, cfg)
    n_seconds = len(spo2_clean)

    sleep_stage, is_sleep = parse_ucddb_stage(stg_path, n_seconds)
    events, raw_type_counts = parse_ucddb_respevt(
        evt_path, rec_start_tod, n_seconds, sleep_stage, spo2_clean, cfg
    )

    record = SpO2Record(
        subject_id=subject_id,
        dataset="ucddb",
        spo2_raw=spo2_1hz,
        spo2_clean=spo2_clean,
        is_artifact=is_artifact,
        sleep_stage=sleep_stage,
        is_sleep=is_sleep,
        events=events,
        fs_hz=1.0,
    )
    meta = {
        "spo2_channel": spo2_ch,
        "fs_orig_hz": fs_orig,
        "rec_start_time": rec_start_str,
        "raw_event_type_counts": raw_type_counts,
    }
    return record, meta


def save_record_parquet(record: SpO2Record, processed_root: str | Path) -> None:
    """Save a standardized SpO2Record to Parquet files under processed_root/<dataset>/."""
    base = Path(processed_root) / record.dataset
    sig_dir = base / "signals"
    evt_dir = base / "events"
    sig_dir.mkdir(parents=True, exist_ok=True)
    evt_dir.mkdir(parents=True, exist_ok=True)

    sig_df = pd.DataFrame(
        {
            "time_sec": np.arange(len(record.spo2_clean), dtype=np.int32),
            "spo2_raw": record.spo2_raw.astype(np.float32),
            "spo2_clean": record.spo2_clean.astype(np.float32),
            "is_artifact": record.is_artifact.astype(bool),
            "sleep_stage": record.sleep_stage.astype(np.int8),
            "is_sleep": record.is_sleep.astype(bool),
        }
    )
    sig_df.to_parquet(sig_dir / f"{record.subject_id}.parquet", index=False)

    evt_rows = [
        {
            "event_id": e.event_id,
            "start_sec": e.start_sec,
            "end_sec": e.end_sec,
            "duration_sec": e.duration_sec,
            "event_type": e.event_type,
            "sleep_stage_at_end": e.sleep_stage_at_end,
            "valid_for_hb": e.valid_for_hb,
        }
        for e in record.events
    ]
    evt_df = pd.DataFrame(
        evt_rows,
        columns=[
            "event_id",
            "start_sec",
            "end_sec",
            "duration_sec",
            "event_type",
            "sleep_stage_at_end",
            "valid_for_hb",
        ],
    )
    evt_df.to_parquet(evt_dir / f"{record.subject_id}.parquet", index=False)


def load_record_parquet(
    subject_id: str, dataset: str, processed_root: str | Path
) -> SpO2Record:
    """Load a standardized SpO2Record from local SSD Parquet files."""
    base = Path(processed_root) / dataset
    sig_df = pd.read_parquet(base / "signals" / f"{subject_id}.parquet")
    evt_df = pd.read_parquet(base / "events" / f"{subject_id}.parquet")

    events = [
        RespiratoryEvent(
            event_id=int(row.event_id),
            start_sec=float(row.start_sec),
            end_sec=float(row.end_sec),
            event_type=str(row.event_type),
            sleep_stage_at_end=int(row.sleep_stage_at_end),
            valid_for_hb=bool(row.valid_for_hb),
        )
        for row in evt_df.itertuples(index=False)
    ]
    return SpO2Record(
        subject_id=subject_id,
        dataset=dataset,
        spo2_raw=sig_df["spo2_raw"].to_numpy(dtype=np.float32),
        spo2_clean=sig_df["spo2_clean"].to_numpy(dtype=np.float32),
        is_artifact=sig_df["is_artifact"].to_numpy(dtype=bool),
        sleep_stage=sig_df["sleep_stage"].to_numpy(dtype=np.int8),
        is_sleep=sig_df["is_sleep"].to_numpy(dtype=bool),
        events=events,
        fs_hz=1.0,
    )

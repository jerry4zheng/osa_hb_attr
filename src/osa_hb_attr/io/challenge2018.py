"""PhysioNet/CinC Challenge 2018 ('You Snooze, You Win') parser and 1 Hz Parquet extractor.

Handles:
  - Exact WFDB `.hea` + `.arousal` parsing (sleep-stage transitions W/N1/N2/N3/R and paired
    `(resp_obstructiveapnea` / `resp_obstructiveapnea)` etc. at 200 Hz precision).
  - Direct strided NumPy MATLAB-v4 `SaO2` extraction (fast, low-RAM) with automatic unit
    normalization (handles both [0, 1] fraction and [0, 100]% encodings).
  - Exact same unified 1 Hz `SpO2Record` + Parquet output schema as UCDDB (zero coupling).
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import wfdb

from osa_hb_attr.config import RespiratoryEvent, SpO2Record
from osa_hb_attr.preprocessing.spo2_clean import clean_spo2, downsample_to_1hz_median

# Canonical Challenge 2018 sleep stage tokens -> unified encoding
_C2018_STAGE_MAP: dict[str, int] = {
    "W": 0,
    "N1": 1,
    "N2": 2,
    "N3": 3,
    "R": 4,
    "UNDEFINED": -1,
}

# Canonical respiratory event start/end token prefixes -> unified type
_C2018_RESP_MAP: dict[str, str] = {
    "resp_obstructiveapnea": "OA",
    "resp_centralapnea": "CA",
    "resp_mixedapnea": "MA",
    "resp_hypopnea": "HYP",
}

_GAIN_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)(?:\(([+-]?\d+)\))?")


def parse_c2018_header(hea_path: Path) -> dict[str, Any]:
    """Parse WFDB `.hea` file to extract fs, n_samples, n_channels, and SaO2 channel spec."""
    lines = [
        ln.strip()
        for ln in hea_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    top = lines[0].split()
    record_name = top[0]
    n_sig = int(top[1])
    fs_hz = float(top[2].split("/")[0])
    n_samples = int(top[3]) if len(top) >= 4 else 0

    channels: list[dict[str, Any]] = []
    for idx in range(n_sig):
        parts = lines[1 + idx].split()
        fname = parts[0]
        fmt = parts[1]
        gain_str = parts[2]
        m = _GAIN_RE.match(gain_str)
        gain = float(m.group(1)) if m else 1.0
        baseline = int(m.group(2)) if (m and m.group(2) is not None) else 0
        # ADC zero is field 4 (0-indexed: 0=file, 1=fmt, 2=gain, 3=adc_res, 4=adc_zero)
        adc_zero = int(parts[4]) if len(parts) > 4 else 0
        desc = parts[-1]
        channels.append(
            {
                "index": idx,
                "file": fname,
                "format": fmt,
                "gain": gain,
                "baseline": baseline,
                "adc_zero": adc_zero,
                "name": desc,
            }
        )

    sao2_ch = None
    for ch in channels:
        low = ch["name"].lower()
        if "sao2" in low or "spo2" in low:
            sao2_ch = ch
            break
    if sao2_ch is None:
        raise ValueError(f"No SaO2/SpO2 channel found in {hea_path}: {[c['name'] for c in channels]}")

    return {
        "record_name": record_name,
        "n_sig": n_sig,
        "fs_hz": fs_hz,
        "n_samples": n_samples,
        "duration_sec": int(np.floor(n_samples / fs_hz)),
        "sao2_channel": sao2_ch,
        "channels": channels,
    }


def parse_c2018_arousal(
    record_base_path: str | Path,
    n_seconds: int,
    fs_hz: float,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float, str]], dict[str, int]]:
    """Parse WFDB `.arousal` annotations into 1 Hz sleep stages and raw (start, end, type) events.

    Works with ONLY `.hea` + `.arousal` (no `.mat` required!), enabling fast metadata screening
    across all 994 Challenge 2018 subjects.
    """
    ann = wfdb.rdann(str(record_base_path), "arousal")
    ann_fs = float(ann.fs) if ann.fs else fs_hz
    samples = np.asarray(ann.sample, dtype=np.int64)
    notes = list(ann.aux_note)

    token_counts: Counter[str] = Counter()
    stage_transitions: list[tuple[int, int]] = []
    open_stacks: dict[str, list[float]] = {}
    raw_events: list[tuple[float, float, str]] = []

    for smp, raw_note in zip(samples, notes):
        note = str(raw_note).strip().strip("\x00")
        if not note:
            continue
        token_counts[note] += 1
        t_sec = float(smp) / ann_fs

        upper = note.upper()
        if upper in _C2018_STAGE_MAP:
            stage_transitions.append((int(round(t_sec)), _C2018_STAGE_MAP[upper]))
            continue

        # Paired respiratory event annotations: `(resp_xxx` ... `resp_xxx)`
        if note.startswith("("):
            key = note[1:].strip().lower()
            if key in _C2018_RESP_MAP:
                open_stacks.setdefault(key, []).append(t_sec)
        elif note.endswith(")"):
            key = note[:-1].strip().lower()
            if key in _C2018_RESP_MAP and open_stacks.get(key):
                start_s = open_stacks[key].pop(0)
                if t_sec > start_s:
                    raw_events.append((start_s, t_sec, _C2018_RESP_MAP[key]))

    # Reconstruct 1 Hz sleep stage timeline from transition markers
    sleep_stage = np.full(n_seconds, -1, dtype=np.int8)
    stage_transitions.sort(key=lambda x: x[0])
    for idx, (t0, stg) in enumerate(stage_transitions):
        lo = max(0, min(n_seconds, t0))
        hi = n_seconds if idx == len(stage_transitions) - 1 else max(lo, min(n_seconds, stage_transitions[idx + 1][0]))
        if hi > lo:
            sleep_stage[lo:hi] = stg

    is_sleep = np.isin(sleep_stage, [1, 2, 3, 4])
    raw_events.sort(key=lambda x: (x[1], x[0]))
    return sleep_stage, is_sleep, raw_events, dict(token_counts)


def read_c2018_sao2_fast(rec_dir: Path, subject_id: str, hdr: dict[str, Any]) -> np.ndarray:
    """Fast direct MATLAB-v4 (`16+24`) reader for ONLY the SaO2 channel; falls back to wfdb."""
    ch = hdr["sao2_channel"]
    mat_path = rec_dir / ch["file"]
    fmt = ch["format"]

    if fmt.startswith("16+"):
        byte_offset = int(fmt.split("+")[1])
        n_sig = int(hdr["n_sig"])
        ch_idx = int(ch["index"])
        gain = float(ch["gain"])
        baseline = float(ch["baseline"])

        raw_i16 = np.memmap(mat_path, dtype="<i2", mode="r", offset=byte_offset)
        n_frames = len(raw_i16) // n_sig
        if hdr["n_samples"] > 0:
            n_frames = min(n_frames, int(hdr["n_samples"]))
        # Strided slice reads ONLY the SaO2 channel into RAM (~10 MB instead of 134 MB)
        dig = np.array(raw_i16[: n_frames * n_sig].reshape(n_frames, n_sig)[:, ch_idx], dtype=np.float64)
        # Standard WFDB physical conversion: phys = (digital - baseline) / gain
        return (dig - baseline) / gain

    # Fallback to wfdb for non-16+offset formats
    rec = wfdb.rdrecord(str(rec_dir / subject_id), channel_names=[ch["name"]])
    return np.asarray(rec.p_signal[:, 0], dtype=np.float64)


def load_c2018_record(
    subject_id: str,
    raw_root: str | Path,
    cfg: dict[str, Any],
) -> tuple[SpO2Record, dict[str, Any]]:
    """Load and clean one Challenge 2018 record into the unified 1 Hz SpO2Record schema."""
    rec_dir = Path(raw_root) / subject_id
    hea_path = rec_dir / f"{subject_id}.hea"
    hdr = parse_c2018_header(hea_path)

    sao2_raw_hi = read_c2018_sao2_fast(rec_dir, subject_id, hdr)
    spo2_1hz = downsample_to_1hz_median(sao2_raw_hi, hdr["fs_hz"])
    spo2_clean, is_artifact = clean_spo2(spo2_1hz, cfg)
    n_seconds = len(spo2_clean)

    sleep_stage, is_sleep, raw_events, token_counts = parse_c2018_arousal(
        rec_dir / subject_id, n_seconds, hdr["fs_hz"]
    )

    max_nan_ratio = float(cfg["preprocessing"]["max_event_window_nan_ratio"])
    events: list[RespiratoryEvent] = []
    for start_s, end_s, ev_type in raw_events:
        if start_s < 0 or end_s >= n_seconds or (end_s - start_s) <= 0:
            continue
        start_idx = int(round(start_s))
        end_idx = int(round(end_s))
        stage_at_end = int(sleep_stage[min(end_idx, n_seconds - 1)])
        # AASM standard: count as sleep event if any portion of [start, end] overlaps sleep
        span_lo = max(0, min(start_idx, n_seconds - 1))
        span_hi = min(n_seconds, max(end_idx + 1, span_lo + 1))
        in_sleep = bool(np.any(is_sleep[span_lo:span_hi]))

        w_lo = max(0, end_idx - 30)
        w_hi = min(n_seconds, end_idx + 60)
        win_slice = spo2_clean[w_lo:w_hi]
        nan_ratio = float(np.mean(~np.isfinite(win_slice))) if win_slice.size > 0 else 1.0
        valid = in_sleep and (nan_ratio <= max_nan_ratio)

        events.append(
            RespiratoryEvent(
                event_id=len(events),
                start_sec=start_s,
                end_sec=end_s,
                event_type=ev_type,
                sleep_stage_at_end=stage_at_end,
                valid_for_hb=valid,
            )
        )

    record = SpO2Record(
        subject_id=subject_id,
        dataset="challenge2018",
        spo2_raw=spo2_1hz,
        spo2_clean=spo2_clean,
        is_artifact=is_artifact,
        sleep_stage=sleep_stage,
        is_sleep=is_sleep,
        events=events,
        fs_hz=1.0,
    )
    meta = {
        "spo2_channel": hdr["sao2_channel"]["name"],
        "fs_orig_hz": hdr["fs_hz"],
        "token_counts": token_counts,
    }
    return record, meta

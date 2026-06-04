import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_TEST_DIR = Path(__file__).resolve().parent

DEFAULT_SENSOR_MAP = {
    "Movella_DOT_1": "Pelvis",
    "Movella_DOT_2": "T8",
}
TIMESTAMP_TOLERANCE_US = 8333  # half of 1 MHz sample period

SENSOR_COLS = [
    "Pelvis q0",
    "Pelvis q1",
    "Pelvis q2",
    "Pelvis q3",
    "T8 q0",
    "T8 q1",
    "T8 q2",
    "T8 q3",
    "Pelvis y",
    "T8 y",
    "Pelvis z",
    "T8 z",
]

_ISO_FRAC_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\.(\d+)([+-]\d{2}:\d{2})$"
)


def resolve_input_path(path: str) -> Path:
    """Resolve a DOT JSON path (cwd, Test/, Test/data/, or as given)."""
    p = Path(path)
    if p.is_file():
        return p.resolve()

    candidates = [
        Path.cwd() / p,
        _TEST_DIR / p,
        _TEST_DIR / "data" / p.name,
        _TEST_DIR / "data" / p,
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()

    tried = ", ".join(str(c) for c in [p, *candidates])
    raise FileNotFoundError(f"File not found: {path}\nTried: {tried}")


def _normalize_iso_timestamp(dt_str: str) -> str:
    """Movella DOT may emit 5-digit fractional seconds; pad to 6 for fromisoformat."""
    dt_str = dt_str.replace("Z", "+00:00")
    m = _ISO_FRAC_RE.match(dt_str)
    if m:
        base, frac, tz = m.groups()
        frac = (frac + "000000")[:6]
        return f"{base}.{frac}{tz}"
    return dt_str


def _parse_iso(dt_str: str) -> float:
    """Return Unix timestamp in microseconds."""
    return datetime.fromisoformat(_normalize_iso_timestamp(dt_str)).timestamp() * 1_000_000


def _load_dot_device(path: str):
    path = str(resolve_input_path(path))
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    device = raw["device"]
    device_tag: str = device["deviceTag"]
    start_us: float = _parse_iso(device["startTime"])

    rows = []
    for entry in device["data"]:
        rel_us: int = entry["timestamp"]
        abs_us: float = start_us + rel_us
        m = entry["measurements"]
        q = m["quaternions"]
        av = m["angularVelocity"]
        ac = m["acceleration"]
        rows.append(
            {
                "abs_us": abs_us,
                "q0": q["w"],
                "q1": q["x"],
                "q2": q["y"],
                "q3": q["z"],
                "vy": av["y"],
                "az": ac["z"],
            }
        )

    df = pd.DataFrame(rows).sort_values("abs_us").reset_index(drop=True)
    return device_tag, start_us, df


def align_timestamps(df_a, df_b, tolerance_us: int = TIMESTAMP_TOLERANCE_US):
    ts_a = df_a["abs_us"].to_numpy()
    ts_b = df_b["abs_us"].to_numpy()

    matched_idx_a, matched_idx_b = [], []
    j = 0

    for i, ta in enumerate(ts_a):
        while j < len(ts_b) - 1 and ts_b[j] < ta - tolerance_us:
            j += 1

        best_j, best_diff = -1, tolerance_us + 1
        k = j
        while k < len(ts_b) and ts_b[k] <= ta + tolerance_us:
            diff = abs(ts_b[k] - ta)
            if diff < best_diff:
                best_diff = diff
                best_j = k
            k += 1

        if best_j >= 0:
            matched_idx_a.append(i)
            matched_idx_b.append(best_j)

    aligned_a = df_a.iloc[matched_idx_a].reset_index(drop=True)
    aligned_b = df_b.iloc[matched_idx_b].reset_index(drop=True)

    stats = {
        "total_a": len(df_a),
        "total_b": len(df_b),
        "matched": len(aligned_a),
        "dropped_a": len(df_a) - len(aligned_a),
        "dropped_b": len(df_b) - len(aligned_b),
    }
    return aligned_a, aligned_b, stats


def load_json_frames(
    dot1_path: str,
    dot2_path: str,
    sensor_map=None,
    tolerance_us: int = TIMESTAMP_TOLERANCE_US,
):
    """Load two Movella DOT JSON files and return an aligned SENSOR_COLS DataFrame."""
    if sensor_map is None:
        sensor_map = DEFAULT_SENSOR_MAP

    tag1, _, df1 = _load_dot_device(dot1_path)
    tag2, _, df2 = _load_dot_device(dot2_path)

    print(f"  DOT file 1: {tag1}  ({len(df1)} frames)")
    print(f"  DOT file 2: {tag2}  ({len(df2)} frames)")

    role1 = sensor_map.get(tag1)
    role2 = sensor_map.get(tag2)
    if role1 is None or role2 is None:
        known = list(sensor_map.keys())
        raise ValueError(
            f"deviceTag not found in sensor_map.\n"
            f"  File 1 tag: '{tag1}', File 2 tag: '{tag2}'\n"
            f"  Known tags: {known}\n"
            f"  Use --sensor-role to override, e.g.:\n"
            f"    --sensor-role {tag1}=Pelvis --sensor-role {tag2}=T8"
        )

    if role1 == "Pelvis" and role2 == "T8":
        df_pelvis, df_t8 = df1, df2
    elif role1 == "T8" and role2 == "Pelvis":
        df_pelvis, df_t8 = df2, df1
    else:
        raise ValueError(
            f"sensor_map must assign exactly one 'Pelvis' and one 'T8', "
            f"got '{role1}' and '{role2}'"
        )

    print(
        f"\nAligning timestamps (tolerance={tolerance_us} µs = {tolerance_us / 1000:.1f} ms)..."
    )
    df_pelvis_a, df_t8_a, stats = align_timestamps(df_pelvis, df_t8, tolerance_us)

    print(
        f"  Matched  : {stats['matched']} frames\n"
        f"  Dropped  : {stats['dropped_a']} Pelvis | {stats['dropped_b']} T8\n"
    )

    if stats["matched"] == 0:
        raise RuntimeError(
            "No frames matched after alignment. "
            "Try increasing --tolerance-us or check that both files "
            "cover the same recording session."
        )

    combined = pd.DataFrame(
        {
            "Pelvis q0": df_pelvis_a["q0"].values,
            "Pelvis q1": df_pelvis_a["q1"].values,
            "Pelvis q2": df_pelvis_a["q2"].values,
            "Pelvis q3": df_pelvis_a["q3"].values,
            "T8 q0": df_t8_a["q0"].values,
            "T8 q1": df_t8_a["q1"].values,
            "T8 q2": df_t8_a["q2"].values,
            "T8 q3": df_t8_a["q3"].values,
            "Pelvis y": df_pelvis_a["vy"].values,
            "T8 y": df_t8_a["vy"].values,
            "Pelvis z": df_pelvis_a["az"].values,
            "T8 z": df_t8_a["az"].values,
        }
    )
    return combined.reset_index(drop=True)

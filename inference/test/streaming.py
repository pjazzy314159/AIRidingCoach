import argparse
import time

import numpy as np
import pandas as pd
import requests

import preprocessing as pp

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from shared.settings import api_base_url, function_keys

# Function keys (empty = local Core Tools default)
_keys = function_keys()
FUNCTION_WARMUP_KEY = _keys["warmup"]
FUNCTION_REALTIME_KEY = _keys["realtime"]
FUNCTION_BULK_KEY = _keys["bulk"]
FUNCTION_STREAM_KEY = _keys["stream"]

def _normalize_api_base_url(url: str | None) -> str:
    base = (url or "").strip().rstrip("/")
    if not base:
        raise ValueError("BASE_API_URL is not set (copy .env.example to .env)")
    if not base.startswith("http"):
        base = f"https://{base}"
    if not base.endswith("/api"):
        base = f"{base}/api"
    return base


BASE_API_URL = _normalize_api_base_url(api_base_url())

BATCH_SIZE = 90
STEP_SIZE = 60
DELAY = 0

# -- Latency/ requests breakdown --
def percentile_ms(values, q):
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float64), q))

def _fmt_ms(x):
    return "n/a" if x is None else f"{float(x):.0f}"


def _extract_top_predictions(pred: dict) -> list[dict]:
    top = pred.get("TopPredictions")
    if isinstance(top, list) and top:
        return top[:2]

    probs = pred.get("Probabilities", {})
    if isinstance(probs, dict) and probs:
        ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)[:2]
        return [{"Gait": gait, "Confidence": prob} for gait, prob in ranked]

    return [{"Gait": pred.get("Gait", "unknown"), "Confidence": pred.get("Confidence", 0.0)}]


def _print_prediction(pred: dict):
    top2 = _extract_top_predictions(pred)
    primary = top2[0]
    print(f"\n\033[1m{primary['Gait']}: {float(primary['Confidence']):.2f}\033[0m")
    if len(top2) > 1:
        secondary = top2[1]
        print(f"    ({secondary['Gait']}): {float(secondary['Confidence']):.2f}")


_session = requests.Session()
_session.trust_env = False

def _post_with_retry(url: str, payload: dict):
    try:
        t0 = time.perf_counter()
        resp = _session.post(url, json=payload, timeout=60)
        client_ms = (time.perf_counter() - t0) * 1000
        resp_ms = resp.elapsed.total_seconds() * 1000
        connect_ms = client_ms - resp_ms
        return resp, client_ms, resp_ms, connect_ms
    except requests.exceptions.ReadTimeout:
        t0 = time.perf_counter()
        resp = _session.post(url, json=payload, timeout=60)
        client_ms = (time.perf_counter() - t0) * 1000
        resp_ms = resp.elapsed.total_seconds() * 1000
        connect_ms = client_ms - resp_ms
        return resp, client_ms, resp_ms, connect_ms

# -- Inference mode: Real-time streaming --
def run_realtime_test(df: pd.DataFrame, api_url: str, gait_label: str = None):
    all_frames = df[pp.SENSOR_COLS].to_dict(orient="records")
    total = len(all_frames)
    n_batches = (total - BATCH_SIZE) // STEP_SIZE + 1

    print(f"\nMode: realtime | Frames: {total} | Est. requests: {n_batches}")
    print("=" * 30)

    buffer = []
    request_count = 0
    correct = 0
    frame_cursor = 0
    stats = []
    request_latencies = []

    for frame in all_frames:
        buffer.append(frame)
        if len(buffer) < BATCH_SIZE:
            continue

        payload = {
            "frames": buffer[:BATCH_SIZE],
            "frame_index": frame_cursor,
            "confidence_threshold": 0.5,
            "include_probabilities": True,
        }

        try:
            resp, elapsed, resp_ms, connect_ms = _post_with_retry(api_url, payload)
        except requests.exceptions.ConnectionError:
            print("Cannot connect, run `func start --verbose`")
            break
        except Exception as exc:
            print(f"Request failed: {exc}")
            break

        request_count += 1
        request_latencies.append(elapsed)
        data = resp.json()

        server_ms = data.get("latency_ms") if isinstance(data, dict) else None
        overhead_ms = (float(elapsed) - float(server_ms)) if server_ms is not None else None

        print(
            f"\n[Req #{request_count:>3}] | Frames [{frame_cursor}-{frame_cursor + BATCH_SIZE - 1}] "
            f"client={elapsed:.0f}ms | resp={resp_ms:.0f}ms | connect={connect_ms:.0f}ms | "
            f"server={_fmt_ms(server_ms)}ms | overhead={_fmt_ms(overhead_ms)}ms"
        )

        if resp.status_code == 200:
            for pred in data.get("predictions", []):
                gait = pred["Gait"]
                conf = pred["Confidence"]
                is_correct = (gait_label is None) or (gait == gait_label)
                if is_correct and gait_label is not None:
                    correct += 1

                _print_prediction(pred)

                stats.append(
                    {
                        "request": request_count,
                        "mode": "realtime",
                        "predicted": gait,
                        "actual": gait_label,
                        "confidence": conf,
                        "latency_ms": elapsed,
                    }
                )
        else:
            print(f"ERROR {resp.status_code}: {data}")

        buffer = buffer[STEP_SIZE:]
        frame_cursor += STEP_SIZE

        if DELAY > 0:
            time.sleep(DELAY)

    total_preds = len(stats)
    accuracy = correct / total_preds * 100 if (total_preds and gait_label) else None
    print_summary("realtime", request_count, total_preds, stats, request_latencies, accuracy)

    return pd.DataFrame(stats)

# -- Inference mode: bulk/Bulk --

def run_bulk_test(df: pd.DataFrame, api_url: str):
    all_frames = df[pp.SENSOR_COLS].to_dict(orient="records")
    payload = {
        "frames": all_frames,
        "batch_size": BATCH_SIZE,
        "step_size": STEP_SIZE,
        "confidence_threshold": 0.5,
        "include_probabilities": True,
    }

    print(f"\nMode: batch | Frames: {len(all_frames)} | Batch size: {BATCH_SIZE} | Step: {STEP_SIZE}")
    print("=" * 70)

    stats = []
    request_latencies = []

    try:
        resp, client_ms, resp_ms, connect_ms = _post_with_retry(api_url, payload)
    except requests.exceptions.ConnectionError:
        print("Cannot connect, run `func start`")
        return pd.DataFrame(stats)
    except Exception as exc:
        print(f"Request failed: {exc}")
        return pd.DataFrame(stats)

    request_latencies.append(client_ms)

    if not resp.text or not resp.text.strip():
        print(
            f"[batch req] status={resp.status_code} "
            f"client={client_ms:.0f}ms | resp={resp_ms:.0f}ms | connect={connect_ms:.0f}ms"
        )
        print(f"ERROR: Server returned empty response (status {resp.status_code})")
        return pd.DataFrame(stats)

    try:
        data = resp.json()
    except Exception as e:
        print(f"ERROR parsing JSON: {e}")
        print(f"  Response text: {resp.text[:500]}")
        return pd.DataFrame(stats)

    server_ms = data.get("latency_ms") if isinstance(data, dict) else None
    overhead_ms = (float(client_ms) - float(server_ms)) if server_ms is not None else None

    print(
        f"[batch req] status={resp.status_code} "
        f"client={client_ms:.0f}ms | resp={resp_ms:.0f}ms | connect={connect_ms:.0f}ms | "
        f"server={_fmt_ms(server_ms)}ms | overhead={_fmt_ms(overhead_ms)}ms"
    )
    if resp.status_code != 200:
        print(f"ERROR {resp.status_code}: {data}")
        return pd.DataFrame(stats)  

    for batch in data.get("batches", []):
        frame_index = batch.get("frame_index", -1)
        for pred in batch.get("predictions", []):
            _print_prediction(pred)
            stats.append(
                {
                    "request": 1,
                    "mode": "bulk",
                    "frame_index": frame_index,
                    "predicted": pred["Gait"],
                    "confidence": pred["Confidence"],
                    "latency_ms": client_ms,
                }
            )

    print_summary("batch", 1, len(stats), stats, request_latencies, accuracy=True)
    return pd.DataFrame(stats)


def print_summary(mode: str, requests_count: int, total_preds: int, stats: list, request_latencies: list, accuracy):
    conf_values = [s["confidence"] for s in stats] if stats else []
    print(f"\n{'=' * 30}")
    print(f"  Mode       : {mode}")
    print(f"  Requests   : {requests_count}")
    print(f"  Predictions: {total_preds}")
    if accuracy is not None:
        print(f"  Accuracy   : {accuracy:.2f}%")
    if conf_values:
        print(f"  Avg conf   : {np.mean(conf_values):.2f}")
    if request_latencies:
        print(f"  Avg latency: {np.mean(request_latencies):.0f}ms")

def run_stream_test(
    dot1_path: str,
    dot2_path: str,
    api_url: str,
    *,
    tolerance_us: int = pp.TIMESTAMP_TOLERANCE_US,
    fallback_bulk_url: str | None = None,
):
    import json

    if not FUNCTION_STREAM_KEY:
        raise SystemExit("Missing FUNCTION_STREAM_KEY in .env (optional for local if auth disabled)")

    dot1_path = str(pp.resolve_input_path(dot1_path))
    dot2_path = str(pp.resolve_input_path(dot2_path))

    # Load raw JSON as-is (no client-side alignment)
    with open(dot1_path, "r", encoding="utf-8") as f:
        raw1 = json.load(f)["device"]
    with open(dot2_path, "r", encoding="utf-8") as f:
        raw2 = json.load(f)["device"]

    # Assign pelvis/t8 based on DEFAULT_SENSOR_MAP (Movella_DOT_1=Pelvis, Movella_DOT_2=T8)
    all_sensors = {raw1["deviceTag"]: raw1, raw2["deviceTag"]: raw2}
    sensor_pelvis = next(s for tag, s in all_sensors.items() if pp.DEFAULT_SENSOR_MAP.get(tag) == "Pelvis")
    sensor_t8     = next(s for tag, s in all_sensors.items() if pp.DEFAULT_SENSOR_MAP.get(tag) == "T8")

    payload = {
        "sensor_pelvis": sensor_pelvis,
        "sensor_t8": sensor_t8,
        "confidence_threshold": 0.5,
        "include_probabilities": True,
    }

    print(f"\nMode: stream | Pelvis: {sensor_pelvis['deviceTag']} | T8: {sensor_t8['deviceTag']}")
    print(f"  Frames: {len(sensor_pelvis['data'])} (pelvis) | {len(sensor_t8['data'])} (t8)")
    print("=" * 70)

    try:
        resp, client_ms, resp_ms, connect_ms = _post_with_retry(api_url, payload)
    except requests.exceptions.ConnectionError:
        print("Cannot connect, run `func start`")
        return
    except Exception as exc:
        print(f"Request failed: {exc}")
        return

    data = resp.json() if resp.text.strip() else {}
    server_ms = data.get("latency_ms")
    overhead_ms = (float(client_ms) - float(server_ms)) if server_ms is not None else None

    print(
        f"[Stream req] status={resp.status_code} "
        f"client={client_ms:.0f}ms | resp={resp_ms:.0f}ms | connect={connect_ms:.0f}ms | "
        f"server={_fmt_ms(server_ms)}ms | overhead={_fmt_ms(overhead_ms)}ms"
    )

    if resp.status_code == 404 and fallback_bulk_url:
        print(
            "  Falling back: client-side alignment + POST /classify/bulk\n"
        )
        df = pp.load_json_frames(
            dot1_path,
            dot2_path,
            sensor_map=pp.DEFAULT_SENSOR_MAP,
            tolerance_us=tolerance_us,
        )
        run_bulk_test(df, fallback_bulk_url)
        return

    if resp.status_code != 200:
        print(f"ERROR {resp.status_code}: {data}")
        return

    alignment = data.get("alignment", {})
    print(
        f"  Alignment: matched={alignment.get('matched_frames')} frames | "
        f"dropped={alignment.get('dropped')}"
    )

    for pred in data.get("predictions", []):
        _print_prediction(pred)

    print(f"\n  Total predictions: {data.get('count', 0)}")


def warmup(base_api_url: str):
    print("Warming up server...")
    try:
        url = f"{base_api_url}/warmup?code={FUNCTION_WARMUP_KEY}"
        resp = requests.get(url, timeout=60)
        print(f"  Warmup done: {resp.status_code}")
    except Exception as exc:
        print(f"  Warmup failed: {exc}")

def _parse_sensor_role(raw: str) -> tuple[str, str]:
    """Parse 'Movella_DOT_1=Pelvis' into ('Movella_DOT_1', 'Pelvis')."""
    raw = raw.strip()
    if "=" not in raw:
        raise argparse.ArgumentTypeError(
            f"Invalid format '{raw}'. Expected: DeviceTag=Role  (e.g. Movella_DOT_1=Pelvis)"
        )
    tag, role = raw.split("=", 1)
    tag, role = tag.strip(), role.strip()
    if role not in ("Pelvis", "T8"):
        raise argparse.ArgumentTypeError(
            f"Role must be 'Pelvis' or 'T8', got '{role}'"
        )
    return tag, role


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Gait classification test client (Movella DOT JSON input only)",
    )
    parser.add_argument(
        "--mode",
        choices=["realtime", "bulk", "both", "stream"],
        default="stream",
        help="Inference mode (default: stream = server-side DOT JSON)",
    )
    parser.add_argument(
        "--json",
        nargs=2,
        required=True,
        metavar=("DOT1_PATH", "DOT2_PATH"),
        help="Two Movella DOT JSON files (e.g. Movella_DOT_1.json Movella_DOT_2.json)",
    )
    parser.add_argument(
        "--sensor-role",
        type=_parse_sensor_role,
        action="append",
        dest="sensor_roles",
        metavar="TAG=ROLE",
        help=(
            "Assign Pelvis/T8 to a deviceTag. Repeat twice if tags differ from defaults. "
            "Example: --sensor-role Movella_DOT_1=Pelvis --sensor-role Movella_DOT_3=T8"
        ),
    )
    parser.add_argument(
        "--tolerance-us",
        type=int,
        default=pp.TIMESTAMP_TOLERANCE_US,
        help=(
            f"Timestamp match tolerance in microseconds "
            f"(default: {pp.TIMESTAMP_TOLERANCE_US} = {pp.TIMESTAMP_TOLERANCE_US / 1000:.1f} ms)"
        ),
    )
    args = parser.parse_args()

    dot1 = pp.resolve_input_path(args.json[0])
    dot2 = pp.resolve_input_path(args.json[1])
    print(f"Using JSON input:\n  {dot1}\n  {dot2}")

    warmup(BASE_API_URL)

    if args.mode == "stream":
        run_stream_test(
            str(dot1),
            str(dot2),
            api_url=f"{BASE_API_URL}/classify/realtime-inference?code={FUNCTION_STREAM_KEY}",
            tolerance_us=args.tolerance_us,
            fallback_bulk_url=f"{BASE_API_URL}/classify/bulk?code={FUNCTION_BULK_KEY}",
        )
    else:
        sensor_map = dict(args.sensor_roles) if args.sensor_roles else pp.DEFAULT_SENSOR_MAP
        df = pp.load_json_frames(
            str(dot1),
            str(dot2),
            sensor_map=sensor_map,
            tolerance_us=args.tolerance_us,
        )

        match args.mode:
            case "realtime":
                run_realtime_test(
                    df,
                    f"{BASE_API_URL}/classify/realtime?code={FUNCTION_REALTIME_KEY}",
                    gait_label=None,
                )
            case "bulk":
                run_bulk_test(df, f"{BASE_API_URL}/classify/bulk?code={FUNCTION_BULK_KEY}")
            case "both":
                run_realtime_test(
                    df,
                    f"{BASE_API_URL}/classify/realtime?code={FUNCTION_REALTIME_KEY}",
                    gait_label=None,
                )
                run_bulk_test(df, f"{BASE_API_URL}/classify/bulk?code={FUNCTION_BULK_KEY}")
            case _:
                raise ValueError(f"Invalid mode: {args.mode}")
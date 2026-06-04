import json
import logging
import os
import sys
import threading
import time
import warnings
from pathlib import Path

import azure.functions as func
import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.settings import env_bool as _settings_bool, env_int as _settings_int, model_paths

from dotenv import load_dotenv

load_dotenv(REPO_ROOT / ".env")
warnings.filterwarnings("ignore")
logging.info("Inference app started")
app = func.FunctionApp()

WINDOW_SIZE = _settings_int("WINDOW_SIZE", 60)
STEP_SIZE = _settings_int("STEP_SIZE", 30)
MIN_FRAMES = WINDOW_SIZE
REALTIME_MAX_FRAMES = _settings_int("REALTIME_MAX_FRAMES", 180)
BULK_DEFAULT_BATCH_SIZE = _settings_int("BULK_DEFAULT_BATCH_SIZE", 90)
BULK_DEFAULT_STEP_SIZE = _settings_int("BULK_DEFAULT_STEP_SIZE", 60)
MAX_BULK_BATCHES = _settings_int("MAX_BULK_BATCHES", 500)
INFERENCE_SLOT_TIMEOUT_MS = _settings_int("INFERENCE_SLOT_TIMEOUT_MS", 4000)
MAX_CONCURRENT_INFERENCES = _settings_int("MAX_CONCURRENT_INFERENCES", 4)
TIMESTAMP_TOLERANCE_US = _settings_int("TIMESTAMP_TOLERANCE_US", 8333)

# -- model cache --
_model, _feat_cols, _le, _sensor_cols = None, None, None, None
_lock = threading.Lock()
_inference_slots = threading.BoundedSemaphore(MAX_CONCURRENT_INFERENCES)

def _is_initialized() -> bool:
    return (
        _model is not None
        and _feat_cols is not None
        and _le is not None
        and _sensor_cols is not None
    )

def init_model():
    global _model, _feat_cols, _le, _sensor_cols
    if _is_initialized():
        return

    with _lock:
        if _is_initialized():
            return

        paths = model_paths()
        model_path = paths["model"]
        feat_path = paths["features"]
        label_path = paths["label_encoder"]

        try:
            _model = joblib.load(model_path)
            _feat_cols = joblib.load(feat_path)
            _le = joblib.load(label_path)
            _sensor_cols = _derive_sensor_cols(_feat_cols)
            logging.info("Model loaded successfully. Sensor columns: %d", len(_sensor_cols))
        except Exception as exc:
            logging.exception("Init model failed")
            raise RuntimeError(f"Init model failed: {exc}") from exc


def _derive_sensor_cols(feat_cols):
    '''
    Get sensor columns from feature_cols.pkl
    '''
    sensor_cols = []
    for feat in feat_cols:
        parts = str(feat).rsplit("_", 2)
        if len(parts) >= 2:
            sensor_name = parts[1]
            if sensor_name not in sensor_cols:
                sensor_cols.append(sensor_name)
    if not sensor_cols:
        raise RuntimeError("No sensor columns derived from feature columns")
    return sensor_cols


def _extract_feature_row(window_frames):
    '''
    Extract features from a window of frames.
        Calculate mean, std, min, max, median, and range
    '''
    arr = np.array(
        [[frame[col] for col in _sensor_cols] for frame in window_frames],
        dtype=np.float32,
    )
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    min_ = arr.min(axis=0)
    max_ = arr.max(axis=0)
    median = np.median(arr, axis=0)
    range_ = max_ - min_
    return np.stack([mean, std, min_, max_, median, range_], axis=1).flatten().reshape(1, -1)


def _top_predictions(proba, limit=2):
    ranked = sorted(
        (
            {
                "gait": str(_le.inverse_transform([cls])[0]),
                "confidence": round(float(p), 2),
            }
            for cls, p in zip(_model.classes_, proba)
        ),
        key=lambda item: item["confidence"],
        reverse=True,
    )
    return ranked[:limit]


def _predict_sliding(frames, confidence_threshold, include_probabilities):
    init_model()
    results = []
    frames_num = len(frames)

    for start in range(0, frames_num - WINDOW_SIZE + 1, STEP_SIZE):
        window = frames[start : start + WINDOW_SIZE]
        X = _extract_feature_row(window)

        pred_enc = _model.predict(X)[0]
        pred_label = _le.inverse_transform(np.array([pred_enc]).ravel())[0]
        proba = _model.predict_proba(X)[0]
        confidence = float(proba.max())

        if confidence_threshold is not None and confidence < confidence_threshold:
            pred_label = "uncertain"

        prediction = {
            "gait": pred_label,
            "confidence": round(confidence, 2),
            "windowStartIndex": start,
            "windowStartTimestamp": window[0].get("raw_timestamp"),
            "windowEndTimestamp": window[-1].get("raw_timestamp"),
        }

        if include_probabilities:
            prediction["topPredictions"] = _top_predictions(proba, limit=2)

        results.append(prediction)

    return results


def _parse_json(req):
    try:
        return req.get_json()
    except ValueError as exc:
        raise ValueError("Invalid JSON payload") from exc


def _validate_frames(frames):
    '''
    Guarantee it has enough frames and it is a list.
    '''
    if frames is None:
        raise ValueError("Missing field: frames")
    if not isinstance(frames, list):
        raise ValueError("Frames must be a list")
    if len(frames) < MIN_FRAMES:
        raise ValueError(f"Need at least {MIN_FRAMES} frames, got {len(frames)}")


def _with_inference_slot(func_to_run):
    '''
    Limit number of concurrent inferences [MAX_CONCURRENT_INFERENCES].
        Raise if overloaded -> 429
    '''
    acquired = _inference_slots.acquire(timeout=INFERENCE_SLOT_TIMEOUT_MS / 1000.0)
    if not acquired:
        raise TimeoutError("Inference is busy, please retry shortly")
    try:
        return func_to_run()
    finally:
        _inference_slots.release()


def _run_realtime_inference(body, include_probabilities):
    '''
    Validate real-time length limitation of 180 frames.
        Calculate number of predictions, latency, and results
    '''
    frames = body.get("frames", None)
    _validate_frames(frames)
    if len(frames) > REALTIME_MAX_FRAMES:
        raise ValueError(
            f"Realtime API accepts at most {REALTIME_MAX_FRAMES} frames, got {len(frames)}"
        )

    threshold = body.get("confidence_threshold", None)
    start = time.perf_counter()
    predictions = _with_inference_slot(
        lambda: _predict_sliding(frames, threshold, include_probabilities=include_probabilities)
    )
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    return {
        "predictions": predictions,
        "count": len(predictions),
        "latency_ms": elapsed_ms,
    }


def _split_into_batches(frames, batch_size, step_size):
    '''
    Split frames into small batches for bulk inference.
        [start: start + batch_size] with step_size
    '''
    batches = []
    for start in range(0, len(frames) - batch_size + 1, step_size):
        batches.append((start, frames[start : start + batch_size]))
    return batches


def _body_int(body, key, fallback):
    '''
    Convert body value to int, with fallback and validation.
    '''
    value = body.get(key, fallback)
    try:
        parsed = int(value)
        return parsed if parsed > 0 else fallback
    except (ValueError, TypeError):
        return fallback


def _handle_realtime_request(req):
    '''
    Handle real-time inference request.
        Validate request body, run inference, and return results
    '''
    try:
        body = _parse_json(req)
        include_probabilities = bool(body.get("include_probabilities", True))
        result = _run_realtime_inference(body, include_probabilities=include_probabilities)
        logging.info(
            "Realtime request completed frame_index=%s count=%s latency_ms=%s",
            body.get("frame_index", -1),
            result.get("count", 0),
            result.get("latency_ms", 0),
        )
        return func.HttpResponse(
            json.dumps(result),
            status_code=200,
            mimetype="application/json",
        )
    except KeyError as exc:
        return _error(f"Missing sensor column: {exc}", 400)
    except ValueError as exc:
        return _error(str(exc), 400)
    except TimeoutError as exc:
        return _error(str(exc), 429)
    except Exception as exc:
        logging.exception("Realtime inference failed")
        return _error(str(exc), 500)

def _dot_json_to_df(device_data):
    '''Parse raw Movella DOT device dict to DataFrame.'''
    start_us = _parse_iso_us(device_data["startTime"])
    rows = []
    for entry in device_data["data"]:
        m = entry["measurements"]
        q = m["quaternions"]
        rows.append({
            "raw_timestamp": entry["timestamp"],
            "abs_us": start_us + entry["timestamp"],
            "q0": q["w"], "q1": q["x"], "q2": q["y"], "q3": q["z"],
            "vy": m["angularVelocity"]["y"],
            "az": m["acceleration"]["z"],
        })
    import pandas as pd
    return pd.DataFrame(rows).sort_values("abs_us").reset_index(drop=True)


def _parse_iso_us(dt_str):
    '''ISO string -> Unix microseconds.'''
    import re
    from datetime import datetime

    dt_str = dt_str.replace("Z", "+00:00")
    m = re.match(
        r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\.(\d+)([+-]\d{2}:\d{2})$",
        dt_str,
    )
    if m:
        base, frac, tz = m.groups()
        frac = (frac + "000000")[:6]
        dt_str = f"{base}.{frac}{tz}"
    return datetime.fromisoformat(dt_str).timestamp() * 1_000_000


def _align(df_a, df_b, tolerance_us=TIMESTAMP_TOLERANCE_US):
    '''Nearest-neighbour timestamp alignment.'''
    import numpy as np
    ts_a = df_a["abs_us"].to_numpy()
    ts_b = df_b["abs_us"].to_numpy()
    matched_a, matched_b = [], []
    j = 0
    for i, ta in enumerate(ts_a):
        while j < len(ts_b) - 1 and ts_b[j] < ta - tolerance_us:
            j += 1
        best_j, best_diff = -1, tolerance_us + 1
        k = j
        while k < len(ts_b) and ts_b[k] <= ta + tolerance_us:
            diff = abs(ts_b[k] - ta)
            if diff < best_diff:
                best_diff, best_j = diff, k
            k += 1
        if best_j >= 0:
            matched_a.append(i)
            matched_b.append(best_j)
    a = df_a.iloc[matched_a].reset_index(drop=True)
    b = df_b.iloc[matched_b].reset_index(drop=True)
    return a, b, {
        "matched": len(a),
        "dropped_a": len(df_a) - len(a),
        "dropped_b": len(df_b) - len(b),
    }

def _build_frames(pelvis_df, t8_df):
    '''Merge 2 aligned DataFrames'''
    frames = []
    for i in range(len(pelvis_df)):
        p, t = pelvis_df.iloc[i], t8_df.iloc[i]
        frames.append({
            "raw_timestamp": int(p["raw_timestamp"]),
            "Pelvis q0": p["q0"], "Pelvis q1": p["q1"],
            "Pelvis q2": p["q2"], "Pelvis q3": p["q3"],
            "T8 q0": t["q0"],    "T8 q1": t["q1"],
            "T8 q2": t["q2"],    "T8 q3": t["q3"],
            "Pelvis y": p["vy"], "T8 y": t["vy"],
            "Pelvis z": p["az"], "T8 z": t["az"],
        })
    return frames

@app.route(route="classify/realtime-inference", methods=["POST"])
def gait_classify_realtime_inference(req):
    try:
        body = _parse_json(req)

        raw_pelvis = body.get("sensor_pelvis")
        raw_t8 = body.get("sensor_t8")
        if raw_pelvis is None or raw_t8 is None:
            return _error("Missing 'sensor_pelvis' or 'sensor_t8'", 400)

        # Align timestamps 
        pelvis_df = _dot_json_to_df(raw_pelvis)
        t8_df = _dot_json_to_df(raw_t8)
        aligned_pelvis, aligned_t8, stats = _align(pelvis_df, t8_df)

        if stats["matched"] == 0:
            return _error("No frames matched after timestamp alignment", 400)

        frames = _build_frames(aligned_pelvis, aligned_t8)
        _validate_frames(frames)

        threshold = body.get("confidence_threshold", None)
        include_probabilities = bool(body.get("include_probabilities", True))

        start = time.perf_counter()
        predictions = _with_inference_slot(
            lambda: _predict_sliding(frames, threshold, include_probabilities=include_probabilities)
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        
        result = {
            "predictions": predictions,
            "count": len(predictions),
            "latencyMs": elapsed_ms,
            "alignment": {
                "matchedFrames": stats["matched"],
                "dropped": stats["dropped_a"]
            },
        }

        return func.HttpResponse(
            json.dumps(result),
            status_code=200,
            mimetype="application/json",
        )
    except ValueError as exc:
        return _error(str(exc), 400)
    except TimeoutError as exc:
        return _error(str(exc), 429)
    except Exception as exc:
        logging.exception("Stream inference failed")
        return _error(str(exc), 500)

@app.route(route="classify/realtime", methods=["POST"])
def gait_classify_realtime(req):
    return _handle_realtime_request(req)


@app.route(route="classify/bulk", methods=["POST"])
def gait_classify_bulk(req):
    try:
        body = _parse_json(req)

        raw_batches = body.get("batches", None)
        if raw_batches is not None:
            if not isinstance(raw_batches, list):
                return _error("batches must be a list", 400)
            batches = []
            for idx, item in enumerate(raw_batches):
                if not isinstance(item, dict):
                    return _error(f"Batch index {idx} must be an object", 400)
                frames = item.get("frames", None)
                _validate_frames(frames)
                batches.append((item.get("frame_index", idx), frames))
        else:
            frames = body.get("frames", None)
            _validate_frames(frames)
            batch_size = _body_int(body, "batch_size", BULK_DEFAULT_BATCH_SIZE)
            step_size = _body_int(body, "step_size", BULK_DEFAULT_STEP_SIZE)
            if batch_size < WINDOW_SIZE:
                return _error(f"batch_size must be >= {WINDOW_SIZE}", 400)
            if step_size > batch_size:
                return _error("step_size must be <= batch_size", 400)
            batches = _split_into_batches(frames, batch_size=batch_size, step_size=step_size)
            if not batches:
                return _error("Could not form any batch from frames", 400)

        if len(batches) > MAX_BULK_BATCHES:
            return _error(
                f"Too many batches: {len(batches)} > {MAX_BULK_BATCHES}. Split the request.",
                413,
            )

        threshold = body.get("confidence_threshold", None)
        include_probabilities = bool(body.get("include_probabilities", False))

        start = time.perf_counter()
        results = []
        for frame_index, batch_frames in batches:
            predictions = _with_inference_slot(
                lambda bf=batch_frames: _predict_sliding(
                    bf,
                    threshold,
                    include_probabilities=include_probabilities,
                )
            )
            results.append(
                {
                    "frame_index": frame_index,
                    "predictions": predictions,
                    "count": len(predictions),
                }
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        response_body = {
            "batches": results,
            "batch_count": len(results),
            "latency_ms": elapsed_ms,
            "batch_size": batch_size if raw_batches is None else None,
            "step_size": step_size if raw_batches is None else None,
        }
        logging.info(
            "Bulk request completed batch_count=%s latency_ms=%s",
            response_body["batch_count"],
            response_body["latency_ms"],
        )
        return func.HttpResponse(
            json.dumps(
                response_body
            ),
            status_code=200,
            mimetype="application/json",
        )
    except KeyError as exc:
        return _error(f"Missing sensor column: {exc}", 400)
    except ValueError as exc:
        return _error(str(exc), 400)
    except TimeoutError as exc:
        return _error(str(exc), 429)
    except Exception as exc:
        logging.exception("Bulk inference failed")
        return _error(str(exc), 500)


@app.route(route="warmup", methods=["GET", "POST"])
def warmup(req):
    try:
        start = time.perf_counter()
        init_model()
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return func.HttpResponse(
            json.dumps(
                {
                    "status": "ready",
                    "model_initialized": _is_initialized(),
                    "latency_ms": elapsed_ms,
                    "window_size": WINDOW_SIZE,
                    "step_size": STEP_SIZE,
                }
            ),
            status_code=200,
            mimetype="application/json",
        )
    except Exception as exc:
        logging.exception("Warmup failed")
        return _error(str(exc), 500)


@app.route(route="health", methods=["GET"])
def health(req):
    return func.HttpResponse(
        json.dumps(
            {
                "status": "ok",
                "model_initialized": _is_initialized(),
                "max_concurrent_inferences": MAX_CONCURRENT_INFERENCES,
                "keepalive_enable": _settings_bool("KEEPALIVE_ENABLE", False),
            }
        ),
        status_code=200,
        mimetype="application/json",
    )


def _register_keepalive_timer():
    schedule = os.getenv("KEEPALIVE_TIMER", "*/15 * * * * *")

    @app.timer_trigger(schedule=schedule, arg_name="timer", run_on_startup=False)
    def keep_alive(timer: func.TimerRequest) -> None:
        logging.info("Keep-alive timer fired (schedule=%s)", schedule)

    return keep_alive


if _settings_bool("KEEPALIVE_ENABLE", False):
    _register_keepalive_timer()
    logging.info("Keep-alive timer registered")


def _error(msg, status):
    return func.HttpResponse(
        json.dumps({"error": msg}),
        status_code=status,
        mimetype="application/json",
    )
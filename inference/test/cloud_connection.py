import io
import sys
from pathlib import Path

import joblib

# Allow imports from repo root
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from shared.data_loading import load_pkl_from_uri
from shared.settings import model_artifact_uris, model_paths

_model = None
_feat_cols = None
_le = None


def load_model_once(uri_model=None, uri_feat=None, uri_le=None):
    """Load model + feature_cols + label_encoder (cached). Prefers local paths."""
    global _model, _feat_cols, _le

    if _model is not None:
        return _model, _feat_cols, _le

    paths = model_paths()
    if paths["model"].is_file():
        _model = joblib.load(paths["model"])
        _feat_cols = joblib.load(paths["features"])
        _le = joblib.load(paths["label_encoder"])
        return _model, _feat_cols, _le

    uris = model_artifact_uris()
    uri_model = uri_model or uris["model"]
    uri_feat = uri_feat or uris["features"]
    uri_le = uri_le or uris["label_encoder"]

    if not all([uri_model, uri_feat, uri_le]):
        raise FileNotFoundError(
            "Model artifacts missing. Copy files to inference/model/ or set "
            "MODEL_URI, FEAT_URI, LE_URI in .env"
        )

    _model = load_pkl_from_uri(uri_model)
    _feat_cols = load_pkl_from_uri(uri_feat)
    _le = load_pkl_from_uri(uri_le)
    return _model, _feat_cols, _le


def load_from_blob_uri(uri: str):
    return load_pkl_from_uri(uri)

#!/usr/bin/env python3
"""Upload local artifacts to Azurite container (for testing blob-based code paths)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# Force Azurite before importing settings
import os

os.environ["USE_AZURITE"] = "true"
os.environ.setdefault("AZURE_CONTAINER_NAME", "localdata")

from shared.settings import REPO_ROOT, blob_container_name, create_blob_service_client

UPLOADS = [
    ("data/f12.pkl", "local/f12.pkl"),
    ("inference/model/model_f12_v3.pkl", "local/model_f12_v3.pkl"),
    ("inference/model/feature_cols_v3.pkl", "local/feature_cols_v3.pkl"),
    ("inference/model/label_encoder_v3.pkl", "local/label_encoder_v3.pkl"),
]


def main() -> None:
    client = create_blob_service_client()
    container = client.get_container_client(blob_container_name())
    try:
        container.create_container()
    except Exception:
        pass

    for local_rel, blob_path in UPLOADS:
        local = REPO_ROOT / local_rel
        if not local.is_file():
            print(f"SKIP (missing): {local}")
            continue
        blob = container.get_blob_client(blob_path)
        with open(local, "rb") as f:
            blob.upload_blob(f, overwrite=True)
        print(f"OK  {local_rel} -> {blob_path}")


if __name__ == "__main__":
    main()

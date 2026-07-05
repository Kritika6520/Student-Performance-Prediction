"""
Model Loading Utility
--------------------------
Purpose: load the Joblib model bundle from disk exactly once, and hand
back the same in-memory object on every subsequent call.

WHY THIS MATTERS (a common beginner mistake):
    Loading a model file from disk is relatively slow (it involves
    deserializing a trained Random Forest with 200 trees, an encoder,
    and a scaler). If we called joblib.load() inside the /predict route
    itself, we'd be re-reading and re-deserializing that file from disk
    on EVERY single request -- unnecessarily slow, and wasteful.

    Instead, we load it once when the Flask app starts, keep it in
    memory, and every request reuses that same object. This is a
    standard production pattern: expensive setup happens at startup,
    not per-request.
"""

import os
from functools import lru_cache

import joblib


class ModelBundleNotFoundError(Exception):
    """Raised when the trained model file doesn't exist on disk."""


@lru_cache(maxsize=1)
def load_model_bundle(model_path: str) -> dict:
    """
    Load the trained model bundle (model + encoders + scaler + metadata)
    saved by Phase 6's Joblib step.

    @lru_cache(maxsize=1) replaces a hand-rolled module-level global
    variable for caching: functools' cache is thread-safe, has no
    "global" keyword to reason about, and makes the caching behavior
    visible directly in the function signature rather than hidden in
    the function body. Since this function is only ever called with
    one real argument value (MODEL_PATH from app/config.py), a cache
    size of 1 is all that's needed -- the first call actually reads
    the file; every subsequent call with the same path returns
    instantly from cache.
    """
    if not os.path.exists(model_path):
        raise ModelBundleNotFoundError(
            f"No trained model found at '{model_path}'. "
            "Run the training pipeline (Phase 5/6) before starting the app."
        )

    return joblib.load(model_path)

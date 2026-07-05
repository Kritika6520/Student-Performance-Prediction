"""
Flask Application Configuration
-----------------------------------
Separate from src/utils/config.py (which holds ML pipeline constants).
This file holds constants specific to the WEB layer -- where the model
file lives from Flask's perspective, and Flask's own runtime settings.

Why keep this separate from the ML config?
    The Flask app should only need to know "where is the saved model
    file" -- it has no business knowing about RANDOM_STATE, TEST_SIZE,
    or which columns were used for training. That knowledge already got
    baked into the saved model bundle in Phase 6. Keeping web config and
    ML config separate reflects the same separation-of-concerns
    principle we've followed since Phase 0: the app SERVES a model, it
    doesn't need to know how that model was built.
"""

import os

# Absolute path to the project root, computed relative to this file's
# location. Using an absolute path (rather than a relative one) means
# the app loads the model correctly regardless of which directory the
# `flask run` / `python wsgi.py` command was executed from.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "student_performance_model.joblib")

# --- Flask runtime settings ---
#
# SECURITY: DEBUG must default to False. Flask's debug mode exposes an
# interactive Python debugger directly in the browser on any unhandled
# exception -- if that ever reaches a public deployment, it is
# effectively remote code execution, not a minor inconvenience. Reading
# this from an environment variable (rather than hardcoding True) means
# local development can still opt in explicitly, while every other
# environment -- including a misconfigured production deploy -- fails
# safe rather than fails open.
DEBUG = os.environ.get("FLASK_DEBUG", "False").lower() == "true"

HOST = "0.0.0.0"

# Render (and most PaaS platforms) assign the port dynamically via the
# PORT environment variable and route external traffic to whatever
# port that variable specifies -- a hardcoded port here would cause
# health checks to fail against the actual assigned port. Defaulting
# to 5000 preserves the familiar local-dev experience when PORT isn't set.
PORT = int(os.environ.get("PORT", 5000))

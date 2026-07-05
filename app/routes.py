"""
API Routes
--------------
Defines the web-facing endpoints. Kept deliberately thin: routes only
handle HTTP concerns (parsing the request, choosing a status code,
formatting the response) -- all real logic (validation, preprocessing,
prediction) is delegated to app/utils/, which we already wrote and
tested independently. This separation means we could swap Flask for
another framework later without rewriting any actual business logic.
"""

from flask import Blueprint, request, jsonify, render_template, current_app

from app.config import MODEL_PATH
from app.utils.model_loader import load_model_bundle, ModelBundleNotFoundError
from app.utils.validators import validate_student_input
from app.utils.preprocessing import transform_raw_input

# A Blueprint lets us define routes in a separate file from the app
# factory (app/__init__.py) and register them there -- useful now, and
# essential later if the app grows to need multiple route groups
# (e.g. a separate /api/v1 versioned blueprint).
main_bp = Blueprint("main", __name__)


@main_bp.route("/", methods=["GET"])
def index():
    """
    Home page. Currently a placeholder -- the real interactive form
    (HTML/CSS/JS) is built in Phase 8. For now this just confirms the
    server is running and documents the API.
    """
    return render_template("index.html")


@main_bp.route("/predict", methods=["POST"])
def predict():
    """
    Prediction endpoint.

    Expects a JSON body containing every raw student attribute (see
    app/utils/validators.py's REQUIRED_FIELDS for the full list).

    Returns:
        200: {"predicted_grade": <float>, "model_used": <str>}
        400: {"error": "...", "details": [...]}   -- bad/missing input
        500: {"error": "..."}                       -- unexpected server-side failure

    HTTP status codes matter here, not just the response body: a
    frontend (or another developer's client code) can and should
    branch on status code alone (4xx = "fix your request",
    5xx = "something broke on our end") without needing to parse the
    message text to know which situation occurred.
    """
    # --- Parse JSON body ---
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    # --- Validate input ---
    validation_errors = validate_student_input(data)
    if validation_errors:
        return jsonify({
            "error": "Invalid input",
            "details": validation_errors,
        }), 400

    # --- Load model (cached after first call) ---
    try:
        model_bundle = load_model_bundle(MODEL_PATH)
    except ModelBundleNotFoundError as exc:
        # This is a SERVER configuration problem (no trained model on
        # disk), not something the user's request caused -- hence 500,
        # not 400.
        return jsonify({"error": str(exc)}), 500

    # --- Preprocess input into model-ready features ---
    try:
        features_df = transform_raw_input(data, model_bundle)
    except ValueError as exc:
        # Defensive: validators.py should already have caught bad
        # categories, but if something slips through, report it as a
        # client error (400), not a server crash (500).
        return jsonify({"error": str(exc)}), 400

    # --- Run prediction ---
    try:
        prediction = model_bundle["model"].predict(features_df)[0]
    except Exception as exc:
        # A genuinely unexpected failure inside sklearn itself. We log
        # this server-side (with full detail, for debugging) and
        # return a generic message to the client -- never leak raw
        # exception details or stack traces in a production-style API.
        current_app.logger.error("Prediction failed: %s", exc, exc_info=True)
        return jsonify({"error": "Prediction failed due to an internal error"}), 500

    # Clip the prediction to the valid grade range (0-20). A model can
    # technically output a value slightly outside this range (e.g.
    # 20.4 or -0.3) since regression isn't constrained to the target's
    # original bounds -- we correct that here rather than exposing a
    # nonsensical grade to the user.
    predicted_grade = float(max(0, min(20, prediction)))

    return jsonify({
        "predicted_grade": round(predicted_grade, 2),
        "model_used": model_bundle["model_name"],
    }), 200

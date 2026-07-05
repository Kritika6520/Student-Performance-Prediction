"""
Flask Application Factory
--------------------------------
Uses the "app factory" pattern: create_app() builds and returns a
configured Flask instance, rather than creating a global `app` object
directly in this file.

WHY THE FACTORY PATTERN, SPECIFICALLY:
    - Testing: a test suite can call create_app() to spin up a fresh
      app instance per test, without any shared global state leaking
      between tests.
    - Configuration flexibility: different environments (development,
      testing, production) can each get a differently-configured app
      from the same function.
    - This is the pattern used in Flask's own official documentation
      for any app beyond a single-file toy example -- worth knowing by
      name for interviews.
"""

import logging
from flask import Flask, jsonify


def create_app() -> Flask:
    """Build and return a fully configured Flask application instance."""
    app = Flask(__name__)

    # --- Logging setup ---
    # Server-side errors get logged with full detail for debugging,
    # while the client (see routes.py) only ever receives a safe,
    # generic error message. This split -- detailed logs internally,
    # minimal detail externally -- is standard practice: you don't want
    # to hand a client raw stack traces (which can leak internal file
    # paths or logic), but you absolutely need that detail yourself.
    logging.basicConfig(level=logging.INFO)

    # --- Register routes ---
    from app.routes import main_bp
    app.register_blueprint(main_bp)

    # --- Global error handlers ---
    # These catch errors Flask itself raises (e.g. hitting an undefined
    # URL) BEFORE they ever reach our route functions, ensuring the API
    # always responds with consistent JSON, even for errors our own
    # route code never explicitly handles.
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({"error": "The requested endpoint does not exist"}), 404

    @app.errorhandler(405)
    def method_not_allowed(error):
        return jsonify({"error": "This HTTP method is not allowed for this endpoint"}), 405

    @app.errorhandler(500)
    def internal_server_error(error):
        app.logger.error("Unhandled server error: %s", error)
        return jsonify({"error": "An unexpected server error occurred"}), 500

    return app

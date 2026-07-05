"""
WSGI Entry Point
--------------------
Local development: python wsgi.py
Production (Render/gunicorn): gunicorn wsgi:app

WHY THIS FILE IS NAMED wsgi.py, NOT app.py:
    This project also has an `app/` PACKAGE (a directory with
    __init__.py) holding the Flask factory, routes, and utilities.
    Python cannot cleanly resolve a top-level module import of "app"
    when both app.py (a file) and app/ (a package) exist in the same
    directory -- gunicorn's `import app` in that setup resolves to the
    package, not this script, silently hiding the actual Flask
    instance. Naming this file wsgi.py (a very standard convention for
    a WSGI entry point) avoids that collision entirely: gunicorn now
    imports a module unambiguously named "wsgi" and finds `app` as an
    attribute inside it.

This file's only job is to create the app (via the factory in
app/__init__.py) and expose it as `app` for a WSGI server to find. It
intentionally contains no business logic -- anyone opening this repo
should be able to look at this one short file and immediately know how
to run the project, locally or in production.
"""

from app import create_app
from app.config import DEBUG, HOST, PORT

app = create_app()

if __name__ == "__main__":
    app.run(debug=DEBUG, host=HOST, port=PORT)

"""Application factory."""
import logging
import os

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from . import recommend, web
from .settings import load_settings
from .validation import ValidationError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The only files served from disk. Everything else in the project stays private.
LANGUAGE_CODES = ("hi", "mr", "kn", "te", "ta", "ml", "gu", "pa", "bn", "or", "as")
PUBLIC_FILES = {"/": "index.html", "/i18n.js": "i18n.js", "/favicon.png": "favicon.png",
                **{"/i18n/{}.js".format(code): "i18n/{}.js".format(code)
                   for code in LANGUAGE_CODES}}
log = logging.getLogger(__name__)


def create_app(overrides=None):
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    app = Flask(__name__, static_folder=None)
    app.config.update(load_settings(overrides))
    hops = int(os.environ.get("TRUSTED_PROXY_HOPS", "0"))
    if hops:
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=hops, x_proto=hops, x_host=hops)

    app.extensions["rate_limiter"] = web.RateLimiter()
    if app.config["DATABASE_URL"]:
        engine = create_engine(app.config["DATABASE_URL"], pool_pre_ping=True,
                               pool_size=5, max_overflow=5,
                               # Timestamps are always returned in UTC.
                               connect_args={"options": "-c timezone=utc"})
        app.extensions["db_engine"] = engine
        app.extensions["db_sessions"] = sessionmaker(engine)

    if app.config["CORS_ORIGINS"]:
        CORS(app, resources={r"/api/*": {"origins": app.config["CORS_ORIGINS"]}},
             supports_credentials=True,
             allow_headers=["Content-Type", "X-CSRF-Token"])

    recommend.get_pipeline()   # fail at start-up, not on the first request

    from .api import v1
    app.register_blueprint(v1)
    if app.config["LEGACY_API_ENABLED"]:
        from .legacy import legacy
        app.register_blueprint(legacy)

    for path, filename in PUBLIC_FILES.items():
        app.add_url_rule(path, "file:" + filename,
                         lambda name=filename: send_from_directory(ROOT, name))

    @app.get("/healthz")
    def healthz():
        database = False
        if "db_engine" in app.extensions:
            try:
                with app.extensions["db_engine"].connect() as connection:
                    connection.execute(text("SELECT 1 FROM users LIMIT 1"))
                database = True
            except Exception:
                log.exception("Database health check failed")
        ok = database or not app.config["PRODUCTION"]
        return jsonify({"status": "ok" if ok else "unavailable", "model": True,
                        "database": database}), 200 if ok else 503

    @app.errorhandler(web.APIError)
    def api_error(error):
        return jsonify(error.body()), error.status

    @app.errorhandler(ValidationError)
    def validation_error(error):
        return api_error(web.APIError(422, "validation_error",
                                      "Check the highlighted fields.", error.fields))

    @app.errorhandler(HTTPException)
    def http_error(error):
        code = {404: "not_found", 415: "unsupported_media_type"}.get(error.code, "bad_request")
        return api_error(web.APIError(error.code, code, error.name))

    @app.errorhandler(Exception)
    def unexpected(error):
        log.exception("Unhandled error on %s %s", request.method, request.path)
        return api_error(web.APIError(500, "internal_error", "Something went wrong."))

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        if request.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    return app

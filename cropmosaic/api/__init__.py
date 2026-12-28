from flask import Blueprint

v1 = Blueprint("v1", __name__, url_prefix="/api/v1")

from . import auth, farms, runs  # noqa: E402,F401  (register routes)

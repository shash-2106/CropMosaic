"""Shared request plumbing: errors, database sessions, login, CSRF, rate limits."""
import hashlib
import hmac
import secrets
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import timedelta
from functools import wraps

from flask import current_app, g, request
from sqlalchemy import delete, select

from . import models

SESSION_COOKIE = "cm_session"


class APIError(Exception):
    def __init__(self, status, code, message, fields=None):
        super().__init__(message)
        self.status, self.code, self.message, self.fields = status, code, message, fields

    def body(self):
        error = {"code": self.code, "message": self.message}
        if self.fields:
            error["fields"] = self.fields
        return {"error": error}


def not_found():
    return APIError(404, "not_found", "No such record.")


@contextmanager
def db():
    """A session that commits on success and rolls back on any error."""
    factory = current_app.extensions.get("db_sessions")
    if factory is None:
        raise APIError(503, "unavailable", "The database is not configured.")
    with factory() as session, session.begin():
        yield session


def json_body():
    if not request.is_json:
        raise APIError(415, "unsupported_media_type", "Send JSON with Content-Type "
                       "application/json.")
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise APIError(400, "bad_request", "The body must be a JSON object.")
    return body


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def start_session(session, user_id):
    """Create a login session. Returns (cookie token, csrf token)."""
    token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    session.execute(delete(models.AuthSession).where(
        models.AuthSession.user_id == user_id,
        models.AuthSession.expires_at < models.now()))
    session.add(models.AuthSession(
        token_hash=token_hash(token), user_id=user_id, csrf_token=csrf,
        expires_at=models.now() + timedelta(days=current_app.config["SESSION_DAYS"])))
    return token, csrf


def set_cookie(response, token):
    response.set_cookie(
        SESSION_COOKIE, token, httponly=True,
        secure=current_app.config["COOKIE_SECURE"],
        samesite=current_app.config["COOKIE_SAMESITE"],
        max_age=current_app.config["SESSION_DAYS"] * 86400, path="/")


def login_required(view):
    """Sets g.user_id, g.csrf_token. Enforces CSRF on state-changing methods."""
    @wraps(view)
    def wrapper(*args, **kwargs):
        token = request.cookies.get(SESSION_COOKIE)
        if not token:
            raise APIError(401, "not_authenticated", "Log in first.")
        with db() as session:
            row = session.execute(select(models.AuthSession).where(
                models.AuthSession.token_hash == token_hash(token),
                models.AuthSession.expires_at > models.now())).scalar_one_or_none()
            if row is None:
                raise APIError(401, "not_authenticated", "Log in again.")
            g.user_id, g.csrf_token, g.token_hash = row.user_id, row.csrf_token, row.token_hash
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            sent = request.headers.get("X-CSRF-Token", "")
            if not hmac.compare_digest(sent.encode(), g.csrf_token.encode()):
                raise APIError(403, "csrf_failed", "Missing or wrong X-CSRF-Token.")
        return view(*args, **kwargs)
    return wrapper


class RateLimiter:
    """Sliding window per client address. Counts are per server process."""

    def __init__(self):
        self.hits = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key, limit, seconds):
        cutoff = time.monotonic() - seconds
        with self.lock:
            if len(self.hits) > 10000:
                self.hits.clear()
            window = self.hits[key]
            while window and window[0] < cutoff:
                window.popleft()
            if len(window) >= limit:
                return False
            window.append(cutoff + seconds)
            return True


def rate_limit(bucket, limit, seconds=60):
    def decorate(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            if current_app.config["RATE_LIMIT_ENABLED"]:
                limiter = current_app.extensions["rate_limiter"]
                if not limiter.allow((bucket, request.remote_addr), limit, seconds):
                    raise APIError(429, "rate_limited", "Too many requests. Wait a minute.")
            return view(*args, **kwargs)
        return wrapper
    return decorate

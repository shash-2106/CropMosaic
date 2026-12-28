import re

from flask import g, jsonify
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from werkzeug.security import check_password_hash, generate_password_hash

from .. import models, web
from ..validation import ValidationError, obj, text
from . import v1

EMAIL = re.compile(r"^[^@\s\x00]+@[^@\s\x00]+\.[^@\s\x00]+$")
MIN_PASSWORD, MAX_PASSWORD = 10, 128
# Checked when the email is unknown, so both failures take the same time.
_DUMMY_HASH = generate_password_hash("not a real password")


def _user(row):
    return {"id": str(row.id), "email": row.email, "name": row.name,
            "created_at": row.created_at.isoformat()}


def _signed_in(user, token, csrf, status):
    response = jsonify({"user": user, "csrf_token": csrf})
    web.set_cookie(response, token)
    return response, status


def _credentials(body, registering):
    errors = {}
    body = obj(body, "body", errors,
               ("email", "password", "name") if registering else ("email", "password"))
    email = text(body.get("email"), "email", errors, maximum=254).lower()
    if email and not EMAIL.match(email):
        errors["email"] = "Enter a valid email address."
    password = body.get("password")
    minimum = MIN_PASSWORD if registering else 1
    if not isinstance(password, str) or not minimum <= len(password) <= MAX_PASSWORD:
        errors["password"] = "Use {} to {} characters.".format(minimum, MAX_PASSWORD)
    name = text(body.get("name"), "name", errors) if registering else None
    if errors:
        raise ValidationError(errors)
    return email, password, name


@v1.post("/auth/register")
@web.rate_limit("register", 10)
def register():
    email, password, name = _credentials(web.json_body(), registering=True)
    taken = web.APIError(409, "email_taken", "An account with this email already exists.")
    try:
        with web.db() as session:
            user = models.User(email=email, name=name,
                               password_hash=generate_password_hash(password))
            session.add(user)
            session.flush()
            token, csrf = web.start_session(session, user.id)
            data = _user(user)
    except IntegrityError:
        raise taken
    return _signed_in(data, token, csrf, 201)


@v1.post("/auth/login")
@web.rate_limit("login", 10)
def login():
    email, password, _ = _credentials(web.json_body(), registering=False)
    with web.db() as session:
        user = session.execute(
            select(models.User).where(models.User.email == email)).scalar_one_or_none()
        stored = user.password_hash if user else _DUMMY_HASH
        if not check_password_hash(stored, password) or user is None:
            raise web.APIError(401, "invalid_credentials", "Wrong email or password.")
        token, csrf = web.start_session(session, user.id)
        data = _user(user)
    return _signed_in(data, token, csrf, 200)


@v1.post("/auth/logout")
@web.login_required
def logout():
    with web.db() as session:
        session.execute(delete(models.AuthSession).where(
            models.AuthSession.token_hash == g.token_hash))
    response = jsonify({"ok": True})
    response.delete_cookie(web.SESSION_COOKIE, path="/")
    return response


@v1.get("/auth/me")
@web.login_required
def me():
    with web.db() as session:
        data = _user(session.get(models.User, g.user_id))
    return jsonify({"user": data, "csrf_token": g.csrf_token})

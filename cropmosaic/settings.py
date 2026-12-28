"""Configuration from environment variables only. See docs/DEPLOYMENT.md."""
import os


def _flag(name, default):
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in ("1", "true", "yes", "on")


def normalize_database_url(url):
    """Hosting providers hand out postgres:// URLs; SQLAlchemy wants a driver."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def load_settings(overrides=None):
    production = os.environ.get("APP_ENV", "development") == "production"
    settings = {
        "PRODUCTION": production,
        "DATABASE_URL": normalize_database_url(os.environ.get("DATABASE_URL", "")),
        "COOKIE_SECURE": _flag("COOKIE_SECURE", production),
        "COOKIE_SAMESITE": os.environ.get("COOKIE_SAMESITE", "Lax"),
        "CORS_ORIGINS": [
            origin.strip() for origin in os.environ.get("CORS_ORIGINS", "").split(",")
            if origin.strip()
        ],
        "SESSION_DAYS": int(os.environ.get("SESSION_DAYS", "7")),
        "LEGACY_API_ENABLED": _flag("LEGACY_API_ENABLED", True),
        "RATE_LIMIT_ENABLED": _flag("RATE_LIMIT_ENABLED", True),
        "MAX_CONTENT_LENGTH": 64 * 1024,
    }
    settings.update(overrides or {})
    if settings["PRODUCTION"] and not settings["DATABASE_URL"]:
        raise RuntimeError("DATABASE_URL is required when APP_ENV=production.")
    if "*" in settings["CORS_ORIGINS"]:
        raise RuntimeError("CORS_ORIGINS must list exact origins, not '*'.")
    return settings

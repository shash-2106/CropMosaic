# Deployment

One Flask service and one PostgreSQL 14+ database.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | none | Required in production. `postgresql://…` is accepted |
| `APP_ENV` | `development` | `production` turns on secure cookies and a strict health check |
| `COOKIE_SECURE` | on in production | Turn off only for plain-HTTP local use |
| `COOKIE_SAMESITE` | `Lax` | Use `None` (with HTTPS) if the frontend is on another site |
| `CORS_ORIGINS` | empty | Comma-separated exact origins. Empty means same origin only |
| `SESSION_DAYS` | `7` | Login lifetime |
| `LEGACY_API_ENABLED` | `true` | **Set `false` on a public deployment** once the new frontend is live: these routes need no login |
| `RATE_LIMIT_ENABLED` | `true` | Per process and per client address |
| `TRUSTED_PROXY_HOPS` | `0` | Set to the number of reverse proxies, or every user shares one rate limit |
| `WEB_CONCURRENCY`, `PORT` | `2`, `8000` | gunicorn |
| `ECONOMICS_FILE` | `config/economics.json` | Replacement price and cost table |

No signing secret is needed: sessions are random tokens stored hashed in the database.

## Docker

```bash
cp .env.example .env    # then set POSTGRES_PASSWORD
docker compose up --build
```

The container runs `alembic upgrade head` before starting. Check `http://localhost:8000/healthz`.

## Without Docker

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.lock
export DATABASE_URL=postgresql://localhost:5432/cropmosaic
.venv/bin/alembic upgrade head
.venv/bin/python app.py                 # development, http://127.0.0.1:8000
.venv/bin/gunicorn app:app              # production server
```

`requirements.lock` was frozen on macOS with Python 3.12.

## Hosting

Terminate HTTPS in front of the app. Serve the frontend from the same origin if you can: cookies and CSRF then need no extra settings. Give the service at least 1 GB of memory.

## Migrations

```bash
.venv/bin/alembic upgrade head                          # apply
.venv/bin/alembic revision --autogenerate -m "message"  # after editing models.py
.venv/bin/alembic downgrade -1                          # undo one
```

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

The API tests are **skipped** unless `TEST_DATABASE_URL` points to a disposable database. They wipe it.

```bash
TEST_DATABASE_URL=postgresql://localhost:5432/cropmosaic_test .venv/bin/python -m unittest discover -s tests
```

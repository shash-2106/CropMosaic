"""Entry point. Development: python app.py. Production: gunicorn app:app."""
from cropmosaic import create_app

app = create_app()

if __name__ == "__main__":
    # Local only, debugger off. Deployment uses gunicorn (see Dockerfile).
    app.run(host="127.0.0.1", port=8000, debug=False)

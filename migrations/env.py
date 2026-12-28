"""Alembic environment. The database comes from DATABASE_URL only."""
import os

from alembic import context
from sqlalchemy import create_engine

from cropmosaic.models import Base
from cropmosaic.settings import normalize_database_url

url = normalize_database_url(os.environ["DATABASE_URL"])
engine = create_engine(url)
with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
engine.dispose()

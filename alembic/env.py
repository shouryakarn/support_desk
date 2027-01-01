"""SupportDesk AI - Alembic migration environment.

The database URL comes from DATABASE_URL in .env (app/config.py), never from alembic.ini,
so no credentials are stored in the repository. Tests pass their own URL through
config.attributes["database_url"] to migrate an isolated test database.
"""

from logging.config import fileConfig

from alembic import context

from app import config as app_config
from app.database import Base, make_engine
import app.models  # noqa: F401  (registers the tables on Base.metadata)

# 1. Alembic's own configuration (alembic.ini) and logging
config = context.config
if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name)

# 2. The models Alembic compares against when generating a migration (--autogenerate)
target_metadata = Base.metadata


def database_url():
    """3. Use a URL given by the tests, otherwise DATABASE_URL from .env."""
    return config.attributes.get("database_url") or app_config.require_database_url()


def run_migrations_offline():
    """4. 'alembic upgrade head --sql': print the SQL instead of running it."""
    context.configure(url=database_url(), target_metadata=target_metadata, literal_binds=True,
                      dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    """5. Normal mode: connect to the database and apply the migrations."""
    engine = make_engine(database_url())
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata,
                          render_as_batch=connection.dialect.name == "sqlite")
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

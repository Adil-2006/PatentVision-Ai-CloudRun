from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, inspect, pool, text

from app import models  # noqa: F401  (registers tables on Base.metadata)
from app.core.config import get_settings
from app.core.database import Base, normalize_url

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _url() -> str:
    # An explicit sqlalchemy.url (e.g. set by tests) wins over the environment setting.
    return normalize_url(config.get_main_option("sqlalchemy.url") or get_settings().database_url)


def run_migrations_offline() -> None:
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


def _infer_unstamped_revision(connection) -> str | None:
    """Detect tables created outside Alembic (e.g. Base.metadata.create_all) and return matching revision."""
    insp = inspect(connection)
    tables = set(insp.get_table_names())
    if "users" not in tables:
        return None
    if "alembic_version" in tables:
        row = connection.execute(text("SELECT version_num FROM alembic_version LIMIT 1")).fetchone()
        if row is not None:
            return None

    image_cols = {c["name"] for c in insp.get_columns("images")} if "images" in tables else set()
    ai_cols = {c["name"] for c in insp.get_columns("ai_results")} if "ai_results" in tables else set()
    if (
        "document_metadata" in tables
        and "project_documents" in tables
        and {"approval_status", "is_active"}.issubset(image_cols)
        and {"quality_status", "quality_warnings"}.issubset(ai_cols)
    ):
        return "0003"
    if "drawing_svg_path" in ai_cols:
        return "0002"
    return "0001"


def run_migrations_online() -> None:
    engine = create_engine(_url(), poolclass=pool.NullPool)
    try:
        with engine.begin() as connection:
            rev = _infer_unstamped_revision(connection)
            if rev is not None:
                connection.execute(
                    text(
                        "CREATE TABLE IF NOT EXISTS alembic_version ("
                        "version_num VARCHAR(32) NOT NULL, "
                        "CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num)"
                        ")"
                    )
                )
                connection.execute(
                    text("INSERT INTO alembic_version (version_num) VALUES (:rev)"),
                    {"rev": rev},
                )

        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

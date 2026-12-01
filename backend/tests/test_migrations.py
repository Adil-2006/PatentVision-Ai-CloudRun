from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from app.core.database import Base

BACKEND = Path(__file__).resolve().parents[1]


def _config(db_url: str) -> Config:
    cfg = Config(str(BACKEND / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


def test_migration_matches_models_and_downgrades(tmp_path):
    url = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    command.upgrade(_config(url), "head")

    insp = inspect(create_engine(url))
    tables = set(insp.get_table_names()) - {"alembic_version"}
    assert tables == set(Base.metadata.tables)
    for name, table in Base.metadata.tables.items():
        assert {c["name"] for c in insp.get_columns(name)} == {c.name for c in table.columns}, name
        fk_targets = {fk["referred_table"] for fk in insp.get_foreign_keys(name)}
        assert fk_targets == {fk.column.table.name for c in table.columns for fk in c.foreign_keys}, name

    command.downgrade(_config(url), "base")
    assert set(inspect(create_engine(url)).get_table_names()) - {"alembic_version"} == set()


def test_upgrade_succeeds_when_tables_pre_created_without_alembic_version(tmp_path):
    url = f"sqlite:///{(tmp_path / 'precreated.db').as_posix()}"
    engine = create_engine(url)
    Base.metadata.create_all(engine)
    engine.dispose()

    # Should detect pre-existing schema and stamp rather than failing with "table users already exists".
    command.upgrade(_config(url), "head")

    engine = create_engine(url)
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT version_num FROM alembic_version")).fetchall()
    engine.dispose()
    assert rows == [("0003",)]


def test_upgrade_succeeds_with_empty_alembic_version_table(tmp_path):
    url = f"sqlite:///{(tmp_path / 'empty_ver.db').as_posix()}"
    engine = create_engine(url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL PRIMARY KEY)"))
    engine.dispose()

    command.upgrade(_config(url), "head")

    engine = create_engine(url)
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT version_num FROM alembic_version")).fetchall()
    engine.dispose()
    assert rows == [("0003",)]


def test_upgrade_from_unstamped_0001_applies_remaining_migrations(tmp_path):
    url = f"sqlite:///{(tmp_path / 'v1.db').as_posix()}"
    cfg = _config(url)
    command.upgrade(cfg, "0001")

    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE alembic_version"))
    engine.dispose()

    command.upgrade(cfg, "head")

    engine = create_engine(url)
    insp = inspect(engine)
    assert set(insp.get_table_names()) - {"alembic_version"} == set(Base.metadata.tables)
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT version_num FROM alembic_version")).fetchall()
    engine.dispose()
    assert rows == [("0003",)]

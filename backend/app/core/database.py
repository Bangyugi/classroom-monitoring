from __future__ import annotations

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker
from backend.app.core.config import DATABASE_URL

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def migrate_legacy_schema(db_engine) -> None:
    with db_engine.begin() as conn:
        insp = inspect(conn)
        tables = set(insp.get_table_names())

        if "seats" in tables:
            conn.execute(text("DROP TABLE seats"))

        if "classrooms" in tables:
            c_cols = {c["name"] for c in insp.get_columns("classrooms")}
            if "grid_rows" in c_cols:
                conn.execute(text("ALTER TABLE classrooms DROP COLUMN grid_rows"))
            if "grid_cols" in c_cols:
                conn.execute(text("ALTER TABLE classrooms DROP COLUMN grid_cols"))

        if "violation_logs" in tables:
            v_cols = {c["name"] for c in insp.get_columns("violation_logs")}
            if "seat_label" in v_cols and "subject_label" not in v_cols:
                conn.execute(text("ALTER TABLE violation_logs RENAME COLUMN seat_label TO subject_label"))
            if "seat_id" in v_cols:
                conn.execute(text("ALTER TABLE violation_logs DROP COLUMN seat_id"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

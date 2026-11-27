from sqlalchemy import create_engine, inspect, text
from sqlalchemy.pool import StaticPool
from backend.app.core.database import migrate_legacy_schema


def _create_legacy_schema(eng) -> None:
    with eng.begin() as conn:
        conn.execute(text("""
            CREATE TABLE classrooms (
                id INTEGER PRIMARY KEY,
                name VARCHAR(100) NOT NULL,
                camera_source VARCHAR(255) NOT NULL,
                camera_profile VARCHAR(20) NOT NULL,
                grid_rows INTEGER NOT NULL DEFAULT 2,
                grid_cols INTEGER NOT NULL DEFAULT 3,
                frame_skip INTEGER NOT NULL DEFAULT 3,
                suspicious_hold_sec FLOAT NOT NULL DEFAULT 3.0,
                phone_conf_thres FLOAT NOT NULL DEFAULT 0.55,
                created_at DATETIME
            )
        """))
        conn.execute(text("""
            CREATE TABLE seats (
                id INTEGER PRIMARY KEY,
                classroom_id INTEGER NOT NULL,
                label VARCHAR(50) NOT NULL,
                row_idx INTEGER NOT NULL,
                col_idx INTEGER NOT NULL,
                polygon_norm JSON NOT NULL
            )
        """))
        conn.execute(text("""
            CREATE TABLE violation_logs (
                id INTEGER PRIMARY KEY,
                classroom_id INTEGER NOT NULL,
                seat_id INTEGER NOT NULL,
                seat_label VARCHAR(50) NOT NULL,
                track_id INTEGER,
                level VARCHAR(20) NOT NULL,
                confidence FLOAT,
                snapshot_url VARCHAR(255),
                created_at DATETIME
            )
        """))


def test_migrate_legacy_schema_upgrades_tables_and_preserves_logs(tmp_path):
    db_file = tmp_path / "legacy.db"
    eng = create_engine(f"sqlite:///{db_file}")
    _create_legacy_schema(eng)

    with eng.begin() as conn:
        conn.execute(text(
            "INSERT INTO classrooms (id, name, camera_source, camera_profile, grid_rows, grid_cols) "
            "VALUES (1, 'Phòng A1', '0', 'FRONT_VIEW', 1, 1)"
        ))
        conn.execute(text(
            "INSERT INTO seats (id, classroom_id, label, row_idx, col_idx, polygon_norm) "
            "VALUES (1, 1, 'Dãy 1 - Bàn 1', 0, 0, '[]')"
        ))
        conn.execute(text(
            "INSERT INTO violation_logs (id, classroom_id, seat_id, seat_label, track_id, level, confidence) "
            "VALUES (10, 1, 1, 'Dãy 1 - Bàn 1', 14, 'VIOLATION', 0.85)"
        ))

    # Run twice to verify idempotency
    migrate_legacy_schema(eng)
    migrate_legacy_schema(eng)

    insp = inspect(eng)
    assert "seats" not in insp.get_table_names()

    classroom_cols = {c["name"] for c in insp.get_columns("classrooms")}
    assert "grid_rows" not in classroom_cols
    assert "grid_cols" not in classroom_cols

    v_cols = {c["name"] for c in insp.get_columns("violation_logs")}
    assert "seat_id" not in v_cols
    assert "seat_label" not in v_cols
    assert "subject_label" in v_cols

    with eng.connect() as conn:
        row = conn.execute(text("SELECT subject_label, track_id, level FROM violation_logs WHERE id = 10")).fetchone()
        assert row == ("Dãy 1 - Bàn 1", 14, "VIOLATION")

    eng.dispose()


def test_migrate_legacy_schema_static_pool_no_deadlock():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    _create_legacy_schema(eng)

    migrate_legacy_schema(eng)
    migrate_legacy_schema(eng)

    insp = inspect(eng)
    assert "seats" not in insp.get_table_names()
    assert {"grid_rows", "grid_cols"}.isdisjoint({c["name"] for c in insp.get_columns("classrooms")})
    v_cols = {c["name"] for c in insp.get_columns("violation_logs")}
    assert "seat_id" not in v_cols
    assert "seat_label" not in v_cols
    assert "subject_label" in v_cols

    eng.dispose()

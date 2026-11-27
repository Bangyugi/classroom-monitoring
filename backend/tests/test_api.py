import os
os.environ["DATABASE_URL"] = "sqlite:///./storage/test_classroom.db"

from fastapi.testclient import TestClient
from backend.app.main import app


def test_default_classrooms_seeded_without_seats_and_seat_endpoints_removed():
    with TestClient(app) as client:
        res = client.get("/api/classrooms")
        assert res.status_code == 200
        rooms = res.json()
        assert len(rooms) >= 2
        room = rooms[0]
        assert "seats" not in room
        assert "grid_rows" not in room
        assert "grid_cols" not in room

        put_res = client.put(f"/api/classrooms/{room['id']}/seats", json={"seats": []})
        assert put_res.status_code == 404

        snap_res = client.get(f"/api/classrooms/{room['id']}/snapshot")
        assert snap_res.status_code == 404


def test_monitoring_status_returns_tracks_and_summary():
    with TestClient(app) as client:
        res = client.get("/api/monitoring/status")
        assert res.status_code == 200
        body = res.json()
        assert "tracks" in body
        assert "summary" in body
        assert "seat_states" not in body
        assert body["summary"] == {"total": 0, "normal": 0, "suspicious": 0, "violation": 0}


def test_websocket_initial_state_contains_tracks_and_summary():
    with TestClient(app) as client:
        rooms = client.get("/api/classrooms").json()
        room_id = rooms[0]["id"]
        with client.websocket_connect(f"/ws/classrooms/{room_id}") as ws:
            msg = ws.receive_json()
            assert msg["event"] == "INITIAL_STATE"
            assert msg["classroom_id"] == room_id
            assert isinstance(msg["tracks"], list)
            assert msg["summary"] == {"total": 0, "normal": 0, "suspicious": 0, "violation": 0}


def test_delete_single_and_all_violations():
    from backend.app.core.config import SNAPSHOTS_DIR
    from backend.app.core.database import SessionLocal
    from backend.app.models.entities import ViolationLog

    snap1 = SNAPSHOTS_DIR / "test_snap_1.jpg"
    snap2 = SNAPSHOTS_DIR / "test_snap_2.jpg"
    snap1.write_bytes(b"fake_jpg_1")
    snap2.write_bytes(b"fake_jpg_2")

    with SessionLocal() as db:
        v1 = ViolationLog(
            classroom_id=1,
            track_id=14,
            subject_label="Học sinh #14",
            level="SUSPICIOUS",
            confidence=0.65,
            snapshot_url="/storage/snapshots/test_snap_1.jpg",
        )
        v2 = ViolationLog(
            classroom_id=1,
            track_id=14,
            subject_label="Học sinh #14",
            level="VIOLATION",
            confidence=0.88,
            snapshot_url="/storage/snapshots/test_snap_2.jpg",
        )
        db.add_all([v1, v2])
        db.commit()
        v1_id, v2_id = v1.id, v2.id

    with TestClient(app) as client:
        del_one = client.delete(f"/api/violations/{v1_id}")
        assert del_one.status_code == 200
        assert not snap1.exists()

        remaining = client.get("/api/violations?classroom_id=1").json()
        assert any(r["id"] == v2_id and r["subject_label"] == "Học sinh #14" for r in remaining)
        assert not any(r["id"] == v1_id for r in remaining)

        del_all = client.delete("/api/violations?classroom_id=1")
        assert del_all.status_code == 200
        assert del_all.json()["deleted"] >= 1
        assert not snap2.exists()
        assert client.get("/api/violations?classroom_id=1").json() == []

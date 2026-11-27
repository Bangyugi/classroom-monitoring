# Direct Person-Tracking Pipeline (No Seat Zones) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove manual seat-zone calibration, desk polygon mapping, and the `seats` model/API completely, replacing them with STBD-08-style direct per-person tracking (`Track ID`) across the AI Cascade pipeline, WebSocket/REST APIs, database schema, and React dashboard.

**Architecture:** `CascadeEngine` tracks every detected person directly by ByteTrack `track_id` (`TrackStatus`: `NORMAL` / `SUSPICIOUS` / `VIOLATION`) without polygon filtering, while preserving single-person webcam assist via an explicit `single_person_assist` flag. `overlay.py` renders only per-person bounding boxes, upper-body pose skeletons, neck axis, `ID:{id} {s:.1f}s` labels, and phone boxes. The backend broadcasts a snapshot of active tracks (`TRACKS_UPDATED` with `tracks` + `summary`) so the React dashboard renders live summary counters and severity-sorted Track ID cards without state drift.

**Tech Stack:** Python 3.14, FastAPI, SQLAlchemy (PostgreSQL 16 / SQLite fallback), Ultralytics YOLOv8n-pose + YOLOv8n, OpenCV, pytest, React 18, TypeScript, Tailwind CSS, Vite.

## Global Constraints

- Design spec: `docs/superpowers/specs/2026-11-27-person-tracking-no-seat-zones-design.md`.
- Keep the existing phone-detection Cascade AI pipeline (Level 0 pose+tracking → Level 1 posture + Time-Window → Level 2 Smart ROI Crop YOLOv8n).
- Completely remove `Seat` model, `seat_mapper.py`, `CalibrationModal.tsx`, `grid_rows`/`grid_cols`, `PUT /api/classrooms/{id}/seats`, and `GET /api/classrooms/{id}/snapshot`.
- Standard subject label format in logs, API, and UI cards: `f"Học sinh #{track_id}"`; video overlay label format: `f"ID:{track_id} {suspect_seconds:.1f}s"`.
- Existing SQLite and PostgreSQL databases with legacy `seats`, `grid_rows`, `grid_cols`, `seat_id`, `seat_label` must upgrade automatically on startup via `migrate_legacy_schema(engine)` without crashing or losing existing violation records.
- Verification commands: `pytest -v` (all backend tests pass) and `npm run build` inside `frontend/` (TypeScript + Vite build succeeds cleanly).

---

### Task 1: Core AI Types, Pose Geometry & Remove `seat_mapper.py`

**Files:**
- Modify: `backend/app/ai/types.py`
- Modify: `backend/app/ai/pose_analyzer.py`
- Modify: `backend/app/ai/phone_detector.py`
- Delete: `backend/app/ai/seat_mapper.py`
- Delete: `backend/tests/test_seat_mapper.py`
- Modify: `backend/tests/test_pose_analyzer.py`
- Modify: `backend/tests/test_phone_detector.py`

**Interfaces:**
- Consumes: none (foundational AI module)
- Produces:
  - `backend.app.ai.types.TrackStatus` (`NORMAL`, `SUSPICIOUS`, `VIOLATION`)
  - `backend.app.ai.types.TrackRuntimeState` (no `seat_id`; `status: TrackStatus = TrackStatus.NORMAL`)
  - `backend.app.ai.pose_analyzer.KP_CONF_MIN: float = 0.30`
  - `backend.app.ai.pose_analyzer.shoulder_metrics(person: PersonDetection) -> tuple[tuple[float, float], float, bool]`
  - `backend.app.ai.pose_analyzer.PoseTimeTracker.update_track(self, person: PersonDetection, dt: float, visual_phone_detected: bool = False) -> TrackRuntimeState`
  - `backend.app.ai.phone_detector.update_level2_verification(state: TrackRuntimeState, detections: list[PhoneDetectionBox], conf_thres: float = 0.60, required_hits: int = 2) -> TrackRuntimeState`

- [ ] **Step 1: Update `test_pose_analyzer.py` and `test_phone_detector.py` for `TrackStatus`, `shoulder_metrics`, and removal of `seat_id`**

Update `backend/tests/test_pose_analyzer.py`:
- Change import from `SeatStatus` to `TrackStatus` and import `shoulder_metrics` from `backend.app.ai.pose_analyzer`.
- Remove `seat_id=...` arguments from `tracker.update_track(...)` calls.
- Add `test_shoulder_metrics_returns_midpoint_and_width` covering both visible shoulders and fallback to bbox width.

```python
import numpy as np
from backend.app.ai.types import CameraProfile, PersonDetection, TrackStatus
from backend.app.ai.pose_analyzer import evaluate_posture, PoseTimeTracker, shoulder_metrics
```

Append test to `backend/tests/test_pose_analyzer.py`:

```python
def test_shoulder_metrics_returns_midpoint_and_width():
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[5] = (400, 300, 0.9)
    kpts[6] = (500, 300, 0.9)
    person = PersonDetection(track_id=1, bbox_xyxy=(350, 200, 550, 500), keypoints_xyc=kpts)

    (mx, my), sh_w, has_sh = shoulder_metrics(person)
    assert has_sh is True
    assert abs(mx - 450.0) < 1e-4
    assert abs(my - 300.0) < 1e-4
    assert abs(sh_w - 100.0) < 1e-4

    kpts_missing = np.zeros((17, 3), dtype=np.float32)
    person_no_sh = PersonDetection(track_id=2, bbox_xyxy=(100, 100, 300, 400), keypoints_xyc=kpts_missing)
    (mx2, my2), sh_w2, has_sh2 = shoulder_metrics(person_no_sh)
    assert has_sh2 is False
    assert abs(mx2 - 200.0) < 1e-4
    assert abs(sh_w2 - 70.0) < 1e-4
```

Update `backend/tests/test_phone_detector.py`:
- Replace `SeatStatus` with `TrackStatus` everywhere.
- Remove `seat_id=3` from all `TrackRuntimeState(...)` instantiations.

- [ ] **Step 2: Run updated tests to verify they fail**

Run: `pytest backend/tests/test_pose_analyzer.py backend/tests/test_phone_detector.py -v`
Expected: FAIL with `ImportError: cannot import name 'TrackStatus'` / `cannot import name 'shoulder_metrics'`.

- [ ] **Step 3: Update `types.py`, `pose_analyzer.py`, `phone_detector.py` and delete `seat_mapper.py` + `test_seat_mapper.py`**

Replace `backend/app/ai/types.py` with:

```python
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import numpy as np


class CameraProfile(str, Enum):
    FRONT_VIEW = "FRONT_VIEW"
    REAR_VIEW = "REAR_VIEW"


class TrackStatus(str, Enum):
    NORMAL = "NORMAL"
    SUSPICIOUS = "SUSPICIOUS"
    VIOLATION = "VIOLATION"


@dataclass
class PersonDetection:
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    keypoints_xyc: np.ndarray  # shape (17, 3): x, y, conf


@dataclass
class PhoneDetectionBox:
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float


@dataclass
class TrackRuntimeState:
    track_id: int
    suspect_seconds: float = 0.0
    phone_hits: int = 0
    is_posture_suspect: bool = False
    status: TrackStatus = TrackStatus.NORMAL
    last_confidence: float | None = None
    last_phone_box: tuple[float, float, float, float] | None = None
    last_roi_box: tuple[int, int, int, int] | None = None
    last_snapshot_ts: float = 0.0
    head_ratio: float = 0.0
    absent_seconds: float = 0.0
```

Update `backend/app/ai/pose_analyzer.py`:
- Define `KP_CONF_MIN = 0.30` and `shoulder_metrics(person: PersonDetection)` directly at the top (removing the import from `seat_mapper`).
- Replace `SeatStatus` with `TrackStatus`.
- Change `PoseTimeTracker.update_track` signature to `(self, person: PersonDetection, dt: float, visual_phone_detected: bool = False) -> TrackRuntimeState` and remove `state.seat_id = seat_id`.

```python
KP_CONF_MIN = 0.30
ARM_KP_CONF = 0.22


def shoulder_metrics(person: PersonDetection) -> tuple[tuple[float, float], float, bool]:
    x1, y1, x2, y2 = person.bbox_xyxy
    bbox_w = max(1.0, float(x2 - x1))
    bbox_h = max(1.0, float(y2 - y1))
    kpts = person.keypoints_xyc

    l_sh, r_sh = kpts[5], kpts[6]
    if l_sh[2] >= KP_CONF_MIN and r_sh[2] >= KP_CONF_MIN:
        mid_x = float((l_sh[0] + r_sh[0]) * 0.5)
        mid_y = float((l_sh[1] + r_sh[1]) * 0.5)
        dist = math.hypot(float(l_sh[0] - r_sh[0]), float(l_sh[1] - r_sh[1]))
        sh_w = max(dist, 0.35 * bbox_w)
        return (mid_x, mid_y), sh_w, True

    return (float((x1 + x2) * 0.5), float(y1 + 0.30 * bbox_h)), 0.35 * bbox_w, False
```

Update `backend/app/ai/phone_detector.py`:
- Replace `SeatStatus` with `TrackStatus`.
- Import `ARM_KP_CONF, shoulder_metrics` from `backend.app.ai.pose_analyzer` (removing `seat_mapper` import).

Delete `backend/app/ai/seat_mapper.py` and `backend/tests/test_seat_mapper.py`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest backend/tests/test_pose_analyzer.py backend/tests/test_phone_detector.py -v`
Expected: PASS (all tests in both files pass).

- [ ] **Step 5: Commit**

```powershell
git add -A backend/app/ai/types.py backend/app/ai/pose_analyzer.py backend/app/ai/phone_detector.py backend/app/ai/seat_mapper.py backend/tests/test_pose_analyzer.py backend/tests/test_phone_detector.py backend/tests/test_seat_mapper.py
git commit -m "refactor(ai): replace SeatStatus with TrackStatus and remove seat_mapper"
```

---

### Task 2: Person-Centric `CascadeEngine` & STBD-08 `overlay.py`

**Files:**
- Modify: `backend/app/ai/cascade_engine.py`
- Modify: `backend/app/ai/overlay.py`
- Modify: `backend/tests/test_cascade_engine.py`

**Interfaces:**
- Consumes:
  - `TrackStatus`, `CameraProfile`, `PersonDetection`, `PhoneDetectionBox`, `TrackRuntimeState` from `backend.app.ai.types`
  - `KP_CONF_MIN`, `ARM_KP_CONF`, `shoulder_metrics`, `PoseTimeTracker`, `evaluate_posture` from `backend.app.ai.pose_analyzer`
  - `compute_smart_roi_crop`, `update_level2_verification` from `backend.app.ai.phone_detector`
- Produces:
  - `backend.app.ai.cascade_engine.format_subject_label(track_id: int) -> str`
  - `backend.app.ai.cascade_engine.TrackStateEvent`
  - `backend.app.ai.cascade_engine.summarize_tracks(tracks: list[dict]) -> dict[str, int]`
  - `backend.app.ai.cascade_engine.CascadeEngine(profile, hold_seconds, phone_conf_thres, single_person_assist=False, phone_detect_fn=None)`
  - `CascadeEngine.update_config(profile=None, hold_seconds=None, phone_conf_thres=None, single_person_assist=None)`
  - `CascadeEngine.process_detections(frame, persons, dt) -> list[TrackStateEvent]`
  - `CascadeEngine.get_active_tracks(max_absent_sec: float = 2.0) -> list[dict]`
  - `backend.app.ai.overlay.render_annotated_frame(frame, tracks, persons) -> np.ndarray`

- [ ] **Step 1: Rewrite `backend/tests/test_cascade_engine.py` for person-centric tracking & STBD-08 overlay**

Write tests covering:
1. `test_cascade_only_calls_phone_detector_after_level1_triggers` — multi-person mode (`single_person_assist=False`), verifies no seat polygons needed, Level 2 called only after `hold_seconds`, requires 2 hits for `VIOLATION`, emits `TrackStateEvent` with `subject_label == "Học sinh #7"`.
2. `test_cascade_single_person_assist_visual_phone_detection` — Webcam mode (`single_person_assist=True`), face-level phone triggers `VIOLATION` with `required_hits=1`.
3. `test_cascade_phone_visible_low_while_looking_straight_is_not_suspect` — phone below shoulder while looking straight stays `NORMAL`.
4. `test_cascade_recovery_from_violation_goes_directly_to_normal` — recovery emits non-escalation `TrackStateEvent` directly to `NORMAL`.
5. `test_get_active_tracks_sorts_by_severity_and_respects_grace_period` — `VIOLATION` before `SUSPICIOUS` before `NORMAL`, `summarize_tracks` counts accurately, absent tracks stay visible within `2.0s` grace period and disappear after `> 2.0s`.
6. `test_render_annotated_frame_without_seats_runs_cleanly` — calls `render_annotated_frame(frame, engine.pose_tracker.tracks, [person])` and verifies output shape matches input frame and pixels were drawn (bounding box/skeleton).

```python
import numpy as np
from backend.app.ai.types import (
    CameraProfile,
    PersonDetection,
    PhoneDetectionBox,
    TrackStatus,
)
from backend.app.ai.cascade_engine import CascadeEngine, summarize_tracks
from backend.app.ai.overlay import render_annotated_frame


def make_suspect_person(track_id: int = 7) -> PersonDetection:
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = (300, 280, 0.9)
    kpts[5] = (250, 300, 0.9)
    kpts[6] = (350, 300, 0.9)
    kpts[9] = (285, 360, 0.9)
    kpts[10] = (315, 360, 0.9)
    return PersonDetection(track_id=track_id, bbox_xyxy=(220, 200, 380, 480), keypoints_xyc=kpts)


def make_normal_person(track_id: int = 2) -> PersonDetection:
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = (500, 220, 0.95)
    kpts[5] = (450, 300, 0.95)
    kpts[6] = (550, 300, 0.95)
    return PersonDetection(track_id=track_id, bbox_xyxy=(420, 180, 580, 480), keypoints_xyc=kpts)


def test_cascade_only_calls_phone_detector_after_level1_triggers():
    phone_calls = []

    def fake_phone_detector(frame, roi_xyxy, conf_thres):
        phone_calls.append(roi_xyxy)
        return [PhoneDetectionBox(bbox_xyxy=(290, 350, 320, 380), confidence=0.82)]

    engine = CascadeEngine(
        profile=CameraProfile.FRONT_VIEW,
        hold_seconds=3.0,
        phone_conf_thres=0.60,
        single_person_assist=False,
        phone_detect_fn=fake_phone_detector,
    )
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    person = make_suspect_person(track_id=7)

    engine.process_detections(frame, [person], dt=1.5)
    assert len(phone_calls) == 0
    assert engine.track_statuses[7] == TrackStatus.NORMAL

    events2 = engine.process_detections(frame, [person], dt=1.7)
    assert len(phone_calls) == 1
    assert engine.track_statuses[7] == TrackStatus.SUSPICIOUS
    assert any(ev.status == TrackStatus.SUSPICIOUS and ev.track_id == 7 and ev.is_escalation for ev in events2)

    events3 = engine.process_detections(frame, [person], dt=0.8)
    assert len(phone_calls) == 2
    assert engine.track_statuses[7] == TrackStatus.VIOLATION
    assert any(
        ev.status == TrackStatus.VIOLATION
        and ev.track_id == 7
        and ev.subject_label == "Học sinh #7"
        and ev.is_escalation
        for ev in events3
    )


def test_cascade_single_person_assist_visual_phone_detection():
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = (500, 220, 0.95)
    kpts[5] = (450, 300, 0.95)
    kpts[6] = (550, 300, 0.95)
    upright_person = PersonDetection(track_id=9, bbox_xyxy=(400, 150, 600, 480), keypoints_xyc=kpts)

    def fake_phone_detector(frame, roi_xyxy, conf_thres):
        return [PhoneDetectionBox(bbox_xyxy=(420, 230, 470, 300), confidence=0.58)]

    engine = CascadeEngine(
        profile=CameraProfile.FRONT_VIEW,
        hold_seconds=2.0,
        phone_conf_thres=0.35,
        single_person_assist=True,
        phone_detect_fn=fake_phone_detector,
    )
    frame = np.zeros((600, 800, 3), dtype=np.uint8)

    engine.process_detections(frame, [upright_person], dt=1.2)
    assert engine.pose_tracker.tracks[9].suspect_seconds >= 1.2
    assert engine.pose_tracker.tracks[9].last_phone_box is not None

    events = engine.process_detections(frame, [upright_person], dt=1.0)
    assert engine.track_statuses[9] == TrackStatus.VIOLATION
    assert any(ev.status == TrackStatus.VIOLATION and ev.track_id == 9 for ev in events)


def test_cascade_phone_visible_low_while_looking_straight_is_not_suspect():
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = (248.9, 183.5, 0.99)
    kpts[1] = (267.9, 163.2, 0.98)
    kpts[2] = (231.2, 160.3, 0.99)
    kpts[3] = (289.6, 165.8, 0.87)
    kpts[4] = (206.0, 161.0, 0.87)
    kpts[5] = (328.2, 263.5, 0.86)
    kpts[6] = (169.1, 254.1, 0.97)
    straight_person = PersonDetection(track_id=1, bbox_xyxy=(80.0, 55.0, 360.0, 328.0), keypoints_xyc=kpts)

    def fake_low_phone_detector(frame, roi_xyxy, conf_thres):
        return [PhoneDetectionBox(bbox_xyxy=(10.0, 245.0, 80.0, 325.0), confidence=0.42)]

    engine = CascadeEngine(
        profile=CameraProfile.FRONT_VIEW,
        hold_seconds=2.0,
        phone_conf_thres=0.35,
        single_person_assist=True,
        phone_detect_fn=fake_low_phone_detector,
    )
    frame = np.zeros((330, 425, 3), dtype=np.uint8)

    engine.process_detections(frame, [straight_person], dt=1.5)
    engine.process_detections(frame, [straight_person], dt=1.5)
    assert engine.pose_tracker.tracks[1].suspect_seconds == 0.0
    assert engine.track_statuses[1] == TrackStatus.NORMAL


def test_cascade_recovery_from_violation_goes_directly_to_normal():
    phone_visible = True

    def fake_phone_detector(frame, roi_xyxy, conf_thres):
        if phone_visible:
            return [PhoneDetectionBox(bbox_xyxy=(280, 340, 330, 390), confidence=0.85)]
        return []

    engine = CascadeEngine(
        profile=CameraProfile.FRONT_VIEW,
        hold_seconds=2.0,
        phone_conf_thres=0.35,
        single_person_assist=True,
        phone_detect_fn=fake_phone_detector,
    )
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    suspect_p = make_suspect_person(track_id=65)

    engine.process_detections(frame, [suspect_p], dt=2.2)
    assert engine.track_statuses[65] == TrackStatus.VIOLATION

    phone_visible = False
    normal_p = make_normal_person(track_id=65)
    recovery_events = engine.process_detections(frame, [normal_p], dt=0.2)
    assert engine.track_statuses[65] == TrackStatus.NORMAL
    assert len(recovery_events) == 1
    assert recovery_events[0].status == TrackStatus.NORMAL
    assert recovery_events[0].is_escalation is False


def test_get_active_tracks_sorts_by_severity_and_respects_grace_period():
    def fake_phone_detector(frame, roi_xyxy, conf_thres):
        return [PhoneDetectionBox(bbox_xyxy=(290, 350, 320, 380), confidence=0.80)]

    engine = CascadeEngine(
        profile=CameraProfile.FRONT_VIEW,
        hold_seconds=1.0,
        phone_conf_thres=0.50,
        single_person_assist=False,
        phone_detect_fn=fake_phone_detector,
    )
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    p_normal = make_normal_person(track_id=1)
    p_viol = make_suspect_person(track_id=5)

    engine.process_detections(frame, [p_normal, p_viol], dt=1.2)
    engine.process_detections(frame, [p_normal, p_viol], dt=0.5)

    active = engine.get_active_tracks(max_absent_sec=2.0)
    assert [t["track_id"] for t in active] == [5, 1]
    assert active[0]["status"] == "VIOLATION"
    assert active[0]["subject_label"] == "Học sinh #5"
    assert summarize_tracks(active) == {"total": 2, "normal": 1, "suspicious": 0, "violation": 1}

    # Track 5 temporarily missing for 1.0s -> still kept within grace period
    engine.process_detections(frame, [p_normal], dt=1.0)
    assert len(engine.get_active_tracks(max_absent_sec=2.0)) == 2

    # Track 5 missing for another 1.5s (total 2.5s > 2.0s) -> hidden from active list
    engine.process_detections(frame, [p_normal], dt=1.5)
    active_after = engine.get_active_tracks(max_absent_sec=2.0)
    assert [t["track_id"] for t in active_after] == [1]


def test_render_annotated_frame_without_seats_runs_cleanly():
    engine = CascadeEngine(profile=CameraProfile.FRONT_VIEW, hold_seconds=2.0)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    person = make_suspect_person(track_id=3)
    engine.process_detections(frame, [person], dt=0.5)

    rendered = render_annotated_frame(frame, engine.pose_tracker.tracks, [person])
    assert rendered.shape == frame.shape
    assert int(rendered.sum()) > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest backend/tests/test_cascade_engine.py -v`
Expected: FAIL (signature mismatch / missing `summarize_tracks`).

- [ ] **Step 3: Implement updated `backend/app/ai/cascade_engine.py` and `backend/app/ai/overlay.py`**

Replace `backend/app/ai/cascade_engine.py` with:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np

from backend.app.ai.types import (
    CameraProfile,
    PersonDetection,
    PhoneDetectionBox,
    TrackRuntimeState,
    TrackStatus,
)
from backend.app.ai.pose_analyzer import PoseTimeTracker, evaluate_posture, shoulder_metrics
from backend.app.ai.phone_detector import compute_smart_roi_crop, update_level2_verification

STATUS_PRIORITY = {
    TrackStatus.NORMAL: 1,
    TrackStatus.SUSPICIOUS: 2,
    TrackStatus.VIOLATION: 3,
}


def format_subject_label(track_id: int) -> str:
    return f"Học sinh #{track_id}"


def summarize_tracks(tracks: list[dict]) -> dict[str, int]:
    normal = sum(1 for t in tracks if t["status"] == TrackStatus.NORMAL.value)
    suspicious = sum(1 for t in tracks if t["status"] == TrackStatus.SUSPICIOUS.value)
    violation = sum(1 for t in tracks if t["status"] == TrackStatus.VIOLATION.value)
    return {
        "total": len(tracks),
        "normal": normal,
        "suspicious": suspicious,
        "violation": violation,
    }


@dataclass
class TrackStateEvent:
    track_id: int
    subject_label: str
    status: TrackStatus
    suspect_seconds: float
    confidence: float | None
    phone_box: tuple[float, float, float, float] | None
    is_escalation: bool = False


def compute_expanded_person_roi(
    person: PersonDetection, frame_w: int, frame_h: int, scale: float = 1.3
) -> tuple[int, int, int, int]:
    bx1, by1, bx2, by2 = person.bbox_xyxy
    cx = (bx1 + bx2) * 0.5
    cy = (by1 + by2) * 0.5
    w = max(180.0, (bx2 - bx1) * scale)
    h = max(180.0, (by2 - by1) * scale)
    x1 = int(max(0, cx - w * 0.5))
    y1 = int(max(0, cy - h * 0.5))
    x2 = int(min(frame_w, cx + w * 0.5))
    y2 = int(min(frame_h, cy + h * 0.5))
    return x1, y1, x2, y2


class CascadeEngine:
    def __init__(
        self,
        profile: CameraProfile = CameraProfile.FRONT_VIEW,
        hold_seconds: float = 3.0,
        phone_conf_thres: float = 0.60,
        single_person_assist: bool = False,
        phone_detect_fn: Callable[[np.ndarray, tuple[int, int, int, int], float], list[PhoneDetectionBox]] | None = None,
    ):
        self.profile = profile
        self.hold_seconds = hold_seconds
        self.phone_conf_thres = phone_conf_thres
        self.single_person_assist = single_person_assist
        self.phone_detect_fn = phone_detect_fn
        self.pose_tracker = PoseTimeTracker(profile=profile, hold_seconds=hold_seconds)
        self.track_statuses: dict[int, TrackStatus] = {}

    def update_config(
        self,
        profile: CameraProfile | None = None,
        hold_seconds: float | None = None,
        phone_conf_thres: float | None = None,
        single_person_assist: bool | None = None,
    ) -> None:
        if profile is not None:
            self.profile = profile
            self.pose_tracker.profile = profile
        if hold_seconds is not None:
            self.hold_seconds = hold_seconds
            self.pose_tracker.hold_seconds = hold_seconds
        if phone_conf_thres is not None:
            self.phone_conf_thres = phone_conf_thres
        if single_person_assist is not None:
            self.single_person_assist = single_person_assist

    def get_active_tracks(self, max_absent_sec: float = 2.0) -> list[dict]:
        active_states = [
            st
            for st in self.pose_tracker.tracks.values()
            if st.absent_seconds <= max_absent_sec
        ]
        active_states.sort(
            key=lambda st: (
                -STATUS_PRIORITY[st.status],
                -st.suspect_seconds,
                st.track_id,
            )
        )
        return [
            {
                "track_id": st.track_id,
                "subject_label": format_subject_label(st.track_id),
                "status": st.status.value,
                "suspect_seconds": round(st.suspect_seconds, 1),
                "confidence": round(st.last_confidence, 3) if st.last_confidence is not None else None,
            }
            for st in active_states
        ]

    def process_detections(
        self, frame: np.ndarray, persons: list[PersonDetection], dt: float
    ) -> list[TrackStateEvent]:
        h, w = frame.shape[:2]
        active_ids = {p.track_id for p in persons}

        primary_track_id: int | None = None
        if self.single_person_assist and persons:
            primary_track_id = max(
                persons,
                key=lambda p: (p.bbox_xyxy[2] - p.bbox_xyxy[0]) * (p.bbox_xyxy[3] - p.bbox_xyxy[1]),
            ).track_id

        events: list[TrackStateEvent] = []

        for person in persons:
            roi = compute_smart_roi_crop(person, self.profile, w, h)
            pre_phone_boxes: list[PhoneDetectionBox] | None = None
            visual_phone_hit = False

            is_posture_suspect, _ = evaluate_posture(person, self.profile)
            kpts = person.keypoints_xyc
            both_wrists_occluded = (kpts[9][2] < 0.22) and (kpts[10][2] < 0.22)

            if (
                self.single_person_assist
                and person.track_id == primary_track_id
                and self.phone_detect_fn is not None
                and (is_posture_suspect or both_wrists_occluded)
            ):
                pre_phone_boxes = self.phone_detect_fn(frame, roi, self.phone_conf_thres)
                valid_pre = [d for d in (pre_phone_boxes or []) if d.confidence >= self.phone_conf_thres]
                if valid_pre:
                    (_, sh_y), sh_w, has_sh = shoulder_metrics(person)
                    best_pre = max(valid_pre, key=lambda d: d.confidence)
                    phone_cy = (best_pre.bbox_xyxy[1] + best_pre.bbox_xyxy[3]) * 0.5
                    phone_at_face_level = has_sh and (phone_cy <= sh_y + 0.05 * sh_w)
                    if is_posture_suspect or phone_at_face_level:
                        visual_phone_hit = True
                        pre_phone_boxes = valid_pre
                    else:
                        pre_phone_boxes = []

            state = self.pose_tracker.update_track(
                person, dt=dt, visual_phone_detected=visual_phone_hit
            )
            state.last_roi_box = roi

            if visual_phone_hit and pre_phone_boxes:
                best_pre = max(pre_phone_boxes, key=lambda d: d.confidence)
                state.last_confidence = best_pre.confidence
                state.last_phone_box = best_pre.bbox_xyxy

            if state.status in (TrackStatus.SUSPICIOUS, TrackStatus.VIOLATION) and self.phone_detect_fn is not None:
                if pre_phone_boxes is not None:
                    phone_boxes = pre_phone_boxes
                else:
                    phone_boxes = self.phone_detect_fn(frame, roi, self.phone_conf_thres)
                    if not phone_boxes:
                        fb_roi = compute_expanded_person_roi(person, w, h, scale=1.3)
                        if fb_roi != roi:
                            phone_boxes = self.phone_detect_fn(frame, fb_roi, self.phone_conf_thres)
                req_hits = 1 if self.single_person_assist else 2
                update_level2_verification(state, phone_boxes, conf_thres=self.phone_conf_thres, required_hits=req_hits)

            old_status = self.track_statuses.get(person.track_id, TrackStatus.NORMAL)
            new_status = state.status
            if person.track_id not in self.track_statuses:
                self.track_statuses[person.track_id] = new_status
                if new_status != TrackStatus.NORMAL:
                    events.append(
                        TrackStateEvent(
                            track_id=person.track_id,
                            subject_label=format_subject_label(person.track_id),
                            status=new_status,
                            suspect_seconds=round(state.suspect_seconds, 2),
                            confidence=state.last_confidence,
                            phone_box=state.last_phone_box,
                            is_escalation=True,
                        )
                    )
            elif new_status != old_status:
                is_esc = STATUS_PRIORITY[new_status] > STATUS_PRIORITY[old_status]
                self.track_statuses[person.track_id] = new_status
                events.append(
                    TrackStateEvent(
                        track_id=person.track_id,
                        subject_label=format_subject_label(person.track_id),
                        status=new_status,
                        suspect_seconds=round(state.suspect_seconds, 2),
                        confidence=state.last_confidence,
                        phone_box=state.last_phone_box,
                        is_escalation=is_esc,
                    )
                )

        self.pose_tracker.prune_absent_tracks(active_ids, dt=dt, max_absent_sec=30.0)
        for stale_tid in list(self.track_statuses.keys()):
            if stale_tid not in self.pose_tracker.tracks:
                self.track_statuses.pop(stale_tid, None)

        return events
```

Replace `backend/app/ai/overlay.py` with:

```python
from __future__ import annotations

import cv2
import numpy as np
from backend.app.ai.types import PersonDetection, TrackRuntimeState, TrackStatus
from backend.app.ai.pose_analyzer import ARM_KP_CONF, KP_CONF_MIN

STATUS_BGR = {
    TrackStatus.NORMAL: (80, 200, 80),
    TrackStatus.SUSPICIOUS: (0, 190, 255),
    TrackStatus.VIOLATION: (40, 40, 240),
}

SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10)
]


def render_annotated_frame(
    frame: np.ndarray,
    tracks: dict[int, TrackRuntimeState],
    persons: list[PersonDetection],
) -> np.ndarray:
    canvas = frame.copy()

    for person in persons:
        st_obj = tracks.get(person.track_id)
        st = st_obj.status if st_obj else TrackStatus.NORMAL
        color = STATUS_BGR[st]
        x1, y1, x2, y2 = [int(v) for v in person.bbox_xyxy]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        kpts = person.keypoints_xyc
        for i, j in SKELETON_EDGES:
            min_c = KP_CONF_MIN if (i in (5, 6) and j in (5, 6)) else ARM_KP_CONF
            if kpts[i][2] >= min_c and kpts[j][2] >= min_c:
                p1 = (int(kpts[i][0]), int(kpts[i][1]))
                p2 = (int(kpts[j][0]), int(kpts[j][1]))
                cv2.line(canvas, p1, p2, (255, 220, 0), 2)

        if kpts[0][2] >= KP_CONF_MIN and kpts[5][2] >= KP_CONF_MIN and kpts[6][2] >= KP_CONF_MIN:
            sh_mid = (int((kpts[5][0] + kpts[6][0]) * 0.5), int((kpts[5][1] + kpts[6][1]) * 0.5))
            nose_pt = (int(kpts[0][0]), int(kpts[0][1]))
            cv2.line(canvas, sh_mid, nose_pt, (0, 255, 255), 2)

        if st_obj:
            label = f"ID:{person.track_id} {st_obj.suspect_seconds:.1f}s"
            cv2.putText(canvas, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
            if st_obj.last_phone_box:
                px1, py1, px2, py2 = [int(v) for v in st_obj.last_phone_box]
                cv2.rectangle(canvas, (px1, py1), (px2, py2), (0, 0, 255), 3)
                conf_txt = f"PHONE {(st_obj.last_confidence or 0)*100:.0f}%"
                cv2.putText(canvas, conf_txt, (px1, max(15, py1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    return canvas
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest backend/tests/test_cascade_engine.py -v`
Expected: PASS (all 6 tests pass).

- [ ] **Step 5: Commit**

```powershell
git add backend/app/ai/cascade_engine.py backend/app/ai/overlay.py backend/tests/test_cascade_engine.py
git commit -m "feat(ai): track persons directly without seat zones and render STBD-08 overlay"
```

---

### Task 3: Database Models, Safe Legacy Migration & Pydantic Schemas

**Files:**
- Modify: `backend/app/models/entities.py`
- Modify: `backend/app/core/database.py`
- Modify: `backend/app/schemas/payloads.py`
- Create: `backend/tests/test_database_migration.py`

**Interfaces:**
- Consumes: `Base` from `backend.app.core.database`
- Produces:
  - `backend.app.models.entities.Classroom` (no `grid_rows`, `grid_cols`, `seats`)
  - `backend.app.models.entities.ViolationLog` (uses `subject_label`, no `seat_id`, no `seat_label`)
  - `backend.app.core.database.migrate_legacy_schema(db_engine) -> None`
  - `backend.app.schemas.payloads.ClassroomUpdateSchema`, `ClassroomResponseSchema`, `TrackedPersonSchema`, `TrackSummarySchema`, `StartMonitoringSchema`, `ViolationLogSchema`

- [ ] **Step 1: Write failing test `backend/tests/test_database_migration.py`**

Create `backend/tests/test_database_migration.py` that builds a temporary SQLite DB with the old schema (`seats` table, `classrooms.grid_rows`, `classrooms.grid_cols`, `violation_logs.seat_id`, `violation_logs.seat_label`), inserts a legacy classroom + seat + violation row, runs `migrate_legacy_schema(test_engine)` twice (verifying idempotency), and asserts:
- `seats` table is dropped
- `grid_rows` and `grid_cols` are removed from `classrooms`
- `seat_id` is removed from `violation_logs`
- `seat_label` is renamed to `subject_label` and preserves the existing row's value.

```python
from sqlalchemy import create_engine, inspect, text
from backend.app.core.database import migrate_legacy_schema


def test_migrate_legacy_schema_upgrades_tables_and_preserves_logs(tmp_path):
    db_file = tmp_path / "legacy.db"
    eng = create_engine(f"sqlite:///{db_file}")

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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest backend/tests/test_database_migration.py -v`
Expected: FAIL with `ImportError: cannot import name 'migrate_legacy_schema'`.

- [ ] **Step 3: Implement `migrate_legacy_schema`, update `entities.py` and `payloads.py`**

Update `backend/app/core/database.py`:

```python
from __future__ import annotations

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker
from backend.app.core.config import DATABASE_URL

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def migrate_legacy_schema(db_engine) -> None:
    insp = inspect(db_engine)
    tables = set(insp.get_table_names())

    with db_engine.begin() as conn:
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
```

Replace `backend/app/models/entities.py` with:

```python
from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String
from backend.app.core.database import Base


def utc_now():
    return datetime.now(timezone.utc)


class Classroom(Base):
    __tablename__ = "classrooms"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    camera_source = Column(String(255), nullable=False, default="0")
    camera_profile = Column(String(20), nullable=False, default="FRONT_VIEW")
    frame_skip = Column(Integer, nullable=False, default=3)
    suspicious_hold_sec = Column(Float, nullable=False, default=3.0)
    phone_conf_thres = Column(Float, nullable=False, default=0.55)
    created_at = Column(DateTime(timezone=True), default=utc_now)


class ViolationLog(Base):
    __tablename__ = "violation_logs"

    id = Column(Integer, primary_key=True, index=True)
    classroom_id = Column(Integer, ForeignKey("classrooms.id", ondelete="CASCADE"), nullable=False)
    track_id = Column(Integer, nullable=True)
    subject_label = Column(String(50), nullable=False)
    level = Column(String(20), nullable=False)
    confidence = Column(Float, nullable=True)
    snapshot_url = Column(String(255), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now)
```

Replace `backend/app/schemas/payloads.py` with:

```python
from __future__ import annotations

from datetime import datetime
from pydantic import BaseModel


class ClassroomUpdateSchema(BaseModel):
    name: str | None = None
    camera_source: str | None = None
    camera_profile: str | None = None
    frame_skip: int | None = None
    suspicious_hold_sec: float | None = None
    phone_conf_thres: float | None = None


class ClassroomResponseSchema(BaseModel):
    id: int
    name: str
    camera_source: str
    camera_profile: str
    frame_skip: int
    suspicious_hold_sec: float
    phone_conf_thres: float

    model_config = {"from_attributes": True}


class TrackedPersonSchema(BaseModel):
    track_id: int
    subject_label: str
    status: str
    suspect_seconds: float
    confidence: float | None = None


class TrackSummarySchema(BaseModel):
    total: int
    normal: int
    suspicious: int
    violation: int


class StartMonitoringSchema(BaseModel):
    classroom_id: int


class ViolationLogSchema(BaseModel):
    id: int
    classroom_id: int
    track_id: int | None
    subject_label: str
    level: str
    confidence: float | None
    snapshot_url: str | None
    created_at: datetime

    model_config = {"from_attributes": True}
```

- [ ] **Step 4: Run migration test to verify it passes**

Run: `pytest backend/tests/test_database_migration.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add backend/app/models/entities.py backend/app/core/database.py backend/app/schemas/payloads.py backend/tests/test_database_migration.py
git commit -m "refactor(db): remove Seat entity, add subject_label and legacy schema migration"
```

---

### Task 4: AI Worker, REST APIs & WebSocket Sync

**Files:**
- Modify: `backend/app/ai/worker.py`
- Modify: `backend/app/api/classrooms.py`
- Modify: `backend/app/api/monitoring.py`
- Modify: `backend/app/main.py`
- Modify: `backend/tests/test_api.py`

**Interfaces:**
- Consumes:
  - `CascadeEngine`, `summarize_tracks`, `TrackStateEvent` from `backend.app.ai.cascade_engine`
  - `render_annotated_frame` from `backend.app.ai.overlay`
  - `migrate_legacy_schema` from `backend.app.core.database`
  - `Classroom`, `ViolationLog` from `backend.app.models.entities`
  - `ClassroomUpdateSchema`, `ClassroomResponseSchema`, `StartMonitoringSchema`, `ViolationLogSchema` from `backend.app.schemas.payloads`
- Produces:
  - `worker_instance.get_active_tracks_payload(classroom_id: int | None = None) -> tuple[list[dict], dict[str, int]]`
  - `GET /api/classrooms`, `POST /api/classrooms`, `PUT /api/classrooms/{id}` (no `seats`, no `/seats`, no `/snapshot`)
  - `GET /api/monitoring/status` returning `{ running, classroom_id, fps, tracks, summary }`
  - `WS /ws/classrooms/{id}` emitting `INITIAL_STATE` and `TRACKS_UPDATED` with `{ event, classroom_id, tracks, summary, has_new_violation?, timestamp? }`

- [ ] **Step 1: Rewrite `backend/tests/test_api.py` for the seat-free API & WebSocket contract**

```python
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
```

- [ ] **Step 2: Run API tests to verify they fail**

Run: `pytest backend/tests/test_api.py -v`
Expected: FAIL (imports `Seat` in `classrooms.py`, endpoints still exist, `INITIAL_STATE` still uses `seat_states`).

- [ ] **Step 3: Update `worker.py`, `classrooms.py`, `monitoring.py`, and `main.py`**

Replace `backend/app/ai/worker.py` with:

```python
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import threading
import time
import cv2
import numpy as np

from backend.app.core.config import PHONE_WEIGHTS, POSE_WEIGHTS, ROOT_DIR, SNAPSHOTS_DIR
from backend.app.core.database import SessionLocal
from backend.app.models.entities import Classroom, ViolationLog
from backend.app.ai.types import CameraProfile, PersonDetection, TrackStatus
from backend.app.ai.cascade_engine import CascadeEngine, summarize_tracks
from backend.app.ai.phone_detector import YoloPhoneDetector
from backend.app.ai.overlay import render_annotated_frame
from backend.app.api.ws import ws_manager

SNAPSHOT_COOLDOWN_SEC = 10.0
WS_SYNC_INTERVAL_SEC = 0.5


def _natural_frame_sort_key(path: Path) -> tuple[str, int, str]:
    """Sắp xếp ảnh frame video theo đúng thứ tự thời gian (VD: mp4-2 trước mp4-10)."""
    m = re.match(r"^(.*?)_mp4-(\d+)_jpg", path.name)
    if m:
        return (m.group(1), int(m.group(2)), path.name)
    nums = re.findall(r"\d+", path.stem)
    return (path.stem, int(nums[-1]) if nums else 0, path.name)


class MonitoringWorker:
    def __init__(self):
        self.running = False
        self.classroom_id: int | None = None
        self.fps: float = 0.0
        self.latest_jpeg: bytes | None = None
        self.engine: CascadeEngine | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._pose_model = None
        self._phone_detector = YoloPhoneDetector(weights_path=PHONE_WEIGHTS)
        self._last_snapshot_ts: dict[tuple[int, str], float] = {}
        self._last_ws_signature: tuple[tuple[int, str], ...] = ()
        self._last_ws_broadcast_ts: float = 0.0

    def _ensure_pose_model(self):
        if self._pose_model is None:
            from ultralytics import YOLO
            self._pose_model = YOLO(POSE_WEIGHTS)

    def reload_classroom_config(self, classroom_id: int):
        if self.classroom_id != classroom_id or self.engine is None:
            return
        with SessionLocal() as db:
            room = db.query(Classroom).filter(Classroom.id == classroom_id).first()
            if not room:
                return
            with self._lock:
                self.engine.update_config(
                    profile=CameraProfile(room.camera_profile),
                    hold_seconds=room.suspicious_hold_sec,
                    phone_conf_thres=room.phone_conf_thres,
                    single_person_assist=(room.camera_source == "0"),
                )

    def start(self, classroom_id: int):
        self.stop()
        with self._lock:
            self.classroom_id = classroom_id
            self.running = True
            self.fps = 0.0
            self.latest_jpeg = None
            self._last_snapshot_ts.clear()
            self._last_ws_signature = ()
            self._last_ws_broadcast_ts = 0.0
        self._thread = threading.Thread(target=self._run_loop, args=(classroom_id,), daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        with self._lock:
            self.fps = 0.0
            self.latest_jpeg = None
            self.engine = None
            self._last_ws_signature = ()

    def get_active_tracks_payload(
        self, classroom_id: int | None = None
    ) -> tuple[list[dict], dict[str, int]]:
        with self._lock:
            if not self.engine or not self.running:
                return [], summarize_tracks([])
            if classroom_id is not None and self.classroom_id != classroom_id:
                return [], summarize_tracks([])
            tracks = self.engine.get_active_tracks()
            return tracks, summarize_tracks(tracks)

    def _iter_frames(self, camera_source: str):
        src = int(camera_source) if camera_source.isdigit() else camera_source
        if isinstance(src, str) and not src.startswith("rtsp://"):
            p = Path(src) if Path(src).is_absolute() else (ROOT_DIR / src)
            if p.is_dir():
                imgs = sorted(p.glob("*.jpg"), key=_natural_frame_sort_key)
                idx = 0
                while self.running and imgs:
                    frame = cv2.imread(str(imgs[idx % len(imgs)]))
                    idx += 1
                    if frame is not None:
                        for _ in range(3):
                            if not self.running:
                                break
                            yield frame
                            time.sleep(0.15)
                return

        cap = cv2.VideoCapture(src)
        while self.running:
            ok, frame = cap.read()
            if not ok or frame is None:
                if not isinstance(src, int):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.1)
                continue
            yield frame
        cap.release()

    def _extract_persons(self, frame: np.ndarray) -> list[PersonDetection]:
        self._ensure_pose_model()
        results = self._pose_model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
        persons: list[PersonDetection] = []
        if not results or results[0].boxes is None or results[0].keypoints is None:
            return persons

        boxes = results[0].boxes
        kpts_all = results[0].keypoints.data.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else list(range(1, len(boxes) + 1))

        for idx, track_id in enumerate(ids):
            xyxy = tuple(float(v) for v in boxes.xyxy[idx].cpu().numpy().tolist())
            kpts = kpts_all[idx]
            if kpts.shape[1] == 2:
                kpts = np.hstack([kpts, np.ones((kpts.shape[0], 1), dtype=np.float32)])
            persons.append(PersonDetection(track_id=int(track_id), bbox_xyxy=xyxy, keypoints_xyc=kpts))
        return persons

    def _run_loop(self, classroom_id: int):
        with SessionLocal() as db:
            room = db.query(Classroom).filter(Classroom.id == classroom_id).first()
            if not room:
                self.running = False
                return
            camera_source = room.camera_source
            frame_skip = max(1, room.frame_skip)
            with self._lock:
                self.engine = CascadeEngine(
                    profile=CameraProfile(room.camera_profile),
                    hold_seconds=room.suspicious_hold_sec,
                    phone_conf_thres=room.phone_conf_thres,
                    single_person_assist=(camera_source == "0"),
                    phone_detect_fn=self._phone_detector.detect_on_roi,
                )

        frame_idx = 0
        last_proc_ts = time.perf_counter()
        last_frame_ts = time.perf_counter()
        last_persons: list[PersonDetection] = []

        for frame in self._iter_frames(camera_source):
            if not self.running:
                break
            now_frame = time.perf_counter()
            frame_dt = max(0.005, now_frame - last_frame_ts)
            last_frame_ts = now_frame
            inst_fps = 1.0 / frame_dt
            self.fps = round(inst_fps if self.fps == 0.0 else (0.8 * self.fps + 0.2 * inst_fps), 1)

            frame_idx += 1
            if frame_idx % frame_skip == 0:
                now = time.perf_counter()
                dt = min(1.0, max(0.05, now - last_proc_ts))
                last_proc_ts = now

                last_persons = self._extract_persons(frame)
                with self._lock:
                    events = self.engine.process_detections(frame, last_persons, dt=dt)
                    active_tracks = self.engine.get_active_tracks()
                    annotated = render_annotated_frame(
                        frame,
                        self.engine.pose_tracker.tracks,
                        last_persons,
                    )
                self._handle_updates(classroom_id, events, active_tracks, annotated)
            else:
                with self._lock:
                    if self.engine is None:
                        break
                    annotated = render_annotated_frame(
                        frame,
                        self.engine.pose_tracker.tracks,
                        last_persons,
                    )

            ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                self.latest_jpeg = buf.tobytes()

    def _handle_updates(
        self,
        classroom_id: int,
        events,
        active_tracks: list[dict],
        annotated_frame: np.ndarray,
    ):
        now_ts = time.time()
        has_new_violation = False

        if events:
            with SessionLocal() as db:
                for ev in events:
                    if ev.is_escalation and ev.status in (TrackStatus.SUSPICIOUS, TrackStatus.VIOLATION):
                        key = (ev.track_id, ev.status.value)
                        last_ts = self._last_snapshot_ts.get(key, 0.0)
                        if (now_ts - last_ts) >= SNAPSHOT_COOLDOWN_SEC:
                            self._last_snapshot_ts[key] = now_ts
                            ts_int = int(now_ts * 1000)
                            fname = f"room{classroom_id}_track{ev.track_id}_{ts_int}.jpg"
                            cv2.imwrite(str(SNAPSHOTS_DIR / fname), annotated_frame)
                            snapshot_url = f"/storage/snapshots/{fname}"

                            log_row = ViolationLog(
                                classroom_id=classroom_id,
                                track_id=ev.track_id,
                                subject_label=ev.subject_label,
                                level=ev.status.value,
                                confidence=ev.confidence,
                                snapshot_url=snapshot_url,
                            )
                            db.add(log_row)
                            db.commit()
                            has_new_violation = True

        signature = tuple((t["track_id"], t["status"]) for t in active_tracks)
        any_counting = any(t["suspect_seconds"] > 0.0 for t in active_tracks)
        should_broadcast = (
            bool(events)
            or signature != self._last_ws_signature
            or (any_counting and (now_ts - self._last_ws_broadcast_ts) >= WS_SYNC_INTERVAL_SEC)
        )
        if should_broadcast:
            self._last_ws_signature = signature
            self._last_ws_broadcast_ts = now_ts
            ws_manager.broadcast_from_thread(
                classroom_id,
                {
                    "event": "TRACKS_UPDATED",
                    "classroom_id": classroom_id,
                    "tracks": active_tracks,
                    "summary": summarize_tracks(active_tracks),
                    "has_new_violation": has_new_violation,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )


worker_instance = MonitoringWorker()
```

Replace `backend/app/api/classrooms.py` with:

```python
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.models.entities import Classroom
from backend.app.schemas.payloads import (
    ClassroomResponseSchema,
    ClassroomUpdateSchema,
)
from backend.app.ai.worker import worker_instance

router = APIRouter(prefix="/api/classrooms", tags=["classrooms"])


def seed_default_classrooms(db: Session) -> None:
    if db.query(Classroom).count() > 0:
        return

    room1 = Classroom(
        name="Phòng Demo Webcam (FRONT_VIEW)",
        camera_source="0",
        camera_profile="FRONT_VIEW",
        frame_skip=2,
        suspicious_hold_sec=2.0,
        phone_conf_thres=0.35,
    )
    room2 = Classroom(
        name="Phòng A1-310 CCTV (REAR_VIEW)",
        camera_source="datasets/processed/cctv_by_room/val/images",
        camera_profile="REAR_VIEW",
        frame_skip=1,
        suspicious_hold_sec=2.0,
        phone_conf_thres=0.45,
    )
    db.add_all([room1, room2])
    db.commit()


@router.get("", response_model=list[ClassroomResponseSchema])
def list_classrooms(db: Session = Depends(get_db)):
    seed_default_classrooms(db)
    return db.query(Classroom).order_by(Classroom.id).all()


@router.post("", response_model=ClassroomResponseSchema)
def create_classroom(payload: ClassroomUpdateSchema, db: Session = Depends(get_db)):
    room = Classroom(
        name=payload.name or "Phòng học mới",
        camera_source=payload.camera_source or "0",
        camera_profile=payload.camera_profile or "FRONT_VIEW",
        frame_skip=payload.frame_skip or 3,
        suspicious_hold_sec=payload.suspicious_hold_sec or 3.0,
        phone_conf_thres=payload.phone_conf_thres or 0.55,
    )
    db.add(room)
    db.commit()
    db.refresh(room)
    return room


@router.put("/{classroom_id}", response_model=ClassroomResponseSchema)
def update_classroom(
    classroom_id: int, payload: ClassroomUpdateSchema, db: Session = Depends(get_db)
):
    room = db.query(Classroom).filter(Classroom.id == classroom_id).first()
    if not room:
        raise HTTPException(status_code=404, detail="Classroom not found")
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(room, k, v)
    db.commit()
    db.refresh(room)
    worker_instance.reload_classroom_config(classroom_id)
    return room
```

Update `backend/app/api/monitoring.py` `get_monitoring_status`:

```python
@router.get("/monitoring/status")
def get_monitoring_status():
    tracks, summary = worker_instance.get_active_tracks_payload()
    return {
        "running": worker_instance.running,
        "classroom_id": worker_instance.classroom_id,
        "fps": worker_instance.fps,
        "tracks": tracks,
        "summary": summary,
    }
```

Update `backend/app/main.py`:
- Import `migrate_legacy_schema` from `backend.app.core.database` and call `migrate_legacy_schema(engine)` right after `Base.metadata.create_all(bind=engine)` in `lifespan`.
- In `classroom_ws_endpoint`, send `tracks` and `summary` in `INITIAL_STATE`:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    migrate_legacy_schema(engine)
    with SessionLocal() as db:
        classrooms.seed_default_classrooms(db)
    yield
    worker_instance.stop()
```

```python
    tracks, summary = worker_instance.get_active_tracks_payload(classroom_id=classroom_id)
    try:
        await websocket.send_json(
            {
                "event": "INITIAL_STATE",
                "classroom_id": classroom_id,
                "tracks": tracks,
                "summary": summary,
            }
        )
```

- [ ] **Step 4: Run all backend tests to verify they pass**

Run: `pytest -v`
Expected: PASS (all tests across `test_api.py`, `test_cascade_engine.py`, `test_database_migration.py`, `test_phone_detector.py`, `test_pose_analyzer.py`, `test_evaluate_pipeline.py`, `test_repartition_cctv.py` pass).

- [ ] **Step 5: Commit**

```powershell
git add backend/app/ai/worker.py backend/app/api/classrooms.py backend/app/api/monitoring.py backend/app/main.py backend/tests/test_api.py
git commit -m "feat(api,worker): switch monitoring status and websocket sync to active tracks"
```

---

### Task 5: Frontend Dashboard — Remove `CalibrationModal` & Add Live Tracked Students Panel

**Files:**
- Delete: `frontend/src/components/CalibrationModal.tsx`
- Modify: `frontend/src/types/index.ts`
- Modify: `frontend/src/App.tsx`

**Interfaces:**
- Consumes:
  - `GET /api/classrooms` → `Classroom[]` (without `seats`, `grid_rows`, `grid_cols`)
  - `GET /api/monitoring/status` → `{ running, classroom_id, fps, tracks: TrackedPerson[], summary: TrackSummary }`
  - `WS /ws/classrooms/{id}` → `INITIAL_STATE` / `TRACKS_UPDATED` with `{ tracks, summary, has_new_violation? }`
  - `GET /api/violations` → `ViolationLog[]` (with `subject_label`)
- Produces:
  - Production-built bundle in `frontend/dist/` passing TypeScript type checking (`npx tsc --noEmit`) and Vite build (`npm run build`).

- [ ] **Step 1: Delete `frontend/src/components/CalibrationModal.tsx` and update `frontend/src/types/index.ts`**

Remove `frontend/src/components/CalibrationModal.tsx`.

Replace `frontend/src/types/index.ts` with:

```typescript
export type TrackStatus = "NORMAL" | "SUSPICIOUS" | "VIOLATION";

export interface TrackedPerson {
  track_id: number;
  subject_label: string;
  status: TrackStatus;
  suspect_seconds: number;
  confidence: number | null;
}

export interface TrackSummary {
  total: number;
  normal: number;
  suspicious: number;
  violation: number;
}

export interface Classroom {
  id: number;
  name: string;
  camera_source: string;
  camera_profile: "FRONT_VIEW" | "REAR_VIEW";
  frame_skip: number;
  suspicious_hold_sec: number;
  phone_conf_thres: number;
}

export interface ViolationLog {
  id: number;
  classroom_id: number;
  track_id: number | null;
  subject_label: string;
  level: TrackStatus;
  confidence: number | null;
  snapshot_url: string | null;
  created_at: string;
}
```

- [ ] **Step 2: Update `frontend/src/App.tsx`**

Key changes in `frontend/src/App.tsx`:
- Remove `CalibrationModal` import, `showCalib` state, header button `"Hiệu chỉnh Bàn học"`, and modal JSX.
- Replace `seatStates` with `tracks: TrackedPerson[]` and `summary: TrackSummary` (default `{ total: 0, normal: 0, suspicious: 0, violation: 0 }`).
- Handle WebSocket `INITIAL_STATE` and `TRACKS_UPDATED` messages (`setTracks`, `setSummary`, reload violations when `msg.has_new_violation`).
- Sync `tracks` and `summary` from `/api/monitoring/status` when running for the selected room; clear them when stopped or switching rooms.
- Replace "Sơ đồ Chỗ ngồi Thời gian thực" panel with **"Theo dõi Học sinh Thời gian thực"**:
  - 4-card summary strip (`Tổng`, `Bình thường`, `Nghi ngờ`, `Vi phạm`).
  - Scrollable Track ID grid (`grid-cols-2 sm:grid-cols-3 gap-2.5 max-h-64 overflow-y-auto pr-1`) displaying `subject_label`, status badge, `suspect_seconds` + hold progress bar, and phone confidence when `VIOLATION`.
- Render `v.subject_label` in "Nhật ký Cảnh báo & Ảnh Bằng chứng".

```tsx
import React, { useEffect, useState } from "react";
import { Classroom, TrackedPerson, TrackStatus, TrackSummary, ViolationLog } from "./types";

const EMPTY_SUMMARY: TrackSummary = {
  total: 0,
  normal: 0,
  suspicious: 0,
  violation: 0,
};

const STATUS_STYLE: Record<TrackStatus, string> = {
  NORMAL: "bg-emerald-950/70 border-emerald-500/80 text-emerald-100",
  SUSPICIOUS: "bg-amber-950/90 border-amber-400 text-amber-100 shadow-lg shadow-amber-500/20",
  VIOLATION: "bg-rose-950 border-rose-500 text-rose-100 animate-pulse shadow-lg shadow-rose-600/40",
};

const STATUS_LABEL: Record<TrackStatus, string> = {
  NORMAL: "Bình thường",
  SUSPICIOUS: "Nghi ngờ",
  VIOLATION: "Vi phạm",
};

export const App: React.FC = () => {
  const [classrooms, setClassrooms] = useState<Classroom[]>([]);
  const [selectedRoom, setSelectedRoom] = useState<Classroom | null>(null);
  const [running, setRunning] = useState<boolean>(false);
  const [fps, setFps] = useState<number>(0);
  const [tracks, setTracks] = useState<TrackedPerson[]>([]);
  const [summary, setSummary] = useState<TrackSummary>(EMPTY_SUMMARY);
  const [violations, setViolations] = useState<ViolationLog[]>([]);
  const [previewImg, setPreviewImg] = useState<string | null>(null);
  const [streamRetry, setStreamRetry] = useState<number>(0);

  useEffect(() => {
    fetch("/api/classrooms")
      .then((r) => r.json())
      .then((data: Classroom[]) => {
        setClassrooms(data);
        if (data.length > 0) setSelectedRoom(data[0]);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!selectedRoom) return;
    setTracks([]);
    setSummary(EMPTY_SUMMARY);
    fetch(`/api/violations?classroom_id=${selectedRoom.id}`)
      .then((r) => r.json())
      .then(setViolations)
      .catch(() => {});

    let disposed = false;
    let ws: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

    const connectWs = () => {
      if (disposed) return;
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${window.location.host}/ws/classrooms/${selectedRoom.id}`);
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.event === "INITIAL_STATE") {
          setTracks(Array.isArray(msg.tracks) ? msg.tracks : []);
          setSummary(msg.summary || EMPTY_SUMMARY);
        } else if (msg.event === "TRACKS_UPDATED" && msg.classroom_id === selectedRoom.id) {
          setTracks(Array.isArray(msg.tracks) ? msg.tracks : []);
          setSummary(msg.summary || EMPTY_SUMMARY);
          if (msg.has_new_violation) {
            fetch(`/api/violations?classroom_id=${selectedRoom.id}`)
              .then((r) => r.json())
              .then(setViolations)
              .catch(() => {});
          }
        }
      };
      ws.onclose = () => {
        if (!disposed) {
          reconnectTimer = setTimeout(connectWs, 1500);
        }
      };
    };

    connectWs();
    return () => {
      disposed = true;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      if (ws) ws.close();
    };
  }, [selectedRoom?.id]);

  useEffect(() => {
    if (!selectedRoom) return;
    const timer = setInterval(() => {
      fetch("/api/monitoring/status")
        .then((r) => r.json())
        .then((st) => {
          const isCurrentRoom = Boolean(st.running && st.classroom_id === selectedRoom.id);
          setRunning(isCurrentRoom);
          setFps(isCurrentRoom ? st.fps || 0 : 0);
          if (isCurrentRoom) {
            if (Array.isArray(st.tracks)) setTracks(st.tracks);
            if (st.summary) setSummary(st.summary);
          } else {
            setTracks([]);
            setSummary(EMPTY_SUMMARY);
          }
        })
        .catch(() => {});
    }, 1500);
    return () => clearInterval(timer);
  }, [selectedRoom?.id]);

  const toggleMonitoring = async () => {
    if (!selectedRoom) return;
    if (running) {
      await fetch("/api/monitoring/stop", { method: "POST" });
      setRunning(false);
      setTracks([]);
      setSummary(EMPTY_SUMMARY);
    } else {
      await fetch("/api/monitoring/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ classroom_id: selectedRoom.id }),
      });
      setStreamRetry((n) => n + 1);
      setRunning(true);
    }
  };

  const deleteViolation = async (v: ViolationLog) => {
    const res = await fetch(`/api/violations/${v.id}`, { method: "DELETE" });
    if (res.ok) {
      setViolations((prev) => prev.filter((item) => item.id !== v.id));
      if (v.snapshot_url && previewImg === v.snapshot_url) {
        setPreviewImg(null);
      }
    }
  };

  const clearAllViolations = async () => {
    if (!selectedRoom || violations.length === 0) return;
    const res = await fetch(`/api/violations?classroom_id=${selectedRoom.id}`, {
      method: "DELETE",
    });
    if (res.ok) {
      setViolations([]);
      setPreviewImg(null);
    }
  };

  const updateRoomParams = async (patch: Partial<Classroom>) => {
    if (!selectedRoom) return;
    const res = await fetch(`/api/classrooms/${selectedRoom.id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (res.ok) {
      const updated: Classroom = await res.json();
      setSelectedRoom(updated);
      setClassrooms((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
    }
  };

  const holdSec = selectedRoom?.suspicious_hold_sec || 2.0;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      <header className="border-b border-slate-800 bg-slate-900/80 px-6 py-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-white">
            Hệ thống Giám sát & Cảnh báo Sử dụng Điện thoại trong Lớp học
          </h1>
          <p className="text-xs text-slate-400">
            Cascade AI Pipeline: YOLOv8n-pose + ByteTrack (Mức 0–1) → Smart ROI Crop YOLOv8n (Mức 2)
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <select
            value={selectedRoom?.id || ""}
            onChange={async (e) => {
              const found = classrooms.find((c) => c.id === Number(e.target.value));
              if (found) {
                if (running) {
                  await fetch("/api/monitoring/stop", { method: "POST" });
                  setRunning(false);
                }
                setTracks([]);
                setSummary(EMPTY_SUMMARY);
                setSelectedRoom(found);
              }
            }}
            className="bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm"
          >
            {classrooms.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name} [{c.camera_profile}]
              </option>
            ))}
          </select>

          {selectedRoom && (
            <div className="flex items-center gap-2 bg-slate-800/80 border border-slate-700 rounded-lg px-3 py-1.5 text-xs">
              <label className="text-slate-400">Giữ tư thế (s):</label>
              <input
                type="number"
                step="0.5"
                min="0.5"
                max="15"
                value={selectedRoom.suspicious_hold_sec}
                onChange={(e) =>
                  updateRoomParams({ suspicious_hold_sec: Number(e.target.value) })
                }
                className="w-14 bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 text-center text-white"
              />
              <label className="text-slate-400 ml-1">Ngưỡng YOLO:</label>
              <input
                type="number"
                step="0.05"
                min="0.15"
                max="0.95"
                value={selectedRoom.phone_conf_thres}
                onChange={(e) =>
                  updateRoomParams({ phone_conf_thres: Number(e.target.value) })
                }
                className="w-14 bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 text-center text-white"
              />
            </div>
          )}

          <button
            onClick={toggleMonitoring}
            className={`px-4 py-2 rounded-lg font-semibold text-sm ${
              running ? "bg-rose-600 hover:bg-rose-500" : "bg-emerald-600 hover:bg-emerald-500"
            }`}
          >
            {running ? "Dừng Giám sát" : "Bắt đầu Giám sát"}
          </button>
        </div>
      </header>

      <main className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-6 p-6">
        <section className="lg:col-span-7 bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <span className="font-semibold text-sm text-slate-200">
              Luồng Camera Trực tiếp (Nhận diện & Theo vết Trực tiếp)
            </span>
            <span className="text-xs px-2.5 py-1 rounded-full bg-slate-800 text-emerald-400 font-mono">
              {running ? `LIVE • ${fps} FPS` : "STANDBY"}
            </span>
          </div>

          <div className="flex-1 bg-black rounded-lg overflow-hidden flex items-center justify-center min-h-[380px]">
            {running ? (
              <img
                src={`/api/stream?room=${selectedRoom?.id || 0}&r=${streamRetry}`}
                alt="Live AI Stream"
                onError={() => setTimeout(() => setStreamRetry((n) => n + 1), 1000)}
                className="w-full h-auto max-h-[540px] object-contain"
              />
            ) : (
              <div className="text-center text-slate-500 p-8">
                Bấm <b>"Bắt đầu Giám sát"</b> để khởi chạy luồng AI Cascade.
              </div>
            )}
          </div>
        </section>

        <section className="lg:col-span-5 flex flex-col gap-6">
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
            <div className="flex items-center justify-between mb-3">
              <h2 className="font-semibold text-sm">Theo dõi Học sinh Thời gian thực</h2>
              <span className="text-xs text-slate-400 font-mono">
                {summary.total} đang nhận diện
              </span>
            </div>

            <div className="grid grid-cols-4 gap-2 mb-3 text-center">
              <div className="rounded-lg bg-slate-800/80 border border-slate-700 py-2 px-1">
                <div className="text-[11px] text-slate-400">Tổng</div>
                <div className="text-lg font-bold text-white">{summary.total}</div>
              </div>
              <div className="rounded-lg bg-emerald-950/60 border border-emerald-700/70 py-2 px-1">
                <div className="text-[11px] text-emerald-300">Bình thường</div>
                <div className="text-lg font-bold text-emerald-200">{summary.normal}</div>
              </div>
              <div className="rounded-lg bg-amber-950/60 border border-amber-600/70 py-2 px-1">
                <div className="text-[11px] text-amber-300">Nghi ngờ</div>
                <div className="text-lg font-bold text-amber-200">{summary.suspicious}</div>
              </div>
              <div className="rounded-lg bg-rose-950/70 border border-rose-600/70 py-2 px-1">
                <div className="text-[11px] text-rose-300">Vi phạm</div>
                <div className="text-lg font-bold text-rose-200">{summary.violation}</div>
              </div>
            </div>

            {tracks.length === 0 ? (
              <div className="text-xs text-slate-500 py-6 text-center border border-dashed border-slate-800 rounded-lg">
                {running
                  ? "Chưa phát hiện học sinh nào trong khung hình."
                  : "Bấm \"Bắt đầu Giám sát\" để nhận diện học sinh trực tiếp."}
              </div>
            ) : (
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 max-h-64 overflow-y-auto pr-1">
                {tracks.map((t) => {
                  const pct = Math.min(100, Math.round((t.suspect_seconds / Math.max(0.5, holdSec)) * 100));
                  return (
                    <div
                      key={t.track_id}
                      className={`p-2.5 rounded-xl border-2 transition-all ${STATUS_STYLE[t.status]}`}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="text-xs font-semibold truncate">{t.subject_label}</span>
                        <span className="text-[10px] font-mono opacity-85">
                          {t.suspect_seconds.toFixed(1)}s
                        </span>
                      </div>
                      <div className="flex items-center justify-between mt-1">
                        <span className="text-xs font-bold">{STATUS_LABEL[t.status]}</span>
                        {t.status === "VIOLATION" && t.confidence !== null && (
                          <span className="text-[10px] font-mono bg-rose-900/80 px-1.5 py-0.5 rounded">
                            {(t.confidence * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>
                      <div className="w-full h-1 bg-black/30 rounded-full mt-2 overflow-hidden">
                        <div
                          className={`h-full transition-all ${
                            t.status === "VIOLATION"
                              ? "bg-rose-400"
                              : t.status === "SUSPICIOUS"
                              ? "bg-amber-400"
                              : "bg-emerald-400"
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex-1 flex flex-col">
            <div className="flex items-center justify-between mb-3">
              <h2 className="font-semibold text-sm">Nhật ký Cảnh báo & Ảnh Bằng chứng</h2>
              {violations.length > 0 && (
                <button
                  onClick={clearAllViolations}
                  className="px-2.5 py-1 rounded bg-rose-950/80 hover:bg-rose-900 text-rose-200 border border-rose-700/70 text-xs font-medium transition-colors"
                >
                  Xoá tất cả ({violations.length})
                </button>
              )}
            </div>
            <div className="space-y-2.5 overflow-y-auto max-h-72 pr-1">
              {violations.length === 0 ? (
                <div className="text-xs text-slate-500 py-8 text-center">
                  Chưa ghi nhận cảnh báo nào.
                </div>
              ) : (
                violations.map((v) => (
                  <div
                    key={v.id}
                    className="flex items-center justify-between p-2.5 rounded-lg bg-slate-800/70 border border-slate-700 text-xs"
                  >
                    <div>
                      <div className="font-semibold text-slate-100">
                        {v.subject_label} —{" "}
                        <span
                          className={
                            v.level === "VIOLATION" ? "text-rose-400" : "text-amber-400"
                          }
                        >
                          {v.level}
                        </span>
                      </div>
                      <div className="text-slate-400">
                        {new Date(v.created_at).toLocaleTimeString()}
                        {v.confidence ? ` • Độ tin cậy: ${(v.confidence * 100).toFixed(0)}%` : ""}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      {v.snapshot_url && (
                        <button
                          onClick={() => setPreviewImg(v.snapshot_url)}
                          className="px-2.5 py-1 rounded bg-slate-700 hover:bg-slate-600 text-slate-200"
                        >
                          Xem ảnh
                        </button>
                      )}
                      <button
                        onClick={() => deleteViolation(v)}
                        title="Xoá cảnh báo và ảnh này"
                        className="px-2 py-1 rounded bg-rose-950/70 hover:bg-rose-800/80 text-rose-300 border border-rose-800/60"
                      >
                        Xoá
                      </button>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </section>
      </main>

      {previewImg && (
        <div
          onClick={() => setPreviewImg(null)}
          className="fixed inset-0 bg-black/80 z-50 flex items-center justify-center p-6"
        >
          <img
            src={previewImg}
            alt="Violation Evidence"
            className="max-w-4xl max-h-[85vh] rounded-xl border border-slate-700"
          />
        </div>
      )}
    </div>
  );
};
```

- [ ] **Step 3: Run frontend TypeScript check & production build + full backend pytest suite**

Run:
```powershell
cd frontend; npx tsc --noEmit; npm run build; cd ..; pytest -v
```
Expected: TypeScript check passes with 0 errors, Vite build succeeds, and 100% of backend `pytest` tests pass.

- [ ] **Step 4: Commit**

```powershell
git add -A frontend/src/components/CalibrationModal.tsx frontend/src/types/index.ts frontend/src/App.tsx
git commit -m "feat(frontend): remove seat calibration modal and add live tracked students panel"
```

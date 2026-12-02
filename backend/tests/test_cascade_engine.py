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


def test_cascade_round_robin_caps_level2_calls_per_frame_under_heavy_load():
    called_frames: list[int] = []

    def fake_phone_detector(frame, roi_xyxy, conf_thres):
        called_frames.append(1)
        return []

    engine = CascadeEngine(
        profile=CameraProfile.REAR_VIEW,
        hold_seconds=1.0,
        phone_conf_thres=0.55,
        max_level2_per_frame=6,
        phone_detect_fn=fake_phone_detector,
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # Create 15 leaning rear-view students
    persons = []
    for i in range(15):
        kpts = np.zeros((17, 3), dtype=np.float32)
        cx = 100 + i * 70
        kpts[3] = (cx - 10, 285, 0.8)
        kpts[4] = (cx + 10, 285, 0.8)
        kpts[5] = (cx - 25, 300, 0.9)
        kpts[6] = (cx + 25, 300, 0.9)
        kpts[7] = (cx - 15, 330, 0.8)
        kpts[8] = (cx + 15, 330, 0.8)
        persons.append(PersonDetection(track_id=i + 1, bbox_xyxy=(cx - 35, 250, cx + 35, 420), keypoints_xyc=kpts))

    # After 1.2s, all 15 enter SUSPICIOUS; Level 2 must be strictly capped at 6 calls per AI frame
    engine.process_detections(frame, persons, dt=1.2)
    assert len(called_frames) == 6

    # Next AI frame rotates to the next 6 tracks
    called_frames.clear()
    engine.process_detections(frame, persons, dt=0.2)
    assert len(called_frames) == 6

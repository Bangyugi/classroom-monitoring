import numpy as np
from backend.app.ai.types import (
    CameraProfile,
    PersonDetection,
    PhoneDetectionBox,
    TrackStatus,
    TrackRuntimeState,
)
from backend.app.ai.phone_detector import (
    YoloPhoneDetector,
    compute_smart_roi_crop,
    filter_person_phone_boxes,
    map_crop_box_to_frame,
    update_level2_verification,
)


def test_compute_smart_roi_crop_centers_on_visible_wrists():
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[5] = (450, 300, 0.9)
    kpts[6] = (550, 300, 0.9)
    kpts[9] = (490, 400, 0.9)
    kpts[10] = (510, 400, 0.9)
    person = PersonDetection(track_id=1, bbox_xyxy=(400, 200, 600, 550), keypoints_xyc=kpts)

    x1, y1, x2, y2 = compute_smart_roi_crop(person, CameraProfile.FRONT_VIEW, 1280, 720)
    assert x1 < 500 < x2
    assert y1 < 400 < y2
    assert (x2 - x1) >= 160


def test_map_crop_box_to_frame_offsets_correctly():
    roi = (200, 150, 400, 350)
    crop_box = (10.0, 20.0, 50.0, 60.0)
    full_box = map_crop_box_to_frame(crop_box, roi)
    assert full_box == (210.0, 170.0, 250.0, 210.0)


def test_update_level2_verification_requires_two_hits_for_violation():
    state = TrackRuntimeState(track_id=1, suspect_seconds=3.5, status=TrackStatus.SUSPICIOUS)
    det = [PhoneDetectionBox(bbox_xyxy=(500, 400, 530, 440), confidence=0.75)]

    update_level2_verification(state, det, conf_thres=0.60, required_hits=2)
    assert state.status == TrackStatus.SUSPICIOUS
    assert state.phone_hits == 1

    update_level2_verification(state, det, conf_thres=0.60, required_hits=2)
    assert state.status == TrackStatus.VIOLATION
    assert state.last_confidence == 0.75


def test_update_level2_verification_downgrades_violation_to_suspicious_when_phone_disappears():
    state = TrackRuntimeState(
        track_id=1,
        suspect_seconds=3.2,
        phone_hits=1,
        is_posture_suspect=True,
        status=TrackStatus.VIOLATION,
        last_confidence=0.80,
        last_phone_box=(500.0, 400.0, 530.0, 440.0),
    )
    # Vẫn đang cúi đầu (is_posture_suspect=True) nhưng điện thoại khuất -> hạ về SUSPICIOUS và xóa hộp phone
    update_level2_verification(state, [], conf_thres=0.60, required_hits=2)
    assert state.phone_hits == 0
    assert state.status == TrackStatus.SUSPICIOUS
    assert state.last_phone_box is None
    assert state.last_confidence is None


def test_update_level2_verification_resets_violation_to_normal_when_phone_and_posture_clear():
    state = TrackRuntimeState(
        track_id=1,
        suspect_seconds=3.2,
        phone_hits=1,
        is_posture_suspect=False,
        status=TrackStatus.VIOLATION,
        last_confidence=0.85,
        last_phone_box=(500.0, 400.0, 530.0, 440.0),
    )
    # Đã cất điện thoại VÀ ngồi thẳng trở lại (is_posture_suspect=False) -> về thẳng NORMAL, không qua SUSPICIOUS
    update_level2_verification(state, [], conf_thres=0.60, required_hits=1)
    assert state.phone_hits == 0
    assert state.status == TrackStatus.NORMAL
    assert state.suspect_seconds == 0.0
    assert state.last_phone_box is None
    assert state.last_confidence is None


def test_yolo_phone_detector_resolves_weights_by_camera_profile(tmp_path):
    fake_cctv = tmp_path / "yolov8n_cctv.pt"
    fake_cctv.write_bytes(b"weights")
    det = YoloPhoneDetector(weights_path="yolov8n.pt", cctv_weights_path=str(fake_cctv))
    assert det._resolve_weights(CameraProfile.REAR_VIEW) == str(fake_cctv)
    assert det._resolve_weights(CameraProfile.FRONT_VIEW) == "yolov8n.pt"
    assert det._resolve_weights(None) == "yolov8n.pt"

    det_missing = YoloPhoneDetector(weights_path="yolov8n.pt", cctv_weights_path=str(tmp_path / "missing.pt"))
    assert det_missing._resolve_weights(CameraProfile.REAR_VIEW) == "yolov8n.pt"


def test_filter_person_phone_boxes_rejects_neighbor_notebook_and_head_in_rear_view():
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[5] = (450, 300, 0.9)
    kpts[6] = (550, 300, 0.9)
    person = PersonDetection(track_id=10, bbox_xyxy=(420, 220, 580, 440), keypoints_xyc=kpts)

    valid_phone = PhoneDetectionBox(bbox_xyxy=(480, 330, 515, 360), confidence=0.72)       # 35x30 px inside person
    neighbor_phone = PhoneDetectionBox(bbox_xyxy=(640, 330, 675, 360), confidence=0.80)    # outside person's bbox
    big_notebook = PhoneDetectionBox(bbox_xyxy=(450, 320, 540, 410), confidence=0.78)      # 90x90 px oversized notebook
    on_head = PhoneDetectionBox(bbox_xyxy=(485, 225, 515, 250), confidence=0.65)           # above shoulder/on head

    kept = filter_person_phone_boxes(
        person,
        [valid_phone, neighbor_phone, big_notebook, on_head],
        CameraProfile.REAR_VIEW,
    )
    assert kept == [valid_phone]


def test_update_level2_verification_hysteresis_prevents_flicker():
    state = TrackRuntimeState(
        track_id=1,
        suspect_seconds=3.5,
        is_posture_suspect=True,
        status=TrackStatus.SUSPICIOUS,
    )
    # Xác nhận vi phạm ở ngưỡng 0.50 với cửa sổ giữ trạng thái 1.8s
    update_level2_verification(
        state,
        [PhoneDetectionBox(bbox_xyxy=(500, 400, 530, 440), confidence=0.55)],
        conf_thres=0.50,
        required_hits=1,
        dt=0.2,
        hold_seconds=1.8,
    )
    assert state.status == TrackStatus.VIOLATION

    # Mất tín hiệu điện thoại tạm thời 0.5s (trong cửa sổ 1.8s) -> vẫn giữ VIOLATION, không nháy về SUSPICIOUS
    update_level2_verification(state, [], conf_thres=0.50, required_hits=1, dt=0.5, hold_seconds=1.8)
    assert state.status == TrackStatus.VIOLATION

    # Độ tin cậy dao động nhẹ xuống 0.40 (>= 0.50 * 0.75 = 0.375) -> tiếp tục giữ VIOLATION và làm mới hold_seconds
    update_level2_verification(
        state,
        [PhoneDetectionBox(bbox_xyxy=(500, 400, 530, 440), confidence=0.40)],
        conf_thres=0.50,
        required_hits=1,
        dt=0.2,
        hold_seconds=1.8,
    )
    assert state.status == TrackStatus.VIOLATION
    assert state.phone_hold_seconds == 1.8

    # Mất hẳn tín hiệu vượt quá 1.8s -> hạ sạch về SUSPICIOUS
    update_level2_verification(state, [], conf_thres=0.50, required_hits=1, dt=2.0, hold_seconds=1.8)
    update_level2_verification(state, [], conf_thres=0.50, required_hits=1, dt=0.2, hold_seconds=1.8)
    update_level2_verification(state, [], conf_thres=0.50, required_hits=1, dt=0.2, hold_seconds=1.8)
    assert state.status == TrackStatus.SUSPICIOUS



from __future__ import annotations

from pathlib import Path
import numpy as np
from backend.app.ai.types import (
    CameraProfile,
    PersonDetection,
    PhoneDetectionBox,
    TrackStatus,
    TrackRuntimeState,
)
from backend.app.ai.pose_analyzer import ARM_KP_CONF, shoulder_metrics


def compute_smart_roi_crop(
    person: PersonDetection,
    profile: CameraProfile,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int]:
    (sh_x, sh_y), sh_w, _ = shoulder_metrics(person)
    bx1, by1, bx2, by2 = person.bbox_xyxy
    bbox_w = max(1.0, float(bx2 - bx1))
    bbox_h = max(1.0, float(by2 - by1))
    kpts = person.keypoints_xyc

    if profile == CameraProfile.REAR_VIEW:
        # Ở góc camera sau lưng CCTV, điện thoại nằm trên mặt bàn/trong tay phía trước thân trên
        cx = (bx1 + bx2) * 0.5
        cy = min(by2, by1 + 0.45 * bbox_h)
        side = max(2.6 * sh_w, bbox_w * 1.45, bbox_h * 1.25, 280.0)
        x1 = int(max(0, cx - side * 0.5))
        y1 = int(max(0, cy - side * 0.5))
        x2 = int(min(frame_w, cx + side * 0.5))
        y2 = int(min(frame_h, cy + side * 0.5))
        return x1, y1, x2, y2

    vis_wrists = [kpts[i] for i in (9, 10) if kpts[i][2] >= ARM_KP_CONF]
    if vis_wrists:
        if len(vis_wrists) == 2 and abs(float(vis_wrists[0][1]) - float(vis_wrists[1][1])) > 0.35 * sh_w:
            # Khi 1 tay chống cằm (cao) và 1 tay cầm điện thoại dưới bàn (thấp), bao trọn cả hai cổ tay
            cx = (float(vis_wrists[0][0]) + float(vis_wrists[1][0])) * 0.5
            cy_shifted = (float(vis_wrists[0][1]) + float(vis_wrists[1][1])) * 0.5
            span_x = abs(float(vis_wrists[0][0]) - float(vis_wrists[1][0]))
            span_y = abs(float(vis_wrists[0][1]) - float(vis_wrists[1][1]))
            side = max(2.2 * sh_w, 240.0, span_x + 1.2 * sh_w, span_y + 1.2 * sh_w)
        else:
            cx = sum(float(w[0]) for w in vis_wrists) / len(vis_wrists)
            cy = sum(float(w[1]) for w in vis_wrists) / len(vis_wrists)
            side = max(2.2 * sh_w, 240.0)
            # Dịch tâm crop lên một chút vì điện thoại thường nằm phía trên cổ tay (trong lòng bàn tay)
            cy_shifted = cy - 0.25 * sh_w
        x1 = int(max(0, cx - side * 0.5))
        y1 = int(max(0, cy_shifted - side * 0.5))
        x2 = int(min(frame_w, cx + side * 0.5))
        y2 = int(min(frame_h, cy_shifted + side * 0.5))
        return x1, y1, x2, y2

    pad_x = 0.35 * bbox_w
    pad_top = 0.25 * bbox_h if profile == CameraProfile.REAR_VIEW else 0.0
    pad_bottom = 0.20 * bbox_h
    x1 = int(max(0, bx1 - pad_x))
    y1 = int(max(0, by1 - pad_top))
    x2 = int(min(frame_w, bx2 + pad_x))
    y2 = int(min(frame_h, by2 + pad_bottom))
    return x1, y1, x2, y2


def map_crop_box_to_frame(
    crop_box: tuple[float, float, float, float],
    roi_xyxy: tuple[int, int, int, int],
) -> tuple[float, float, float, float]:
    rx1, ry1, _, _ = roi_xyxy
    cx1, cy1, cx2, cy2 = crop_box
    return (cx1 + rx1, cy1 + ry1, cx2 + rx1, cy2 + ry1)


def filter_person_phone_boxes(
    person: PersonDetection,
    detections: list[PhoneDetectionBox],
    profile: CameraProfile,
) -> list[PhoneDetectionBox]:
    """Lọc các hộp điện thoại thực sự thuộc về người này và có kích thước hợp lý."""
    if not detections:
        return []
    bx1, by1, bx2, by2 = person.bbox_xyxy
    bw_p = max(1.0, float(bx2 - bx1))
    bh_p = max(1.0, float(by2 - by1))
    (_, sh_y), sh_w, has_sh = shoulder_metrics(person)

    kept: list[PhoneDetectionBox] = []
    for det in detections:
        px1, py1, px2, py2 = det.bbox_xyxy
        pw = max(0.0, float(px2 - px1))
        ph = max(0.0, float(py2 - py1))
        pcx = (px1 + px2) * 0.5
        pcy = (py1 + py2) * 0.5

        if profile == CameraProfile.REAR_VIEW:
            # 1. Sở hữu chặt theo hộp người để không nhận nhầm điện thoại của bàn kế bên
            in_x = (bx1 - 0.06 * bw_p) <= pcx <= (bx2 + 0.06 * bw_p)
            in_y = (by1 - 0.10 * bh_p) <= pcy <= (by2 + 0.10 * bh_p)
            # 2. Kích thước thực tế điện thoại CCTV (GT p5..max: 11..61 px), chặn vở/sách lớn
            max_side = min(0.38 * max(bw_p, bh_p), 65.0)
            valid_size = (8.0 <= pw <= max_side) and (8.0 <= ph <= max_side)
            # 3. Ở góc nhìn sau lưng, điện thoại không nằm trên đỉnh đầu/tóc
            below_head = (not has_sh) or (pcy >= sh_y - 0.15 * sh_w)
            if in_x and in_y and valid_size and below_head:
                kept.append(det)
        else:
            in_x = (bx1 - 0.35 * bw_p) <= pcx <= (bx2 + 0.35 * bw_p)
            in_y = (by1 - 0.15 * bh_p) <= pcy <= (by2 + 0.25 * bh_p)
            if in_x and in_y:
                kept.append(det)
    return kept


def update_level2_verification(
    state: TrackRuntimeState,
    detections: list[PhoneDetectionBox],
    conf_thres: float = 0.60,
    required_hits: int = 2,
    dt: float = 0.0,
    hold_seconds: float = 0.0,
    maintain_conf_ratio: float = 0.75,
) -> TrackRuntimeState:
    effective_thres = (
        conf_thres * maintain_conf_ratio
        if state.status == TrackStatus.VIOLATION
        else conf_thres
    )
    valid = [d for d in detections if d.confidence >= effective_thres]
    if valid:
        best = max(valid, key=lambda d: d.confidence)
        state.phone_hits = min(required_hits + 1, state.phone_hits + 1)
        state.last_confidence = best.confidence
        state.last_phone_box = best.bbox_xyxy
        if state.phone_hits >= required_hits or state.status == TrackStatus.VIOLATION:
            state.status = TrackStatus.VIOLATION
            if hold_seconds > 0.0:
                state.phone_hold_seconds = hold_seconds
    else:
        if not state.is_posture_suspect:
            state.phone_hits = 0
            state.phone_hold_seconds = 0.0
            state.last_phone_box = None
            state.last_confidence = None
            state.suspect_seconds = 0.0
            state.status = TrackStatus.NORMAL
        elif state.status == TrackStatus.VIOLATION and state.phone_hold_seconds > 0.0 and dt > 0.0:
            # Giữ ổn định trạng thái VIOLATION trong cửa sổ trễ để tránh nhấp nháy khi YOLO hụt 1-2 frame
            state.phone_hold_seconds = max(0.0, state.phone_hold_seconds - dt)
        else:
            state.phone_hits = max(0, state.phone_hits - 1)
            if state.phone_hits == 0:
                state.phone_hold_seconds = 0.0
                state.last_phone_box = None
                state.last_confidence = None
                if state.status == TrackStatus.VIOLATION:
                    state.status = TrackStatus.SUSPICIOUS
    return state


class YoloPhoneDetector:
    """Wrapper chạy YOLOv8n trên vùng ROI Crop (tự chọn model CCTV fine-tuned cho REAR_VIEW và COCO cho FRONT_VIEW)."""

    def __init__(
        self,
        weights_path: str = "yolov8n.pt",
        cctv_weights_path: str | None = None,
    ):
        self.weights_path = weights_path
        self.cctv_weights_path = cctv_weights_path
        self._models: dict[str, object] = {}

    def _resolve_weights(self, profile: CameraProfile | None = None) -> str:
        if (
            profile == CameraProfile.REAR_VIEW
            and self.cctv_weights_path
            and Path(self.cctv_weights_path).is_file()
        ):
            return self.cctv_weights_path
        return self.weights_path

    def _get_model(self, weights: str):
        model = self._models.get(weights)
        if model is None:
            from ultralytics import YOLO
            model = YOLO(weights)
            self._models[weights] = model
        return model

    def detect_on_roi(
        self,
        frame: np.ndarray,
        roi_xyxy: tuple[int, int, int, int],
        conf_thres: float = 0.40,
        profile: CameraProfile | None = None,
    ) -> list[PhoneDetectionBox]:
        x1, y1, x2, y2 = roi_xyxy
        if x2 <= x1 or y2 <= y1:
            return []
        weights = self._resolve_weights(profile)
        model = self._get_model(weights)
        crop = frame[y1:y2, x1:x2]
        nc = len(model.names)
        target_classes = [0] if nc == 1 else [67]
        infer_imgsz = 320 if nc == 1 else 480
        results = model.predict(crop, conf=conf_thres, classes=target_classes, imgsz=infer_imgsz, verbose=False)
        boxes: list[PhoneDetectionBox] = []
        if results and len(results[0].boxes) > 0:
            for b in results[0].boxes:
                xyxy = tuple(float(v) for v in b.xyxy[0].tolist())
                conf = float(b.conf[0].item())
                boxes.append(
                    PhoneDetectionBox(
                        bbox_xyxy=map_crop_box_to_frame(xyxy, roi_xyxy),
                        confidence=conf,
                    )
                )
        return boxes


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
from backend.app.ai.phone_detector import (
    compute_smart_roi_crop,
    filter_person_phone_boxes,
    update_level2_verification,
)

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
        max_level2_per_frame: int = 6,
        phone_detect_fn: Callable[[np.ndarray, tuple[int, int, int, int], float], list[PhoneDetectionBox]] | None = None,
    ):
        self.profile = profile
        self.hold_seconds = hold_seconds
        self.phone_conf_thres = phone_conf_thres
        self.single_person_assist = single_person_assist
        self.max_level2_per_frame = max(1, int(max_level2_per_frame))
        self.phone_detect_fn = phone_detect_fn
        self.pose_tracker = PoseTimeTracker(profile=profile, hold_seconds=hold_seconds)
        self.track_statuses: dict[int, TrackStatus] = {}
        self._l2_rr_cursor: int = 0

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
        l2_candidates: list[tuple[PersonDetection, TrackRuntimeState, tuple[int, int, int, int], list[PhoneDetectionBox] | None]] = []

        for person in persons:
            roi = compute_smart_roi_crop(person, self.profile, w, h)
            pre_phone_boxes: list[PhoneDetectionBox] | None = None
            visual_phone_hit = False

            is_posture_suspect, _ = evaluate_posture(person, self.profile)
            kpts = person.keypoints_xyc
            both_wrists_occluded = (kpts[9][2] < 0.22) and (kpts[10][2] < 0.22)

            prev_state = self.pose_tracker.tracks.get(person.track_id)
            pre_conf = (
                max(0.15, self.phone_conf_thres * 0.75)
                if (prev_state and prev_state.status == TrackStatus.VIOLATION)
                else self.phone_conf_thres
            )

            if (
                self.single_person_assist
                and person.track_id == primary_track_id
                and self.phone_detect_fn is not None
                and (is_posture_suspect or both_wrists_occluded)
            ):
                raw_pre = self.phone_detect_fn(frame, roi, pre_conf)
                pre_phone_boxes = filter_person_phone_boxes(person, raw_pre or [], self.profile)
                valid_pre = [d for d in pre_phone_boxes if d.confidence >= pre_conf]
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
                l2_candidates.append((person, state, roi, pre_phone_boxes))

        # Giới hạn ngân sách suy luận Mức 2 theo cơ chế Round-Robin để chống sập FPS khi phòng thi đông cùng cúi viết bài
        if l2_candidates:
            total_cand = len(l2_candidates)
            if total_cand <= self.max_level2_per_frame:
                selected_l2 = l2_candidates
            else:
                start = self._l2_rr_cursor % total_cand
                selected_l2 = [
                    l2_candidates[(start + offset) % total_cand]
                    for offset in range(self.max_level2_per_frame)
                ]
                self._l2_rr_cursor = (start + self.max_level2_per_frame) % total_cand

            req_hits = 1 if self.single_person_assist else 2
            for person, state, roi, pre_phone_boxes in selected_l2:
                det_conf = (
                    max(0.15, self.phone_conf_thres * 0.75)
                    if state.status == TrackStatus.VIOLATION
                    else self.phone_conf_thres
                )
                if pre_phone_boxes is not None:
                    phone_boxes = pre_phone_boxes
                else:
                    raw_boxes = self.phone_detect_fn(frame, roi, det_conf)
                    phone_boxes = filter_person_phone_boxes(person, raw_boxes or [], self.profile)
                    if not phone_boxes and self.profile != CameraProfile.REAR_VIEW:
                        fb_roi = compute_expanded_person_roi(person, w, h, scale=1.3)
                        if fb_roi != roi:
                            fb_raw = self.phone_detect_fn(frame, fb_roi, det_conf)
                            phone_boxes = filter_person_phone_boxes(person, fb_raw or [], self.profile)
                update_level2_verification(
                    state,
                    phone_boxes,
                    conf_thres=self.phone_conf_thres,
                    required_hits=req_hits,
                    dt=dt,
                    hold_seconds=1.8,
                )

        for person in persons:
            state = self.pose_tracker.tracks[person.track_id]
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

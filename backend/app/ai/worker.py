from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import threading
import time
import cv2
import numpy as np

from backend.app.core.config import (
    CCTV_PHONE_WEIGHTS,
    COCO_PHONE_WEIGHTS,
    POSE_WEIGHTS,
    ROOT_DIR,
    SNAPSHOTS_DIR,
)
from backend.app.core.database import SessionLocal
from backend.app.models.entities import Classroom, ViolationLog
from backend.app.ai.types import CameraProfile, PersonDetection, TrackStatus
from backend.app.ai.cascade_engine import CascadeEngine, summarize_tracks
from backend.app.ai.phone_detector import YoloPhoneDetector
from backend.app.ai.overlay import render_annotated_frame
from backend.app.api.ws import ws_manager

SNAPSHOT_COOLDOWN_SEC = 10.0
WS_SYNC_INTERVAL_SEC = 0.5
LOG_LEVEL1_SNAPSHOTS = os.getenv("LOG_LEVEL1_SNAPSHOTS", "0") == "1"
RTSP_FFMPEG_OPTIONS = "rtsp_transport;tcp|stimeout;5000000|max_delay;500000"
RTSP_MAX_CONSECUTIVE_FAILURES = 15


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
        self._phone_detector = YoloPhoneDetector(
            weights_path=COCO_PHONE_WEIGHTS,
            cctv_weights_path=CCTV_PHONE_WEIGHTS,
        )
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
                if self.engine is None or self.classroom_id != classroom_id:
                    return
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
                        for _ in range(6):
                            if not self.running:
                                break
                            yield frame
                            time.sleep(0.15)
                return

        is_rtsp = isinstance(src, str) and src.lower().startswith("rtsp://")

        def _open_capture():
            if is_rtsp:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = RTSP_FFMPEG_OPTIONS
                c = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
                c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return c
            if isinstance(src, int):
                c = cv2.VideoCapture(src, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(src)
                if not c.isOpened() and os.name == "nt":
                    c.release()
                    c = cv2.VideoCapture(src)
                if c.isOpened():
                    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    c.set(cv2.CAP_PROP_FPS, 30)
                return c
            return cv2.VideoCapture(src)

        cap = _open_capture()
        consecutive_failures = 0
        reconnect_backoff = 0.5
        while self.running:
            ok, frame = cap.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if is_rtsp:
                    if consecutive_failures >= RTSP_MAX_CONSECUTIVE_FAILURES or not cap.isOpened():
                        cap.release()
                        time.sleep(reconnect_backoff)
                        reconnect_backoff = min(5.0, reconnect_backoff * 1.5)
                        cap = _open_capture()
                        consecutive_failures = 0
                    else:
                        time.sleep(0.05)
                else:
                    if not isinstance(src, int):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.1)
                continue
            consecutive_failures = 0
            reconnect_backoff = 0.5
            yield frame
        cap.release()

    @staticmethod
    def _box_iou_and_containment(
        a: tuple[float, float, float, float],
        b: tuple[float, float, float, float],
    ) -> tuple[float, float]:
        ix1 = max(a[0], b[0])
        iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2])
        iy2 = min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0, 0.0
        area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        iou = inter / (area_a + area_b - inter)
        containment = inter / min(area_a, area_b)
        return iou, containment

    @staticmethod
    def _same_person_anchor(a: PersonDetection, b: PersonDetection) -> bool:
        """Kiểm tra 2 khung có cùng một người (vai/đầu trùng vị trí) để tránh gộp nhầm 2 học sinh ngồi trước-sau."""
        anchors: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for idx in (0, 5, 6):
            ka, kb = a.keypoints_xyc[idx], b.keypoints_xyc[idx]
            if ka[2] >= 0.30 and kb[2] >= 0.30:
                anchors.append(((float(ka[0]), float(ka[1])), (float(kb[0]), float(kb[1]))))
        if not anchors:
            # Nếu 1 khung không có keypoint rõ ràng nhưng lồng gần trọn vào khung kia theo cùng cạnh trên
            min_w = min(a.bbox_xyxy[2] - a.bbox_xyxy[0], b.bbox_xyxy[2] - b.bbox_xyxy[0])
            top_diff = abs(a.bbox_xyxy[1] - b.bbox_xyxy[1])
            left_diff = abs(a.bbox_xyxy[0] - b.bbox_xyxy[0])
            return top_diff <= 0.20 * min_w and left_diff <= 0.20 * min_w

        min_w = max(1.0, min(a.bbox_xyxy[2] - a.bbox_xyxy[0], b.bbox_xyxy[2] - b.bbox_xyxy[0]))
        avg_dist = sum(
            ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5 for p1, p2 in anchors
        ) / len(anchors)
        return avg_dist <= 0.25 * min_w

    def _dedupe_overlapping_persons(
        self,
        candidates: list[tuple[float, PersonDetection]],
        profile: CameraProfile = CameraProfile.FRONT_VIEW,
    ) -> list[PersonDetection]:
        # Ưu tiên khung có độ tin cậy cao hơn (nếu đang là track đã được theo dõi trước đó thì giữ ổn định ID)
        existing_ids = set(self.engine.pose_tracker.tracks.keys()) if self.engine else set()
        candidates.sort(
            key=lambda item: (
                item[1].track_id in existing_ids,
                item[0],
            ),
            reverse=True,
        )
        iou_limit = 0.65 if profile == CameraProfile.REAR_VIEW else 0.55
        contain_limit = 0.85 if profile == CameraProfile.REAR_VIEW else 0.78
        kept: list[PersonDetection] = []
        for _, cand in candidates:
            is_dup = False
            for prev in kept:
                iou, containment = self._box_iou_and_containment(cand.bbox_xyxy, prev.bbox_xyxy)
                if iou >= iou_limit or (containment >= contain_limit and self._same_person_anchor(cand, prev)):
                    is_dup = True
                    break
            if not is_dup:
                kept.append(cand)
        return kept

    def _extract_persons(
        self, frame: np.ndarray, profile: CameraProfile = CameraProfile.FRONT_VIEW
    ) -> list[PersonDetection]:
        self._ensure_pose_model()
        is_rear = profile == CameraProfile.REAR_VIEW
        infer_imgsz = 960 if is_rear else 640
        infer_conf = 0.14 if is_rear else 0.25
        infer_iou = 0.60 if is_rear else 0.45
        tracker_cfg = (
            str(Path(__file__).resolve().parent / "bytetrack_cctv.yaml")
            if is_rear
            else "bytetrack.yaml"
        )
        results = self._pose_model.track(
            frame,
            persist=True,
            tracker=tracker_cfg,
            imgsz=infer_imgsz,
            conf=infer_conf,
            iou=infer_iou,
            verbose=False,
        )
        candidates: list[tuple[float, PersonDetection]] = []
        if not results or results[0].boxes is None or results[0].keypoints is None:
            return []

        boxes = results[0].boxes
        kpts_all = results[0].keypoints.data.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else list(range(1, len(boxes) + 1))
        confs = boxes.conf.cpu().numpy().tolist() if boxes.conf is not None else [1.0] * len(ids)

        for idx, track_id in enumerate(ids):
            xyxy = tuple(float(v) for v in boxes.xyxy[idx].cpu().numpy().tolist())
            kpts = kpts_all[idx]
            if kpts.shape[1] == 2:
                kpts = np.hstack([kpts, np.ones((kpts.shape[0], 1), dtype=np.float32)])
            candidates.append(
                (
                    float(confs[idx]),
                    PersonDetection(track_id=int(track_id), bbox_xyxy=xyxy, keypoints_xyc=kpts),
                )
            )
        return self._dedupe_overlapping_persons(candidates, profile=profile)

    def _run_loop(self, classroom_id: int):
        with SessionLocal() as db:
            room = db.query(Classroom).filter(Classroom.id == classroom_id).first()
            if not room:
                self.running = False
                return
            camera_source = room.camera_source
            frame_skip = max(1, room.frame_skip)
            profile = CameraProfile(room.camera_profile)
            with self._lock:
                self.engine = CascadeEngine(
                    profile=profile,
                    hold_seconds=room.suspicious_hold_sec,
                    phone_conf_thres=room.phone_conf_thres,
                    single_person_assist=(camera_source == "0"),
                    phone_detect_fn=lambda f, roi, conf: self._phone_detector.detect_on_roi(
                        f, roi, conf, profile=self.engine.profile if self.engine else profile
                    ),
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

                active_profile = self.engine.profile if self.engine else profile
                last_persons = self._extract_persons(frame, profile=active_profile)
                with self._lock:
                    if not self.running or self.engine is None or self.classroom_id != classroom_id:
                        break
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
                    if not self.running or self.engine is None or self.classroom_id != classroom_id:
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
            persisted_levels = (
                (TrackStatus.SUSPICIOUS, TrackStatus.VIOLATION)
                if LOG_LEVEL1_SNAPSHOTS
                else (TrackStatus.VIOLATION,)
            )
            with SessionLocal() as db:
                for ev in events:
                    if ev.is_escalation and ev.status in persisted_levels:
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

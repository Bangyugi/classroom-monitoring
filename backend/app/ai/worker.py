from __future__ import annotations

from datetime import datetime, timezone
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

    def _extract_persons(
        self, frame: np.ndarray, profile: CameraProfile = CameraProfile.FRONT_VIEW
    ) -> list[PersonDetection]:
        self._ensure_pose_model()
        infer_imgsz = 960 if profile == CameraProfile.REAR_VIEW else 640
        infer_conf = 0.18 if profile == CameraProfile.REAR_VIEW else 0.25
        results = self._pose_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=infer_imgsz,
            conf=infer_conf,
            verbose=False,
        )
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

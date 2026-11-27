# Đặc tả Thiết kế Kỹ thuật: Chuyển đổi sang Nhận diện Trực tiếp theo Từng Người (Bỏ Chia vùng & Lưu Bàn học)

- **Ngày tạo:** 2026-11-27
- **Trạng thái:** Chờ người dùng rà soát (Draft Spec)
- **Thay thế / Cập nhật cho:** [2026-10-27-classroom-phone-detection-design.md](./2026-10-27-classroom-phone-detection-design.md)

---

## 1. Mục tiêu & Phạm vi Thay đổi

Loại bỏ hoàn toàn cơ chế vẽ đa giác chia vùng bàn học (`Seat Calibration`), lưu danh sách bàn (`seats`) và ánh xạ người vào bàn (`seat_mapper`) để chuyển hệ thống sang mô hình **nhận diện trực tiếp từng người theo `Track ID` (phong cách STBD-08)**:

1. **Giữ nguyên bài toán phát hiện sử dụng điện thoại (Cascade AI Pipeline):**
   - **Mức 0:** Phát hiện đa người & khung xương bằng `YOLOv8n-pose` kết hợp theo vết `ByteTrack` (mỗi học sinh có `track_id` riêng, không phụ thuộc vùng bàn).
   - **Mức 1 (`SUSPICIOUS` — Vàng):** Phân tích tư thế hình học (`FRONT_VIEW` / `REAR_VIEW`) + bộ lọc thời gian `Time-Window`.
   - **Mức 2 (`VIOLATION` — Đỏ):** Smart ROI Crop + `YOLOv8n` xác nhận điện thoại.
2. **Hiển thị trực quan kiểu STBD-08 trên Video Live:**
   - Vẽ trực tiếp khung bao người (`bbox`), khung xương thân trên, đường trục cổ và nhãn `ID:{track_id} {suspect_seconds:.1f}s` cho từng học sinh. Không vẽ đa giác vùng bàn hay lớp phủ nền.
3. **Thay thế Sơ đồ Chỗ ngồi trên Dashboard:**
   - Xóa nút **"Hiệu chỉnh Bàn học"** và modal `CalibrationModal.tsx`.
   - Thay panel "Sơ đồ Chỗ ngồi Thời gian thực" bằng panel **"Theo dõi Học sinh Thời gian thực"**: gồm 4 bộ đếm tổng quan (Tổng đang theo dõi / Bình thường / Nghi ngờ / Vi phạm) và lưới thẻ theo từng `Track ID` (`Học sinh #ID`) sắp xếp theo mức cảnh báo.
4. **Dọn sạch hoàn toàn khái niệm `Seat` ở Backend, Database & Frontend:**
   - Gỡ bỏ model `Seat`, `seat_mapper.py`, các cột `grid_rows`/`grid_cols`/`seat_id`, và các endpoint `/api/classrooms/{id}/seats`, `/api/classrooms/{id}/snapshot`.
   - Định danh học sinh trong `ViolationLog` bằng `track_id` và `subject_label` (ví dụ: `"Học sinh #14"`), kèm cơ chế migration tự động khi khởi động để nâng cấp mượt các DB SQLite/PostgreSQL cũ.

---

## 2. Kiến trúc AI Pipeline & Lớp phủ Video

### 2.1. Kiểu dữ liệu (`backend/app/ai/types.py`)
- Đổi enum `SeatStatus` → `TrackStatus` với 3 giá trị:
  - `NORMAL = "NORMAL"`
  - `SUSPICIOUS = "SUSPICIOUS"`
  - `VIOLATION = "VIOLATION"`
  *(Loại bỏ `EMPTY` vì mọi bản ghi theo dõi đều gắn với một người thực sự được phát hiện trong khung hình.)*
- Xóa dataclass `SeatPolygon`.
- Cập nhật `TrackRuntimeState`: xóa trường `seat_id`; trường `status` đổi kiểu thành `TrackStatus = TrackStatus.NORMAL`.

### 2.2. Gỡ bỏ `backend/app/ai/seat_mapper.py` & Cập nhật `pose_analyzer.py`
- Di chuyển hằng số `KP_CONF_MIN = 0.30` và hàm `shoulder_metrics(person: PersonDetection)` vào `backend/app/ai/pose_analyzer.py`.
- Xóa tham số `seat_id` khỏi `PoseTimeTracker.update_track(person, dt, visual_phone_detected=False)` trong `backend/app/ai/pose_analyzer.py`, đổi `SeatStatus` → `TrackStatus`.
- Cập nhật import trong `backend/app/ai/phone_detector.py`, `backend/app/ai/overlay.py`, `backend/app/ai/cascade_engine.py` sang `pose_analyzer` và `TrackStatus`.
- Xóa file `backend/app/ai/seat_mapper.py` (loại bỏ `compute_seat_anchor_norm`, `point_in_polygon`, `assign_persons_to_seats`).

### 2.3. Điều phối Cascade theo Đối tượng (`backend/app/ai/cascade_engine.py`)
- Đổi `SeatStateEvent` → `TrackStateEvent`:
  ```python
  @dataclass
  class TrackStateEvent:
      track_id: int
      subject_label: str
      status: TrackStatus
      suspect_seconds: float
      confidence: float | None
      phone_box: tuple[float, float, float, float] | None
      is_escalation: bool = False
  ```
- Định dạng nhãn chuẩn: `format_subject_label(track_id: int) -> str` trả về `f"Học sinh #{track_id}"`.
- Khởi tạo `CascadeEngine`:
  ```python
  class CascadeEngine:
      def __init__(
          self,
          profile: CameraProfile = CameraProfile.FRONT_VIEW,
          hold_seconds: float = 3.0,
          phone_conf_thres: float = 0.60,
          single_person_assist: bool = False,
          phone_detect_fn: Callable[...] | None = None,
      ):
  ```
  - **`single_person_assist`:** thay thế cho điều kiện cũ `len(self.seats) == 1`. Được bật `True` khi `room.camera_source == "0"` (chế độ Webcam cá nhân), và `False` với nguồn camera lớp học nhiều người (CCTV / video / RTSP).
    - Khi `single_person_assist=True`: giữ nguyên cơ chế hỗ trợ quét sớm điện thoại giơ ngang mặt trên người lớn nhất (`primary_track_id`) và `required_hits = 1`.
    - Khi `single_person_assist=False`: chạy chuẩn Cascade Mức 0 → Mức 1 → Mức 2 (`required_hits = 2`) cho **tất cả** mọi người được phát hiện trong khung hình.
- Theo dõi chuyển đổi trạng thái theo `track_id`:
  - `self.track_statuses: dict[int, TrackStatus] = {}` lưu trạng thái gần nhất của từng `track_id`.
  - Khi một `track_id` mới xuất hiện với trạng thái `SUSPICIOUS`/`VIOLATION`, hoặc đổi trạng thái so với `old_status`:
    - `is_escalation = STATUS_PRIORITY[new_status] > STATUS_PRIORITY[old_status]` (với track mới xuất hiện, `old_status` mặc định là `TrackStatus.NORMAL`).
    - Cập nhật `self.track_statuses[track_id] = new_status` và thêm `TrackStateEvent` vào danh sách sự kiện trả về.
  - Khi `prune_absent_tracks` xóa các `track_id` vắng mặt quá `30.0s`, đồng thời xóa khóa tương ứng khỏi `self.track_statuses`.
- Truy xuất danh sách đối tượng đang hoạt động cho API & WebSocket:
  - `get_active_tracks(max_absent_sec: float = 2.0) -> list[dict]`:
    - Lọc các track trong `self.pose_tracker.tracks` có `absent_seconds <= max_absent_sec` (độ trễ 2 giây giúp thẻ không bị nhấp nháy khi ByteTrack mất khung 1–2 nhịp).
    - Sắp xếp theo `(-STATUS_PRIORITY[st.status], -st.suspect_seconds, st.track_id)` để `VIOLATION` và `SUSPICIOUS` luôn nổi bật trên đầu.
    - Mỗi phần tử gồm: `track_id`, `subject_label`, `status`, `suspect_seconds` (làm tròn 1 chữ số thập phân), `confidence`.
  - `summarize_tracks(tracks: list[dict]) -> dict[str, int]`: trả về `{"total": ..., "normal": ..., "suspicious": ..., "violation": ...}`.

### 2.4. Lớp phủ Video kiểu STBD-08 (`backend/app/ai/overlay.py`)
- Chữ ký mới:
  ```python
  def render_annotated_frame(
      frame: np.ndarray,
      tracks: dict[int, TrackRuntimeState],
      persons: list[PersonDetection],
  ) -> np.ndarray
  ```
- Xóa toàn bộ vòng lặp vẽ đa giác bàn, `cv2.fillPoly`, `cv2.addWeighted`, và nhãn bàn.
- Với từng `person` trong `persons`:
  - Vẽ khung hình chữ nhật `bbox` với màu theo `TrackStatus`:
    - `NORMAL`: `(80, 200, 80)` (xanh lá)
    - `SUSPICIOUS`: `(0, 190, 255)` (vàng cam)
    - `VIOLATION`: `(40, 40, 240)` (đỏ)
  - Vẽ 5 cạnh khung xương thân trên `(5,6), (5,7), (7,9), (6,8), (8,10)` màu `(255, 220, 0)`.
  - Vẽ 1 đường trục cổ từ trung điểm vai lên mũi màu `(0, 255, 255)`.
  - Vẽ nhãn `ID:{person.track_id} {st_obj.suspect_seconds:.1f}s` phía trên đỉnh `bbox`.
  - Nếu có `last_phone_box`: vẽ khung đỏ dày `3px` kèm nhãn `PHONE {conf*100:.0f}%`.

### 2.5. AI Worker (`backend/app/ai/worker.py`)
- Bỏ hoàn toàn nạp `room.seats`, đồng thời xóa `get_snapshot_frame` và `read_single_frame` vì endpoint `/api/classrooms/{id}/snapshot` đã gỡ bỏ.
- Khi khởi chạy `_run_loop`: tạo `CascadeEngine` với `single_person_assist=(room.camera_source == "0")`.
- Khóa chống ghi trùng ảnh bằng chứng: `self._last_snapshot_ts: dict[tuple[int, str], float]` dùng khóa `(ev.track_id, ev.status.value)` với `SNAPSHOT_COOLDOWN_SEC = 10.0`.
- Tên file ảnh lưu tại `storage/snapshots/`: `room{classroom_id}_track{ev.track_id}_{ts_int}.jpg`.
- Cung cấp `get_active_tracks_payload(classroom_id: int | None = None) -> tuple[list[dict], dict[str, int]]` (bảo vệ bằng `self._lock`).
- Phát sự kiện WebSocket `TRACKS_UPDATED`:
  - Phát ngay khi có `TrackStateEvent`, hoặc khi tập `(track_id, status)` thay đổi, hoặc định kỳ tối thiểu mỗi `0.5s` khi có track đang đếm `suspect_seconds > 0` để cập nhật thanh thời gian mượt trên UI.
  - Gắn cờ `"has_new_violation": True` khi có ít nhất 1 `ViolationLog` mới được lưu trong lượt xử lý đó.

---

## 3. Cơ sở Dữ liệu, Migration & Giao tiếp API / WebSocket

### 3.1. Mô hình Dữ liệu (`backend/app/models/entities.py`)
- **Xóa bảng/model `Seat`.**
- **Bảng `classrooms`:**
  | Cột | Kiểu | Mô tả |
  |---|---|---|
  | `id` | `INTEGER` (PK) | Khóa chính |
  | `name` | `VARCHAR(100)` | Tên phòng học |
  | `camera_source` | `VARCHAR(255)` | `"0"` (webcam), thư mục ảnh, file `.mp4`, hoặc `rtsp://` |
  | `camera_profile` | `VARCHAR(20)` | `"FRONT_VIEW"` hoặc `"REAR_VIEW"` |
  | `frame_skip` | `INTEGER` | Xử lý 1 frame mỗi `frame_skip` frame |
  | `suspicious_hold_sec` | `FLOAT` | Ngưỡng giữ tư thế (giây) để bật Vàng |
  | `phone_conf_thres` | `FLOAT` | Ngưỡng tin cậy YOLOv8n để bật Đỏ |
  | `created_at` | `TIMESTAMP` | Thời điểm tạo |
- **Bảng `violation_logs`:**
  | Cột | Kiểu | Mô tả |
  |---|---|---|
  | `id` | `INTEGER` (PK) | Khóa chính |
  | `classroom_id` | `INTEGER` (FK) | Tham chiếu `classrooms.id` (`ON DELETE CASCADE`) |
  | `track_id` | `INTEGER` (Nullable) | ID theo vết của ByteTrack |
  | `subject_label` | `VARCHAR(50)` | Nhãn hiển thị tại thời điểm ghi nhận (VD: `"Học sinh #14"`) |
  | `level` | `VARCHAR(20)` | `"SUSPICIOUS"` hoặc `"VIOLATION"` |
  | `confidence` | `FLOAT` (Nullable) | Độ tin cậy `cell phone` |
  | `snapshot_url` | `VARCHAR(255)` | Đường dẫn ảnh bằng chứng |
  | `created_at` | `TIMESTAMP` | Thời điểm phát sinh |

### 3.2. Migration Tự động Cho DB Cũ (`backend/app/core/database.py`)
Bổ sung hàm `migrate_legacy_schema(engine)` gọi ngay sau `Base.metadata.create_all(bind=engine)` trong `lifespan`:
1. Kiểm tra bằng `sqlalchemy.inspect(engine)`:
   - Nếu bảng `seats` tồn tại → thực thi `DROP TABLE seats`.
   - Nếu bảng `classrooms` còn cột `grid_rows` hoặc `grid_cols` → thực thi `ALTER TABLE classrooms DROP COLUMN ...`.
   - Nếu bảng `violation_logs` có cột `seat_label` mà chưa có `subject_label`:
     - Thực thi `ALTER TABLE violation_logs RENAME COLUMN seat_label TO subject_label` (hỗ trợ cả PostgreSQL và SQLite ≥ 3.25).
   - Nếu bảng `violation_logs` còn cột `seat_id` → thực thi `ALTER TABLE violation_logs DROP COLUMN seat_id` (hỗ trợ cả PostgreSQL và SQLite ≥ 3.35).
2. Toàn bộ thao tác chạy trong một transaction an toàn, idempotent (chạy nhiều lần không lỗi).

### 3.3. REST API & Schemas (`payloads.py`, `classrooms.py`, `monitoring.py`, `violations.py`)
- **Gỡ bỏ:**
  - `PUT /api/classrooms/{classroom_id}/seats`
  - `GET /api/classrooms/{classroom_id}/snapshot`
  - `SeatItemSchema`, `SeatsBulkUpdateSchema`
- **Cập nhật:**
  - `GET /api/classrooms`, `POST /api/classrooms`, `PUT /api/classrooms/{id}`: dùng `ClassroomResponseSchema` và `ClassroomUpdateSchema` không còn `grid_rows`, `grid_cols`, `seats`.
  - `seed_default_classrooms`: tạo 2 phòng mẫu (`Phòng Demo Webcam (FRONT_VIEW)` và `Phòng A1-310 CCTV (REAR_VIEW)`) không kèm `Seat`.
  - `GET /api/monitoring/status`: trả về `{ "running", "classroom_id", "fps", "tracks", "summary" }`.
  - `GET /api/violations`: trả về danh sách `ViolationLogSchema` với `subject_label` (không còn `seat_id` và `seat_label`).
  - Giữ nguyên `DELETE /api/violations/{id}` và `DELETE /api/violations`.

### 3.4. Giao thức WebSocket (`WS /ws/classrooms/{classroom_id}`)
- **`INITIAL_STATE`:**
  ```json
  {
    "event": "INITIAL_STATE",
    "classroom_id": 2,
    "tracks": [],
    "summary": { "total": 0, "normal": 0, "suspicious": 0, "violation": 0 }
  }
  ```
- **`TRACKS_UPDATED`:**
  ```json
  {
    "event": "TRACKS_UPDATED",
    "classroom_id": 2,
    "tracks": [
      {
        "track_id": 14,
        "subject_label": "Học sinh #14",
        "status": "VIOLATION",
        "suspect_seconds": 3.2,
        "confidence": 0.81
      }
    ],
    "summary": { "total": 12, "normal": 10, "suspicious": 1, "violation": 1 },
    "has_new_violation": true,
    "timestamp": "2026-11-27T15:50:00+00:00"
  }
  ```

---

## 4. Giao diện Frontend Dashboard (`frontend/src/`)

- **Xóa file:** `frontend/src/components/CalibrationModal.tsx`.
- **Cập nhật `frontend/src/types/index.ts`:**
  - Đổi `SeatStatus` → `TrackStatus = "NORMAL" | "SUSPICIOUS" | "VIOLATION"`.
  - Xóa `SeatItem`; bỏ `grid_rows`, `grid_cols`, `seats` khỏi `Classroom`.
  - Thêm `TrackedPerson` và `TrackSummary`.
  - Đổi `ViolationLog.seat_label` → `subject_label`, xóa `seat_id`.
- **Cập nhật `frontend/src/App.tsx`:**
  - **Header:** bỏ nút `"Hiệu chỉnh Bàn học"`, bỏ state `showCalib` và bỏ render `<CalibrationModal />`.
  - **Panel "Theo dõi Học sinh Thời gian thực"** (thay thế "Sơ đồ Chỗ ngồi Thời gian thực"):
    - **Thanh thống kê 4 chỉ số:**
      - `Tổng`: `summary.total` (slate)
      - `Bình thường`: `summary.normal` (emerald)
      - `Nghi ngờ`: `summary.suspicious` (amber)
      - `Vi phạm`: `summary.violation` (rose)
    - **Lưới thẻ Track ID** (`grid-cols-2 sm:grid-cols-3 gap-2.5 max-h-64 overflow-y-auto pr-1`):
      - Mỗi thẻ hiển thị `subject_label` (`Học sinh #14`), badge trạng thái (`NORMAL` / `SUSPICIOUS` / `VIOLATION`), thời gian tích lũy `{suspect_seconds.toFixed(1)}s` kèm thanh tiến trình tỷ lệ so với `selectedRoom.suspicious_hold_sec`, và `{confidence * 100}%` nếu đang `VIOLATION`.
      - Khi `tracks.length === 0`: hiển thị thông báo trạng thái trống gọn gàng (`running ? "Chưa phát hiện học sinh trong khung hình." : "Bấm Bắt đầu Giám sát để nhận diện học sinh."`).
  - **Panel "Nhật ký Cảnh báo & Ảnh Bằng chứng":** hiển thị `{v.subject_label} — {v.level}`, giữ nguyên chức năng Xem ảnh, Xóa lẻ, Xóa tất cả.
  - **Đồng bộ trạng thái:** khi đổi phòng học hoặc bấm Dừng Giám sát, lập tức đặt `tracks = []` và `summary = { total: 0, normal: 0, suspicious: 0, violation: 0 }`. Khi nhận `TRACKS_UPDATED` có `has_new_violation === true`, gọi lại `/api/violations?classroom_id=...`.

---

## 5. Xử lý Lỗi & Trường hợp Biên

1. **Chống nhấp nháy thẻ trên Dashboard:** `get_active_tracks(max_absent_sec=2.0)` giữ thẻ thêm 2 giây nếu ByteTrack tạm thời mất dấu 1–2 frame do bị che khuất, sau đó tự ẩn sạch khi người rời khung hình.
2. **Mất kết nối WebSocket / reload server:** Frontend tự reconnect WebSocket sau 1.5s và đồng bộ lại qua `/api/monitoring/status` mỗi 1.5s; cả hai nguồn đều trả về snapshot `tracks` + `summary` nên không bao giờ lệch dữ liệu.
3. **Phòng đông học sinh (20–30 người như STBD-08):** Danh sách thẻ luôn đẩy `VIOLATION` và `SUSPICIOUS` lên đầu kèm khung cuộn `max-h-64`, tránh vỡ bố cục Dashboard.
4. **Nâng cấp DB cũ an toàn:** `migrate_legacy_schema` tự xử lý cả SQLite lẫn PostgreSQL có sẵn dữ liệu cũ mà không gây lỗi `OperationalError` / `ProgrammingError`.

---

## 6. Kế hoạch Kiểm thử

1. **Xóa** `backend/tests/test_seat_mapper.py`; bổ sung bài kiểm thử `shoulder_metrics` và cập nhật `SeatStatus` → `TrackStatus` (bỏ `seat_id`) trong `backend/tests/test_pose_analyzer.py` và `backend/tests/test_phone_detector.py`.
2. **Cập nhật `backend/tests/test_cascade_engine.py`:**
   - Kiểm thử Cascade đa người không dùng vùng bàn (`single_person_assist=False`): chỉ gọi Level 2 sau khi vượt `hold_seconds`, cần 2 hit để lên `VIOLATION`.
   - Kiểm thử chế độ Webcam đơn người (`single_person_assist=True`): hỗ trợ phát hiện điện thoại giơ ngang mặt, bỏ qua điện thoại thấp dưới vai khi nhìn thẳng, và khôi phục `VIOLATION → NORMAL`.
   - Kiểm thử `get_active_tracks` & `summarize_tracks`: thứ tự ưu tiên, grace period `2.0s`, và tự ẩn khi vắng mặt quá ngưỡng.
3. **Cập nhật `backend/tests/test_api.py`:**
   - Kiểm thử `GET /api/classrooms` không còn `seats`, `grid_rows`, `grid_cols`.
   - Kiểm thử `PUT /api/classrooms/{id}/seats` trả về `404`.
   - Kiểm thử WebSocket `INITIAL_STATE` trả đúng `tracks` và `summary`.
   - Kiểm thử `migrate_legacy_schema` trên một DB SQLite giả lập schema cũ (có bảng `seats`, cột `grid_rows`, `grid_cols`, `seat_id`, `seat_label`) bảo toàn được bản ghi log cũ sang `subject_label`.
   - Kiểm thử xóa 1 bản ghi và xóa tất cả `ViolationLog` kèm file ảnh.
4. **Kiểm thử Frontend & Toàn hệ thống:**
   - Chạy `pytest` ở `backend/` đảm bảo 100% test pass.
   - Chạy `npm run build` ở `frontend/` đảm bảo biên dịch TypeScript & Vite sạch không lỗi.

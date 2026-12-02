# Báo cáo Đánh giá Thực nghiệm Hệ thống (Cập nhật 2026-11-29)

## 1. Đánh giá Mức 2 trên tập kiểm thử độc lập `Class_4` (30 khung hình CCTV, 133 hộp điện thoại)

| Cấu hình mô hình | Precision | Recall | F1-Score | Ghi chú |
|---|---|---|---|---|
| YOLOv8n gốc (COCO `cell phone`) - Toàn ảnh 1280×720 | 0.000 | 0.000 | 0.000 | TP=0, FP=0, FN=133 |
| YOLOv8n gốc (COCO `cell phone`) - Smart ROI Crop (conf=0.25) | 1.000 | 0.023 | 0.044 | TP=3, FP=0, FN=130 |
| YOLOv8n Fine-tuned (`yolov8n_cctv.pt`) - Toàn ảnh 1280×720 | 0.339 | 0.158 | 0.215 | TP=21, FP=41, FN=112 |
| YOLOv8n Fine-tuned (`yolov8n_cctv.pt`) - Smart ROI 320×320 (conf=0.35) | 0.511 | 0.722 | 0.598 | TP=96, FP=92, FN=37 |
| **YOLOv8n Fine-tuned (`yolov8n_cctv.pt`) - Smart ROI 320×320 (conf=0.55)** | **0.762** | **0.579** | **0.658** | **TP=77, FP=24, FN=56** |

*Ghi chú huấn luyện (`runs/cctv_phone_roi_yolov8n/results.csv`, Epoch 10 tốt nhất trên tập ROI val `cctv_roi_crops/val` sinh từ `Class_4`):* Precision = **0.633**, Recall = **0.592**, **mAP@50 = 0.591 (59.1%)**, mAP@50-95 = **0.272 (27.2%)**.

## 2. Đánh giá Tỷ lệ Báo động giả trên bộ âm tính khó `STBD-08` (Đủ 100% 337/337 ROI)

- Trên 80 ảnh kiểm định: 1.256 lượt học sinh → 928 lượt gắn cờ Mức 1 tức thời (**73.89%**).
- Trên 25 ảnh viết bài dày đặc: 368 lượt học sinh → 337 lượt gắn cờ Mức 1 tức thời (**91.58%**).
- Kiểm tra **đủ 337/337** vùng cắt Smart ROI Crop qua Mức 2 (`conf ≥ 0.55` và cả `conf ≥ 0.35`): **0/337 báo động Đỏ giả** (loại trừ **100.00%**, FPR đầu cuối Mức 2 = **0.00%**).

## 3. Hiệu năng CPU theo tải phòng thi đông $N_{susp}$ (End-to-End `imgsz=960`, `k=3`, kèm Overlay + JPEG Q=80)

| $N_{susp}$ | Không giới hạn Mức 2 (FPS / ms) | Có Round-Robin Cap=6 (FPS / ms) |
|---|---|---|
| 0 | 65.8 FPS (15.2 ms) | 65.8 FPS (15.2 ms) |
| 3 | 35.6 FPS (28.1 ms) | 35.6 FPS (28.1 ms) |
| 5 | 27.3 FPS (36.7 ms) | 27.3 FPS (36.7 ms) |
| 10 | 17.2 FPS (58.2 ms) | **24.4 FPS (41.0 ms)** |
| 15 | 12.6 FPS (79.7 ms) | **24.4 FPS (41.0 ms)** |
| 20 | 9.9 FPS (101.2 ms) | **24.4 FPS (41.0 ms)** |

## 4. Độ trễ Uvicorn TCP/IP thật (khi AI Worker đang chạy) & Băng thông MJPEG đa giám thị

- `GET /api/classrooms`: Mean **3.21 ms**, P95 **3.59 ms**
- `GET /api/violations`: Mean **3.46 ms**, P95 **4.03 ms**
- `GET /api/monitoring/status`: Mean **3.98 ms**, P95 **12.91 ms**
- `WS /ws/classrooms/{id}` (Handshake + `INITIAL_STATE`): Mean **4.85 ms**, P95 **8.21 ms**
- Băng thông MJPEG Q=80 (16.1 FPS/giám thị): **1 giám thị = 19.60 Mbps**, **3 giám thị = 58.27 Mbps**, **5 giám thị = 95.39 Mbps** (tiệm cận 100 Mbps Fast Ethernet → yêu cầu Gigabit LAN hoặc WebRTC/H.264 khi mở rộng).

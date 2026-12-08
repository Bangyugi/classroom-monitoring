from __future__ import annotations

import random
import shutil
from pathlib import Path
import cv2
from ultralytics import YOLO


def _box_ioa(inner: tuple[float, float, float, float], crop: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(inner[0], crop[0]), max(inner[1], crop[1])
    ix2, iy2 = min(inner[2], crop[2]), min(inner[3], crop[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def build_roi_crop_dataset(
    src_root: Path,
    dst_root: Path,
    crop_size: int = 320,
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    if dst_root.exists():
        shutil.rmtree(dst_root)

    for split in ("train", "val"):
        src_img_dir = src_root / split / "images"
        src_lbl_dir = src_root / split / "labels"
        dst_img_dir = dst_root / split / "images"
        dst_lbl_dir = dst_root / split / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(src_img_dir.glob("*.jpg")):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            h, w = frame.shape[:2]
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            gt_boxes: list[tuple[float, float, float, float]] = []
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) == 5:
                        cx, cy, bw, bh = [float(x) for x in parts[1:]]
                        gt_boxes.append(
                            (
                                (cx - bw / 2.0) * w,
                                (cy - bh / 2.0) * h,
                                (cx + bw / 2.0) * w,
                                (cy + bh / 2.0) * h,
                            )
                        )

            c_w = min(crop_size, w)
            c_h = min(crop_size, h)
            half_w = c_w // 2
            half_h = c_h // 2

            # Positive crops centered with jitter around each GT phone box
            for idx, (gx1, gy1, gx2, gy2) in enumerate(gt_boxes):
                bcx = (gx1 + gx2) * 0.5
                bcy = (gy1 + gy2) * 0.5
                if split == "train":
                    jx = rng.uniform(-0.28 * c_w, 0.28 * c_w)
                    jy = rng.uniform(-0.28 * c_h, 0.28 * c_h)
                else:
                    jx, jy = 0.0, 0.0

                rx1 = int(round(min(max(0.0, bcx + jx - half_w), w - c_w)))
                ry1 = int(round(min(max(0.0, bcy + jy - half_h), h - c_h)))
                rx2 = rx1 + c_w
                ry2 = ry1 + c_h

                # Ensure target box stays inside crop
                if gx1 < rx1:
                    rx1 = max(0, int(gx1) - 8)
                    rx2 = min(w, rx1 + c_w)
                if gx2 > rx2:
                    rx2 = min(w, int(gx2) + 8)
                    rx1 = max(0, rx2 - c_w)
                if gy1 < ry1:
                    ry1 = max(0, int(gy1) - 8)
                    ry2 = min(h, ry1 + c_h)
                if gy2 > ry2:
                    ry2 = min(h, int(gy2) + 8)
                    ry1 = max(0, ry2 - c_h)

                crop = frame[ry1:ry2, rx1:rx2]
                ch, cw = crop.shape[:2]
                if ch < 32 or cw < 32:
                    continue

                yolo_lines: list[str] = []
                for bx1, by1, bx2, by2 in gt_boxes:
                    if _box_ioa((bx1, by1, bx2, by2), (rx1, ry1, rx2, ry2)) >= 0.60:
                        nx1 = max(0.0, bx1 - rx1)
                        ny1 = max(0.0, by1 - ry1)
                        nx2 = min(float(cw), bx2 - rx1)
                        ny2 = min(float(ch), by2 - ry1)
                        ncx = ((nx1 + nx2) * 0.5) / cw
                        ncy = ((ny1 + ny2) * 0.5) / ch
                        nbw = (nx2 - nx1) / cw
                        nbh = (ny2 - ny1) / ch
                        if nbw > 0.01 and nbh > 0.01:
                            yolo_lines.append(f"0 {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f}")

                if not yolo_lines:
                    continue

                out_stem = f"{img_path.stem}_pos{idx}"
                cv2.imwrite(str(dst_img_dir / f"{out_stem}.jpg"), crop)
                (dst_lbl_dir / f"{out_stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

            # Add up to 3 hard-negative desk/shirt/classroom crops per train frame (no phone overlap)
            if split == "train" and w > c_w and h > c_h:
                neg_added = 0
                for _ in range(30):
                    if neg_added >= 3:
                        break
                    nx1 = rng.randint(0, w - c_w)
                    ny1 = rng.randint(int(0.15 * (h - c_h)), h - c_h)
                    nx2, ny2 = nx1 + c_w, ny1 + c_h
                    if all(_box_ioa(b, (nx1, ny1, nx2, ny2)) == 0.0 for b in gt_boxes):
                        neg_crop = frame[ny1:ny2, nx1:nx2]
                        out_stem = f"{img_path.stem}_neg{neg_added}"
                        cv2.imwrite(str(dst_img_dir / f"{out_stem}.jpg"), neg_crop)
                        (dst_lbl_dir / f"{out_stem}.txt").write_text("", encoding="utf-8")
                        neg_added += 1

    data_yaml = dst_root / "data.yaml"
    data_yaml.write_text(
        f"path: {dst_root.resolve()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "nc: 1\n"
        "names:\n"
        "  - cell_phone\n",
        encoding="utf-8",
    )
    return data_yaml


def finetune_cctv_phone_detector(
    base_model: str = "yolov8s.pt",
    epochs: int = 15,
    imgsz: int = 320,
    crop_size: int = 320,
) -> Path:
    root = Path(__file__).resolve().parents[2]
    src_root = root / "datasets" / "processed" / "cctv_by_room"
    dst_root = root / "datasets" / "processed" / "cctv_roi_crops"
    model_stem = Path(base_model).stem
    out_weights = root / "storage" / "models" / f"{model_stem}_cctv.pt"
    out_weights.parent.mkdir(parents=True, exist_ok=True)

    data_yaml = build_roi_crop_dataset(src_root, dst_root, crop_size=crop_size)
    model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        workers=0,
        patience=6,
        cos_lr=True,
        close_mosaic=4,
        project=str(root / "runs"),
        name=f"cctv_phone_roi_{model_stem}",
        exist_ok=True,
        verbose=True,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, out_weights)
    return out_weights


if __name__ == "__main__":
    saved = finetune_cctv_phone_detector()
    print(f"Saved fine-tuned ROI weights to: {saved}")

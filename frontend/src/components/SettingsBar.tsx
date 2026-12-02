import React, { useEffect, useRef, useState } from "react";
import { Check, X } from "lucide-react";
import { Classroom } from "../types";

interface SettingsBarProps {
  room: Classroom;
  savedNotice: boolean;
  onUpdate: (patch: Partial<Classroom>) => void;
  onClose: () => void;
}

export const SettingsBar: React.FC<SettingsBarProps> = ({
  room,
  savedNotice,
  onUpdate,
  onClose,
}) => {
  const [holdSec, setHoldSec] = useState<number>(room.suspicious_hold_sec);
  const [confThres, setConfThres] = useState<number>(room.phone_conf_thres);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    setHoldSec(room.suspicious_hold_sec);
    setConfThres(room.phone_conf_thres);
  }, [room.id, room.suspicious_hold_sec, room.phone_conf_thres]);

  useEffect(() => {
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
    };
  }, []);

  const scheduleUpdate = (patch: Partial<Classroom>) => {
    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => {
      onUpdate(patch);
    }, 220);
  };

  const handleHoldChange = (val: number) => {
    if (Number.isNaN(val) || val < 0.5 || val > 15) return;
    setHoldSec(val);
    scheduleUpdate({ suspicious_hold_sec: val });
  };

  const handleConfChange = (val: number) => {
    if (Number.isNaN(val) || val < 0.15 || val > 0.95) return;
    setConfThres(val);
    scheduleUpdate({ phone_conf_thres: val });
  };

  const confPercent = Math.round(confThres * 100);

  return (
    <div className="bg-surface border-b border-line">
      <div className="max-w-[1600px] mx-auto px-4 sm:px-6 py-4">
        <div className="flex items-center justify-between gap-4 mb-3">
          <div className="flex items-center gap-3">
            <h2 className="text-[13px] font-semibold text-ink">
              Tham số nhận diện cho {room.name}
            </h2>
            {savedNotice && (
              <span className="inline-flex items-center gap-1 text-[12px] font-medium text-status-ok bg-status-ok-soft border border-status-ok-border rounded px-2 py-0.5">
                <Check className="w-3 h-3" strokeWidth={2.2} />
                Đã áp dụng
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Đóng bảng cấu hình"
            className="p-1 rounded-md text-ink-muted hover:text-ink hover:bg-canvas transition-colors"
          >
            <X className="w-4 h-4" strokeWidth={1.75} />
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {/* Suspicious hold duration */}
          <div className="bg-surface-subtle border border-line rounded-lg p-3.5">
            <div className="flex items-center justify-between gap-2 mb-2">
              <label htmlFor="hold-sec-input" className="text-[13px] font-medium text-ink-secondary">
                Thời gian giữ tư thế nghi ngờ
              </label>
              <div className="flex items-center gap-1">
                <input
                  id="hold-sec-input"
                  type="number"
                  step="0.5"
                  min="0.5"
                  max="15"
                  value={holdSec}
                  onChange={(e) => handleHoldChange(Number(e.target.value))}
                  className="w-16 bg-surface border border-line-strong rounded px-2 py-1 text-[13px] font-semibold text-right text-ink tabular-nums"
                />
                <span className="text-[12px] text-ink-muted">giây</span>
              </div>
            </div>
            <input
              type="range"
              min="0.5"
              max="15"
              step="0.5"
              value={holdSec}
              aria-label="Thanh trượt thời gian giữ tư thế"
              onChange={(e) => handleHoldChange(Number(e.target.value))}
              className="w-full control-slider"
            />
            <p className="text-[12px] text-ink-muted mt-1.5">
              Thời gian cúi đầu liên tục trước khi chuyển sang mức Nghi ngờ.
            </p>
          </div>

          {/* Phone confidence threshold */}
          <div className="bg-surface-subtle border border-line rounded-lg p-3.5">
            <div className="flex items-center justify-between gap-2 mb-2">
              <label htmlFor="conf-thres-input" className="text-[13px] font-medium text-ink-secondary">
                Ngưỡng xác nhận điện thoại
              </label>
              <div className="flex items-center gap-1">
                <input
                  id="conf-thres-input"
                  type="number"
                  step="0.05"
                  min="0.15"
                  max="0.95"
                  value={confThres}
                  onChange={(e) => handleConfChange(Number(e.target.value))}
                  className="w-16 bg-surface border border-line-strong rounded px-2 py-1 text-[13px] font-semibold text-right text-ink tabular-nums"
                />
                <span className="text-[12px] text-ink-muted tabular-nums">({confPercent}%)</span>
              </div>
            </div>
            <input
              type="range"
              min="0.15"
              max="0.95"
              step="0.05"
              value={confThres}
              aria-label="Thanh trượt ngưỡng xác nhận điện thoại"
              onChange={(e) => handleConfChange(Number(e.target.value))}
              className="w-full control-slider"
            />
            <p className="text-[12px] text-ink-muted mt-1.5">
              Độ tin cậy tối thiểu để xác nhận mức Vi phạm và lưu ảnh bằng chứng.
            </p>
          </div>

          {/* Camera profile & source summary */}
          <div className="bg-surface-subtle border border-line rounded-lg p-3.5 flex flex-col justify-between">
            <div>
              <div className="text-[13px] font-medium text-ink-secondary mb-2">
                Góc lắp đặt camera
              </div>
              <div className="inline-flex rounded-md border border-line-strong bg-surface p-0.5">
                <button
                  type="button"
                  onClick={() => onUpdate({ camera_profile: "FRONT_VIEW" })}
                  className={`px-3 py-1 rounded text-[12px] font-medium transition-colors ${
                    room.camera_profile === "FRONT_VIEW"
                      ? "bg-brand text-white"
                      : "text-ink-secondary hover:bg-canvas"
                  }`}
                >
                  Góc trước bục giảng
                </button>
                <button
                  type="button"
                  onClick={() => onUpdate({ camera_profile: "REAR_VIEW" })}
                  className={`px-3 py-1 rounded text-[12px] font-medium transition-colors ${
                    room.camera_profile === "REAR_VIEW"
                      ? "bg-brand text-white"
                      : "text-ink-secondary hover:bg-canvas"
                  }`}
                >
                  Góc sau lớp học
                </button>
              </div>
            </div>
            <p className="text-[12px] text-ink-muted mt-2 truncate" title={room.camera_source}>
              Nguồn hình: <span className="text-ink-secondary font-medium">{room.camera_source}</span>
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

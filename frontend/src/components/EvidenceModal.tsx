import React, { useEffect } from "react";
import { ChevronLeft, ChevronRight, Clock, Trash2, X } from "lucide-react";
import { ViolationLog } from "../types";

interface EvidenceModalProps {
  violation: ViolationLog;
  allWithSnapshots: ViolationLog[];
  onClose: () => void;
  onSelect: (violation: ViolationLog) => void;
  onDelete: (violation: ViolationLog) => void;
}

export const EvidenceModal: React.FC<EvidenceModalProps> = ({
  violation,
  allWithSnapshots,
  onClose,
  onSelect,
  onDelete,
}) => {
  const currentIndex = allWithSnapshots.findIndex((item) => item.id === violation.id);
  const hasPrev = currentIndex > 0;
  const hasNext = currentIndex >= 0 && currentIndex < allWithSnapshots.length - 1;

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft" && hasPrev) {
        onSelect(allWithSnapshots[currentIndex - 1]);
      } else if (e.key === "ArrowRight" && hasNext) {
        onSelect(allWithSnapshots[currentIndex + 1]);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [allWithSnapshots, currentIndex, hasNext, hasPrev, onClose, onSelect]);

  const timestamp = new Date(violation.created_at).toLocaleString("vi-VN");
  const isViolation = violation.level === "VIOLATION";

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Ảnh bằng chứng ${violation.subject_label}`}
      onClick={onClose}
      className="fixed inset-0 z-50 bg-viewport/85 flex items-center justify-center p-4 sm:p-6"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-4xl bg-surface rounded-lg border border-line overflow-hidden flex flex-col"
      >
        {/* Top bar */}
        <div className="px-4 py-3 border-b border-line flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <span className="text-[14px] font-semibold text-ink truncate">
              {violation.subject_label}
            </span>
            <span
              className={`text-[11px] font-medium px-2 py-0.5 rounded border ${
                isViolation
                  ? "text-status-alert bg-status-alert-soft border-status-alert-border"
                  : "text-status-warn bg-status-warn-soft border-status-warn-border"
              }`}
            >
              {isViolation ? "Vi phạm" : "Nghi ngờ"}
            </span>
            {violation.confidence !== null && (
              <span className="text-[12px] text-ink-muted tabular-nums">
                Tin cậy {Math.round(violation.confidence * 100)}%
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            {allWithSnapshots.length > 1 && (
              <div className="flex items-center gap-1 mr-2">
                <button
                  type="button"
                  disabled={!hasPrev}
                  onClick={() => hasPrev && onSelect(allWithSnapshots[currentIndex - 1])}
                  aria-label="Ảnh trước"
                  className="p-1.5 rounded border border-line text-ink-secondary hover:bg-canvas disabled:opacity-35 transition-colors"
                >
                  <ChevronLeft className="w-4 h-4" strokeWidth={1.75} />
                </button>
                <span className="text-[12px] text-ink-muted tabular-nums px-1.5">
                  {currentIndex + 1} / {allWithSnapshots.length}
                </span>
                <button
                  type="button"
                  disabled={!hasNext}
                  onClick={() => hasNext && onSelect(allWithSnapshots[currentIndex + 1])}
                  aria-label="Ảnh tiếp theo"
                  className="p-1.5 rounded border border-line text-ink-secondary hover:bg-canvas disabled:opacity-35 transition-colors"
                >
                  <ChevronRight className="w-4 h-4" strokeWidth={1.75} />
                </button>
              </div>
            )}

            <button
              type="button"
              onClick={onClose}
              aria-label="Đóng cửa sổ xem ảnh"
              className="p-1.5 rounded text-ink-muted hover:text-ink hover:bg-canvas transition-colors"
            >
              <X className="w-4 h-4" strokeWidth={1.75} />
            </button>
          </div>
        </div>

        {/* Image Stage */}
        <div className="bg-viewport flex items-center justify-center max-h-[70vh] overflow-hidden">
          {violation.snapshot_url && (
            <img
              src={violation.snapshot_url}
              alt={`Bằng chứng vi phạm của ${violation.subject_label}`}
              className="max-w-full max-h-[70vh] object-contain"
            />
          )}
        </div>

        {/* Footer */}
        <div className="px-4 py-2.5 border-t border-line bg-surface-subtle flex items-center justify-between gap-3">
          <div className="inline-flex items-center gap-1.5 text-[12px] text-ink-muted tabular-nums">
            <Clock className="w-3.5 h-3.5" strokeWidth={1.75} />
            <span>Ghi nhận lúc {timestamp}</span>
          </div>

          <button
            type="button"
            onClick={() => onDelete(violation)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[12px] font-medium text-status-alert hover:bg-status-alert-soft transition-colors"
          >
            <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} />
            <span>Xoá bản ghi này</span>
          </button>
        </div>
      </div>
    </div>
  );
};

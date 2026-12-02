import React, { useMemo, useState } from "react";
import { Clock, Eye, Image as ImageIcon, ShieldAlert, Trash2 } from "lucide-react";
import { TrackStatus, ViolationLog } from "../types";

interface ViolationLogPanelProps {
  violations: ViolationLog[];
  onPreview: (violation: ViolationLog) => void;
  onDeleteOne: (violation: ViolationLog) => void;
  onClearAll: () => void;
}

type FilterMode = "ALL" | "VIOLATION" | "SUSPICIOUS";

const LEVEL_BADGE: Record<TrackStatus, { label: string; className: string }> = {
  VIOLATION: {
    label: "Vi phạm",
    className: "text-status-alert bg-status-alert-soft border-status-alert-border",
  },
  SUSPICIOUS: {
    label: "Nghi ngờ",
    className: "text-status-warn bg-status-warn-soft border-status-warn-border",
  },
  NORMAL: {
    label: "Bình thường",
    className: "text-status-ok bg-status-ok-soft border-status-ok-border",
  },
};

function formatTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleTimeString("vi-VN", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export const ViolationLogPanel: React.FC<ViolationLogPanelProps> = ({
  violations,
  onPreview,
  onDeleteOne,
  onClearAll,
}) => {
  const [filter, setFilter] = useState<FilterMode>("ALL");
  const [confirmClear, setConfirmClear] = useState(false);

  const counts = useMemo(() => {
    let violation = 0;
    let suspicious = 0;
    for (const v of violations) {
      if (v.level === "VIOLATION") violation++;
      else if (v.level === "SUSPICIOUS") suspicious++;
    }
    return { all: violations.length, violation, suspicious };
  }, [violations]);

  const filtered = useMemo(() => {
    if (filter === "ALL") return violations;
    return violations.filter((v) => v.level === filter);
  }, [violations, filter]);

  const handleConfirmClear = () => {
    onClearAll();
    setConfirmClear(false);
  };

  return (
    <section
      aria-label="Nhật ký cảnh báo và ảnh bằng chứng"
      className="bg-surface border border-line rounded-lg flex-1 flex flex-col overflow-hidden min-h-[280px]"
    >
      {/* Header */}
      <div className="px-4 py-3 border-b border-line flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <ShieldAlert className="w-4 h-4 text-ink-muted shrink-0" strokeWidth={1.75} />
          <h2 className="text-[14px] font-semibold text-ink truncate">
            Nhật ký cảnh báo
          </h2>
        </div>

        {violations.length > 0 && (
          <div className="shrink-0">
            {confirmClear ? (
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={handleConfirmClear}
                  className="px-2 py-1 rounded bg-status-alert hover:bg-[#991B1B] text-white text-[12px] font-medium transition-colors"
                >
                  Xác nhận xoá
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmClear(false)}
                  className="px-2 py-1 rounded bg-surface-subtle hover:bg-canvas border border-line-strong text-ink-secondary text-[12px] font-medium transition-colors"
                >
                  Huỷ
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmClear(true)}
                className="text-[12px] font-medium text-ink-muted hover:text-status-alert transition-colors px-2 py-1 rounded hover:bg-status-alert-soft"
              >
                Xoá tất cả
              </button>
            )}
          </div>
        )}
      </div>

      {/* Filter Bar */}
      <div className="px-3 py-2 border-b border-line bg-surface-subtle flex items-center gap-1">
        {(
          [
            { key: "ALL", label: "Tất cả", count: counts.all },
            { key: "VIOLATION", label: "Vi phạm", count: counts.violation },
            { key: "SUSPICIOUS", label: "Nghi ngờ", count: counts.suspicious },
          ] as const
        ).map((tab) => {
          const active = filter === tab.key;
          return (
            <button
              key={tab.key}
              type="button"
              onClick={() => setFilter(tab.key)}
              className={`px-2.5 py-1 rounded text-[12px] font-medium transition-colors inline-flex items-center gap-1.5 ${
                active
                  ? "bg-surface text-ink border border-line-strong"
                  : "text-ink-muted hover:text-ink hover:bg-surface/60 border border-transparent"
              }`}
            >
              <span>{tab.label}</span>
              <span className="text-[11px] text-ink-muted tabular-nums">{tab.count}</span>
            </button>
          );
        })}
      </div>

      {/* Log Rows */}
      <div className="p-3 flex-1 overflow-y-auto panel-scroll max-h-[340px]">
        {filtered.length === 0 ? (
          <div className="py-10 px-4 text-center">
            <p className="text-[13px] font-medium text-ink-secondary">
              {violations.length === 0
                ? "Chưa ghi nhận cảnh báo nào"
                : "Không có mục nào khớp bộ lọc"}
            </p>
            <p className="text-[12px] text-ink-muted mt-1">
              {violations.length === 0
                ? "Các sự kiện vi phạm kèm ảnh bằng chứng sẽ xuất hiện tự động tại đây."
                : "Chọn bộ lọc khác để xem lại toàn bộ nhật ký."}
            </p>
          </div>
        ) : (
          <div className="divide-y divide-line">
            {filtered.map((v) => {
              const badge = LEVEL_BADGE[v.level] ?? LEVEL_BADGE.SUSPICIOUS;
              return (
                <div
                  key={v.id}
                  className="py-2.5 first:pt-0.5 last:pb-0.5 flex items-center gap-3 group"
                >
                  {/* Snapshot Thumbnail */}
                  {v.snapshot_url ? (
                    <button
                      type="button"
                      onClick={() => onPreview(v)}
                      title="Mở ảnh bằng chứng"
                      className="relative w-14 h-10 rounded bg-viewport border border-line overflow-hidden shrink-0 group/thumb"
                    >
                      <img
                        src={v.snapshot_url}
                        alt={`Ảnh bằng chứng ${v.subject_label}`}
                        loading="lazy"
                        className="w-full h-full object-cover"
                      />
                      <span className="absolute inset-0 bg-viewport/50 opacity-0 group-hover/thumb:opacity-100 transition-opacity flex items-center justify-center text-white">
                        <Eye className="w-3.5 h-3.5" strokeWidth={2} />
                      </span>
                    </button>
                  ) : (
                    <div
                      className="w-14 h-10 rounded bg-surface-subtle border border-line flex items-center justify-center text-ink-muted/60 shrink-0"
                      aria-hidden="true"
                    >
                      <ImageIcon className="w-4 h-4" strokeWidth={1.5} />
                    </div>
                  )}

                  {/* Details */}
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="text-[13px] font-semibold text-ink truncate">
                        {v.subject_label}
                      </span>
                      <span
                        className={`text-[11px] font-medium px-1.5 py-0.5 rounded border shrink-0 ${badge.className}`}
                      >
                        {badge.label}
                      </span>
                    </div>

                    <div className="mt-1 flex items-center gap-3 text-[12px] text-ink-muted tabular-nums">
                      <span className="inline-flex items-center gap-1">
                        <Clock className="w-3 h-3" strokeWidth={1.75} />
                        {formatTime(v.created_at)}
                      </span>
                      {v.confidence !== null && (
                        <span>Tin cậy {Math.round(v.confidence * 100)}%</span>
                      )}
                    </div>
                  </div>

                  {/* Actions */}
                  <div className="flex items-center gap-1 shrink-0">
                    {v.snapshot_url && (
                      <button
                        type="button"
                        onClick={() => onPreview(v)}
                        className="px-2 py-1 rounded text-[12px] font-medium text-brand hover:bg-brand-soft transition-colors"
                      >
                        Xem ảnh
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => onDeleteOne(v)}
                      title="Xoá cảnh báo và ảnh này"
                      aria-label={`Xoá cảnh báo của ${v.subject_label}`}
                      className="p-1.5 rounded text-ink-muted hover:text-status-alert hover:bg-status-alert-soft transition-colors"
                    >
                      <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
};

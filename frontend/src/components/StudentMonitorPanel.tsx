import React, { useMemo } from "react";
import { Users } from "lucide-react";
import { TrackedPerson, TrackStatus } from "../types";

interface StudentMonitorPanelProps {
  tracks: TrackedPerson[];
  running: boolean;
  holdSec: number;
}

const STATUS_PRIORITY: Record<TrackStatus, number> = {
  VIOLATION: 0,
  SUSPICIOUS: 1,
  NORMAL: 2,
};

const STATUS_META: Record<
  TrackStatus,
  {
    label: string;
    rowClass: string;
    badgeClass: string;
    dotClass: string;
    barClass: string;
  }
> = {
  NORMAL: {
    label: "Bình thường",
    rowClass: "bg-surface border-line border-l-[3px] border-l-[#16A34A]",
    badgeClass: "text-status-ok bg-status-ok-soft border-status-ok-border",
    dotClass: "bg-[#16A34A]",
    barClass: "bg-[#16A34A]",
  },
  SUSPICIOUS: {
    label: "Nghi ngờ",
    rowClass: "bg-status-warn-soft/70 border-status-warn-border border-l-[3px] border-l-[#D97706]",
    badgeClass: "text-status-warn bg-status-warn-soft border-status-warn-border",
    dotClass: "bg-[#D97706]",
    barClass: "bg-[#D97706]",
  },
  VIOLATION: {
    label: "Vi phạm",
    rowClass: "bg-status-alert-soft/80 border-status-alert-border border-l-[3px] border-l-[#DC2626]",
    badgeClass: "text-status-alert bg-status-alert-soft border-status-alert-border",
    dotClass: "bg-[#DC2626]",
    barClass: "bg-[#DC2626]",
  },
};

export const StudentMonitorPanel: React.FC<StudentMonitorPanelProps> = ({
  tracks,
  running,
  holdSec,
}) => {
  const sortedTracks = useMemo(() => {
    return [...tracks].sort((a, b) => {
      const pDiff = STATUS_PRIORITY[a.status] - STATUS_PRIORITY[b.status];
      if (pDiff !== 0) return pDiff;
      if (b.suspect_seconds !== a.suspect_seconds) {
        return b.suspect_seconds - a.suspect_seconds;
      }
      return a.track_id - b.track_id;
    });
  }, [tracks]);

  return (
    <section
      aria-label="Trạng thái học sinh thời gian thực"
      className="bg-surface border border-line rounded-lg flex flex-col overflow-hidden"
    >
      <div className="px-4 py-3 border-b border-line flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Users className="w-4 h-4 text-ink-muted" strokeWidth={1.75} />
          <h2 className="text-[14px] font-semibold text-ink">Theo dõi học sinh</h2>
        </div>
        <span className="text-[12px] font-medium text-ink-muted tabular-nums">
          {tracks.length} đối tượng
        </span>
      </div>

      <div className="p-3">
        {sortedTracks.length === 0 ? (
          <div className="py-8 px-4 text-center rounded-md bg-surface-subtle border border-dashed border-line-strong">
            <p className="text-[13px] font-medium text-ink-secondary">
              {running ? "Chưa phát hiện học sinh trong khung hình" : "Chưa có dữ liệu theo dõi"}
            </p>
            <p className="text-[12px] text-ink-muted mt-1">
              {running
                ? "Hệ thống sẽ tự động cập nhật khi có người xuất hiện trước camera."
                : "Bắt đầu giám sát để hiển thị trạng thái từng vị trí theo thời gian thực."}
            </p>
          </div>
        ) : (
          <div className="space-y-2 max-h-[270px] overflow-y-auto panel-scroll pr-1">
            {sortedTracks.map((track) => {
              const meta = STATUS_META[track.status];
              const pct = Math.min(
                100,
                Math.round((track.suspect_seconds / Math.max(0.5, holdSec)) * 100)
              );

              return (
                <div
                  key={track.track_id}
                  className={`rounded-md border px-3 py-2.5 transition-colors ${meta.rowClass}`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className={`w-2 h-2 rounded-full shrink-0 ${meta.dotClass}`} />
                      <span className="text-[13px] font-semibold text-ink truncate">
                        {track.subject_label}
                      </span>
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      {track.status === "VIOLATION" && track.confidence !== null && (
                        <span className="text-[11px] font-semibold text-status-alert tabular-nums">
                          {Math.round(track.confidence * 100)}%
                        </span>
                      )}
                      <span
                        className={`text-[11px] font-medium px-2 py-0.5 rounded border ${meta.badgeClass}`}
                      >
                        {meta.label}
                      </span>
                    </div>
                  </div>

                  <div className="mt-2 flex items-center gap-2.5">
                    <div className="flex-1 h-1.5 bg-canvas rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-200 ${meta.barClass}`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <span className="text-[11px] text-ink-muted tabular-nums shrink-0">
                      {track.suspect_seconds.toFixed(1)}s / {holdSec.toFixed(1)}s
                    </span>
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

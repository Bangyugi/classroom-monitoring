import React from "react";
import { ChevronDown, Play, SlidersHorizontal, Square, Video } from "lucide-react";
import { Classroom } from "../types";

interface TopBarProps {
  classrooms: Classroom[];
  selectedRoom: Classroom | null;
  running: boolean;
  wsConnected: boolean;
  settingsOpen: boolean;
  onSelectRoom: (room: Classroom) => void;
  onToggleSettings: () => void;
  onToggleMonitoring: () => void;
}

const PROFILE_LABEL: Record<Classroom["camera_profile"], string> = {
  FRONT_VIEW: "Góc trước",
  REAR_VIEW: "Góc sau",
};

export const TopBar: React.FC<TopBarProps> = ({
  classrooms,
  selectedRoom,
  running,
  wsConnected,
  settingsOpen,
  onSelectRoom,
  onToggleSettings,
  onToggleMonitoring,
}) => {
  return (
    <header className="sticky top-0 z-30 bg-surface border-b border-line">
      <div className="max-w-[1600px] mx-auto px-4 sm:px-6 min-h-[60px] py-2.5 flex flex-wrap items-center justify-between gap-3">
        {/* Left: Brand + Classroom Switcher */}
        <div className="flex flex-wrap items-center gap-3 sm:gap-4 min-w-0">
          <div className="flex items-center gap-2.5">
            <div
              className="w-8 h-8 rounded-md bg-brand text-white flex items-center justify-center shrink-0"
              aria-hidden="true"
            >
              <Video className="w-4 h-4" strokeWidth={2} />
            </div>
            <div className="leading-tight">
              <h1 className="text-[15px] font-semibold tracking-[-0.01em] text-ink">
                Giám sát lớp học
              </h1>
              <p className="text-[12px] text-ink-muted hidden sm:block">
                Phát hiện hành vi sử dụng điện thoại
              </p>
            </div>
          </div>

          <div className="h-5 w-px bg-line hidden sm:block" aria-hidden="true" />

          {/* Room Selector */}
          <div className="relative">
            <label htmlFor="classroom-select" className="sr-only">
              Chọn phòng học
            </label>
            <select
              id="classroom-select"
              value={selectedRoom?.id ?? ""}
              onChange={(e) => {
                const found = classrooms.find((c) => c.id === Number(e.target.value));
                if (found) onSelectRoom(found);
              }}
              disabled={classrooms.length === 0}
              className="appearance-none bg-surface-subtle hover:bg-canvas border border-line-strong rounded-md pl-3 pr-9 py-1.5 text-[13px] font-medium text-ink transition-colors cursor-pointer disabled:opacity-50 max-w-[260px] sm:max-w-[320px] truncate"
            >
              {classrooms.length === 0 ? (
                <option value="">Đang tải phòng học...</option>
              ) : (
                classrooms.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name} ({PROFILE_LABEL[c.camera_profile]})
                  </option>
                ))
              )}
            </select>
            <ChevronDown
              className="w-4 h-4 text-ink-muted pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2"
              strokeWidth={1.75}
            />
          </div>
        </div>

        {/* Right: Connection indicator, Settings toggle, Primary CTA */}
        <div className="flex items-center gap-2.5">
          <div
            className="hidden md:flex items-center gap-2 px-2.5 py-1.5 rounded-md bg-surface-subtle border border-line text-[12px] text-ink-muted"
            title={wsConnected ? "Kết nối sự kiện thời gian thực ổn định" : "Đang kết nối lại máy chủ"}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                wsConnected ? "bg-[#16A34A]" : "bg-[#94A3B8]"
              }`}
            />
            <span>{wsConnected ? "Đã kết nối" : "Đang kết nối"}</span>
          </div>

          <button
            type="button"
            onClick={onToggleSettings}
            disabled={!selectedRoom}
            aria-expanded={settingsOpen}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border text-[13px] font-medium transition-colors disabled:opacity-50 ${
              settingsOpen
                ? "bg-brand-soft border-brand-border text-brand"
                : "bg-surface border-line-strong text-ink-secondary hover:bg-surface-subtle"
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" strokeWidth={1.85} />
            <span>Cấu hình</span>
          </button>

          <button
            type="button"
            onClick={onToggleMonitoring}
            disabled={!selectedRoom}
            className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md text-[13px] font-semibold text-white transition-colors disabled:opacity-50 ${
              running
                ? "bg-status-alert hover:bg-[#991B1B]"
                : "bg-brand hover:bg-brand-hover"
            }`}
          >
            {running ? (
              <>
                <Square className="w-3.5 h-3.5 fill-current" />
                <span>Dừng giám sát</span>
              </>
            ) : (
              <>
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>Bắt đầu giám sát</span>
              </>
            )}
          </button>
        </div>
      </div>
    </header>
  );
};

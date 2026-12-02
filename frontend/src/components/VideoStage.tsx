import React from "react";
import { Camera, Maximize2, Play, VideoOff } from "lucide-react";
import { Classroom, TrackSummary } from "../types";

interface VideoStageProps {
  room: Classroom | null;
  running: boolean;
  fps: number;
  streamRetry: number;
  summary: TrackSummary;
  onRetryStream: () => void;
  onStartMonitoring: () => void;
}

export const VideoStage: React.FC<VideoStageProps> = ({
  room,
  running,
  fps,
  streamRetry,
  summary,
  onRetryStream,
  onStartMonitoring,
}) => {
  const stageRef = React.useRef<HTMLDivElement | null>(null);

  const handleFullscreen = () => {
    const el = stageRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else if (el.requestFullscreen) {
      el.requestFullscreen().catch(() => {});
    }
  };

  return (
    <section
      aria-label="Luồng camera trực tiếp"
      className="bg-surface border border-line rounded-lg overflow-hidden flex flex-col"
    >
      {/* Optical Instrument Header Bar */}
      <div className="bg-viewport-bar text-white px-4 py-2.5 flex items-center justify-between gap-3 border-b border-white/10">
        <div className="flex items-center gap-2.5 min-w-0">
          <Camera className="w-4 h-4 text-white/70 shrink-0" strokeWidth={1.75} />
          <span className="text-[13px] font-medium text-white truncate">
            {room ? room.name : "Chưa chọn phòng học"}
          </span>
          {room && (
            <span className="hidden sm:inline-flex items-center px-2 py-0.5 rounded bg-white/10 text-[11px] font-medium text-white/80 shrink-0">
              {room.camera_profile === "FRONT_VIEW" ? "Góc trước" : "Góc sau"}
            </span>
          )}
        </div>

        <div className="flex items-center gap-3 shrink-0">
          <div className="flex items-center gap-2 text-[12px] font-medium">
            <span
              className={`w-2 h-2 rounded-full ${
                running ? "bg-[#22C55E]" : "bg-white/35"
              }`}
            />
            <span className={running ? "text-white" : "text-white/60"}>
              {running ? "Đang giám sát" : "Đang chờ"}
            </span>
          </div>

          {running && (
            <span className="text-[12px] text-white/75 tabular-nums px-2 py-0.5 rounded bg-white/10">
              {fps} FPS
            </span>
          )}

          {running && (
            <button
              type="button"
              onClick={handleFullscreen}
              title="Toàn màn hình"
              aria-label="Xem luồng camera toàn màn hình"
              className="p-1 rounded text-white/70 hover:text-white hover:bg-white/10 transition-colors"
            >
              <Maximize2 className="w-3.5 h-3.5" strokeWidth={1.85} />
            </button>
          )}
        </div>
      </div>

      {/* Main Optical Viewport */}
      <div
        ref={stageRef}
        className="relative bg-viewport w-full aspect-video min-h-[320px] max-h-[600px] [&:fullscreen]:max-h-none [&:fullscreen]:aspect-auto flex items-center justify-center overflow-hidden"
      >
        {running && room ? (
          <img
            src={`/api/stream?room=${room.id}&r=${streamRetry}`}
            alt={`Luồng camera trực tiếp tại ${room.name}`}
            onError={() => setTimeout(onRetryStream, 1000)}
            className="w-full h-full object-contain select-none"
          />
        ) : (
          <div className="max-w-sm px-6 py-12 text-center">
            <div className="w-12 h-12 rounded-lg bg-white/[0.06] border border-white/10 mx-auto mb-4 flex items-center justify-center text-white/55">
              <VideoOff className="w-5 h-5" strokeWidth={1.6} />
            </div>
            <p className="text-[15px] font-medium text-white/90">
              Luồng camera đang ở chế độ chờ
            </p>
            <p className="text-[13px] text-white/55 mt-1.5 leading-relaxed">
              Khởi chạy giám sát để hiển thị khung hình lớp học trực tiếp và bắt đầu phân tích tư thế.
            </p>
            {room && (
              <button
                type="button"
                onClick={onStartMonitoring}
                className="mt-5 inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-brand hover:bg-brand-hover text-white text-[13px] font-semibold transition-colors"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>Bắt đầu giám sát</span>
              </button>
            )}
          </div>
        )}
      </div>

      {/* Integrated Live Telemetry Footer */}
      <div className="bg-surface border-t border-line px-4 sm:px-5 py-3.5">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 sm:gap-0 sm:divide-x sm:divide-line">
          <div className="sm:pr-4">
            <div className="text-[12px] text-ink-muted">Đang trong khung hình</div>
            <div className="mt-0.5 text-[22px] font-semibold text-ink tabular-nums leading-tight">
              {summary.total}
            </div>
          </div>

          <div className="sm:px-4">
            <div className="flex items-center gap-1.5 text-[12px] text-ink-muted">
              <span className="w-2 h-2 rounded-full bg-[#16A34A]" />
              <span>Bình thường</span>
            </div>
            <div className="mt-0.5 text-[22px] font-semibold text-ink tabular-nums leading-tight">
              {summary.normal}
            </div>
          </div>

          <div className="sm:px-4">
            <div className="flex items-center gap-1.5 text-[12px] text-ink-muted">
              <span className="w-2 h-2 rounded-full bg-[#D97706]" />
              <span>Nghi ngờ</span>
            </div>
            <div
              className={`mt-0.5 text-[22px] font-semibold tabular-nums leading-tight ${
                summary.suspicious > 0 ? "text-status-warn" : "text-ink"
              }`}
            >
              {summary.suspicious}
            </div>
          </div>

          <div className="sm:pl-4">
            <div className="flex items-center gap-1.5 text-[12px] text-ink-muted">
              <span className="w-2 h-2 rounded-full bg-[#DC2626]" />
              <span>Vi phạm</span>
            </div>
            <div
              className={`mt-0.5 text-[22px] font-semibold tabular-nums leading-tight ${
                summary.violation > 0 ? "text-status-alert" : "text-ink"
              }`}
            >
              {summary.violation}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};

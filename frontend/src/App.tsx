import React, { useEffect, useState } from "react";
import { Classroom, TrackedPerson, TrackStatus, TrackSummary, ViolationLog } from "./types";

const EMPTY_SUMMARY: TrackSummary = {
  total: 0,
  normal: 0,
  suspicious: 0,
  violation: 0,
};

const STATUS_STYLE: Record<TrackStatus, string> = {
  NORMAL: "bg-emerald-950/70 border-emerald-500/80 text-emerald-100",
  SUSPICIOUS: "bg-amber-950/90 border-amber-400 text-amber-100 shadow-lg shadow-amber-500/20",
  VIOLATION: "bg-rose-950 border-rose-500 text-rose-100 animate-pulse shadow-lg shadow-rose-600/40",
};

const STATUS_LABEL: Record<TrackStatus, string> = {
  NORMAL: "Bình thường",
  SUSPICIOUS: "Nghi ngờ",
  VIOLATION: "Vi phạm",
};

export const App: React.FC = () => {
  const [classrooms, setClassrooms] = useState<Classroom[]>([]);
  const [selectedRoom, setSelectedRoom] = useState<Classroom | null>(null);
  const [running, setRunning] = useState<boolean>(false);
  const [fps, setFps] = useState<number>(0);
  const [tracks, setTracks] = useState<TrackedPerson[]>([]);
  const [summary, setSummary] = useState<TrackSummary>(EMPTY_SUMMARY);
  const [violations, setViolations] = useState<ViolationLog[]>([]);
  const [previewImg, setPreviewImg] = useState<string | null>(null);
  const [streamRetry, setStreamRetry] = useState<number>(0);

  useEffect(() => {
    fetch("/api/classrooms")
      .then((r) => r.json())
      .then((data: Classroom[]) => {
        setClassrooms(data);
        if (data.length > 0) setSelectedRoom(data[0]);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!selectedRoom) return;
    setTracks([]);
    setSummary(EMPTY_SUMMARY);
    fetch(`/api/violations?classroom_id=${selectedRoom.id}`)
      .then((r) => r.json())
      .then(setViolations)
      .catch(() => {});

    let disposed = false;
    let ws: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

    const connectWs = () => {
      if (disposed) return;
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${window.location.host}/ws/classrooms/${selectedRoom.id}`);
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.event === "INITIAL_STATE") {
          setTracks(Array.isArray(msg.tracks) ? msg.tracks : []);
          setSummary(msg.summary || EMPTY_SUMMARY);
        } else if (msg.event === "TRACKS_UPDATED" && msg.classroom_id === selectedRoom.id) {
          setTracks(Array.isArray(msg.tracks) ? msg.tracks : []);
          setSummary(msg.summary || EMPTY_SUMMARY);
          if (msg.has_new_violation) {
            fetch(`/api/violations?classroom_id=${selectedRoom.id}`)
              .then((r) => r.json())
              .then(setViolations)
              .catch(() => {});
          }
        }
      };
      ws.onclose = () => {
        if (!disposed) {
          reconnectTimer = setTimeout(connectWs, 1500);
        }
      };
    };

    connectWs();
    return () => {
      disposed = true;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      if (ws) ws.close();
    };
  }, [selectedRoom?.id]);

  useEffect(() => {
    if (!selectedRoom) return;
    const timer = setInterval(() => {
      fetch("/api/monitoring/status")
        .then((r) => r.json())
        .then((st) => {
          const isCurrentRoom = Boolean(st.running && st.classroom_id === selectedRoom.id);
          setRunning(isCurrentRoom);
          setFps(isCurrentRoom ? st.fps || 0 : 0);
          if (isCurrentRoom) {
            if (Array.isArray(st.tracks)) setTracks(st.tracks);
            if (st.summary) setSummary(st.summary);
          } else {
            setTracks([]);
            setSummary(EMPTY_SUMMARY);
          }
        })
        .catch(() => {});
    }, 1500);
    return () => clearInterval(timer);
  }, [selectedRoom?.id]);

  const toggleMonitoring = async () => {
    if (!selectedRoom) return;
    if (running) {
      await fetch("/api/monitoring/stop", { method: "POST" });
      setRunning(false);
      setTracks([]);
      setSummary(EMPTY_SUMMARY);
    } else {
      await fetch("/api/monitoring/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ classroom_id: selectedRoom.id }),
      });
      setStreamRetry((n) => n + 1);
      setRunning(true);
    }
  };

  const deleteViolation = async (v: ViolationLog) => {
    const res = await fetch(`/api/violations/${v.id}`, { method: "DELETE" });
    if (res.ok) {
      setViolations((prev) => prev.filter((item) => item.id !== v.id));
      if (v.snapshot_url && previewImg === v.snapshot_url) {
        setPreviewImg(null);
      }
    }
  };

  const clearAllViolations = async () => {
    if (!selectedRoom || violations.length === 0) return;
    const res = await fetch(`/api/violations?classroom_id=${selectedRoom.id}`, {
      method: "DELETE",
    });
    if (res.ok) {
      setViolations([]);
      setPreviewImg(null);
    }
  };

  const updateRoomParams = async (patch: Partial<Classroom>) => {
    if (!selectedRoom) return;
    const res = await fetch(`/api/classrooms/${selectedRoom.id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (res.ok) {
      const updated: Classroom = await res.json();
      setSelectedRoom(updated);
      setClassrooms((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
    }
  };

  const holdSec = selectedRoom?.suspicious_hold_sec || 2.0;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      <header className="border-b border-slate-800 bg-slate-900/80 px-6 py-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-white">
            Hệ thống Giám sát & Cảnh báo Sử dụng Điện thoại trong Lớp học
          </h1>
          <p className="text-xs text-slate-400">
            Cascade AI Pipeline: YOLOv8n-pose + ByteTrack (Mức 0–1) → Smart ROI Crop YOLOv8n (Mức 2)
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <select
            value={selectedRoom?.id || ""}
            onChange={async (e) => {
              const found = classrooms.find((c) => c.id === Number(e.target.value));
              if (found) {
                if (running) {
                  await fetch("/api/monitoring/stop", { method: "POST" });
                  setRunning(false);
                }
                setTracks([]);
                setSummary(EMPTY_SUMMARY);
                setSelectedRoom(found);
              }
            }}
            className="bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm"
          >
            {classrooms.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name} [{c.camera_profile}]
              </option>
            ))}
          </select>

          {selectedRoom && (
            <div className="flex items-center gap-2 bg-slate-800/80 border border-slate-700 rounded-lg px-3 py-1.5 text-xs">
              <label className="text-slate-400">Giữ tư thế (s):</label>
              <input
                type="number"
                step="0.5"
                min="0.5"
                max="15"
                value={selectedRoom.suspicious_hold_sec}
                onChange={(e) =>
                  updateRoomParams({ suspicious_hold_sec: Number(e.target.value) })
                }
                className="w-14 bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 text-center text-white"
              />
              <label className="text-slate-400 ml-1">Ngưỡng YOLO:</label>
              <input
                type="number"
                step="0.05"
                min="0.15"
                max="0.95"
                value={selectedRoom.phone_conf_thres}
                onChange={(e) =>
                  updateRoomParams({ phone_conf_thres: Number(e.target.value) })
                }
                className="w-14 bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 text-center text-white"
              />
            </div>
          )}

          <button
            onClick={toggleMonitoring}
            className={`px-4 py-2 rounded-lg font-semibold text-sm ${
              running ? "bg-rose-600 hover:bg-rose-500" : "bg-emerald-600 hover:bg-emerald-500"
            }`}
          >
            {running ? "Dừng Giám sát" : "Bắt đầu Giám sát"}
          </button>
        </div>
      </header>

      <main className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-6 p-6">
        <section className="lg:col-span-7 bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <span className="font-semibold text-sm text-slate-200">
              Luồng Camera Trực tiếp (Nhận diện & Theo vết Trực tiếp)
            </span>
            <span className="text-xs px-2.5 py-1 rounded-full bg-slate-800 text-emerald-400 font-mono">
              {running ? `LIVE • ${fps} FPS` : "STANDBY"}
            </span>
          </div>

          <div className="flex-1 bg-black rounded-lg overflow-hidden flex items-center justify-center min-h-[380px]">
            {running ? (
              <img
                src={`/api/stream?room=${selectedRoom?.id || 0}&r=${streamRetry}`}
                alt="Live AI Stream"
                onError={() => setTimeout(() => setStreamRetry((n) => n + 1), 1000)}
                className="w-full h-auto max-h-[540px] object-contain"
              />
            ) : (
              <div className="text-center text-slate-500 p-8">
                Bấm <b>"Bắt đầu Giám sát"</b> để khởi chạy luồng AI Cascade.
              </div>
            )}
          </div>
        </section>

        <section className="lg:col-span-5 flex flex-col gap-6">
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
            <div className="flex items-center justify-between mb-3">
              <h2 className="font-semibold text-sm">Theo dõi Học sinh Thời gian thực</h2>
              <span className="text-xs text-slate-400 font-mono">
                {summary.total} đang nhận diện
              </span>
            </div>

            <div className="grid grid-cols-4 gap-2 mb-3 text-center">
              <div className="rounded-lg bg-slate-800/80 border border-slate-700 py-2 px-1">
                <div className="text-[11px] text-slate-400">Tổng</div>
                <div className="text-lg font-bold text-white">{summary.total}</div>
              </div>
              <div className="rounded-lg bg-emerald-950/60 border border-emerald-700/70 py-2 px-1">
                <div className="text-[11px] text-emerald-300">Bình thường</div>
                <div className="text-lg font-bold text-emerald-200">{summary.normal}</div>
              </div>
              <div className="rounded-lg bg-amber-950/60 border border-amber-600/70 py-2 px-1">
                <div className="text-[11px] text-amber-300">Nghi ngờ</div>
                <div className="text-lg font-bold text-amber-200">{summary.suspicious}</div>
              </div>
              <div className="rounded-lg bg-rose-950/70 border border-rose-600/70 py-2 px-1">
                <div className="text-[11px] text-rose-300">Vi phạm</div>
                <div className="text-lg font-bold text-rose-200">{summary.violation}</div>
              </div>
            </div>

            {tracks.length === 0 ? (
              <div className="text-xs text-slate-500 py-6 text-center border border-dashed border-slate-800 rounded-lg">
                {running
                  ? "Chưa phát hiện học sinh nào trong khung hình."
                  : "Bấm \"Bắt đầu Giám sát\" để nhận diện học sinh trực tiếp."}
              </div>
            ) : (
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 max-h-64 overflow-y-auto pr-1">
                {tracks.map((t) => {
                  const pct = Math.min(100, Math.round((t.suspect_seconds / Math.max(0.5, holdSec)) * 100));
                  return (
                    <div
                      key={t.track_id}
                      className={`p-2.5 rounded-xl border-2 transition-all ${STATUS_STYLE[t.status]}`}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="text-xs font-semibold truncate">{t.subject_label}</span>
                        <span className="text-[10px] font-mono opacity-85">
                          {t.suspect_seconds.toFixed(1)}s
                        </span>
                      </div>
                      <div className="flex items-center justify-between mt-1">
                        <span className="text-xs font-bold">{STATUS_LABEL[t.status]}</span>
                        {t.status === "VIOLATION" && t.confidence !== null && (
                          <span className="text-[10px] font-mono bg-rose-900/80 px-1.5 py-0.5 rounded">
                            {(t.confidence * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>
                      <div className="w-full h-1 bg-black/30 rounded-full mt-2 overflow-hidden">
                        <div
                          className={`h-full transition-all ${
                            t.status === "VIOLATION"
                              ? "bg-rose-400"
                              : t.status === "SUSPICIOUS"
                              ? "bg-amber-400"
                              : "bg-emerald-400"
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex-1 flex flex-col">
            <div className="flex items-center justify-between mb-3">
              <h2 className="font-semibold text-sm">Nhật ký Cảnh báo & Ảnh Bằng chứng</h2>
              {violations.length > 0 && (
                <button
                  onClick={clearAllViolations}
                  className="px-2.5 py-1 rounded bg-rose-950/80 hover:bg-rose-900 text-rose-200 border border-rose-700/70 text-xs font-medium transition-colors"
                >
                  Xoá tất cả ({violations.length})
                </button>
              )}
            </div>
            <div className="space-y-2.5 overflow-y-auto max-h-72 pr-1">
              {violations.length === 0 ? (
                <div className="text-xs text-slate-500 py-8 text-center">
                  Chưa ghi nhận cảnh báo nào.
                </div>
              ) : (
                violations.map((v) => (
                  <div
                    key={v.id}
                    className="flex items-center justify-between p-2.5 rounded-lg bg-slate-800/70 border border-slate-700 text-xs"
                  >
                    <div>
                      <div className="font-semibold text-slate-100">
                        {v.subject_label} —{" "}
                        <span
                          className={
                            v.level === "VIOLATION" ? "text-rose-400" : "text-amber-400"
                          }
                        >
                          {v.level}
                        </span>
                      </div>
                      <div className="text-slate-400">
                        {new Date(v.created_at).toLocaleTimeString()}
                        {v.confidence ? ` • Độ tin cậy: ${(v.confidence * 100).toFixed(0)}%` : ""}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      {v.snapshot_url && (
                        <button
                          onClick={() => setPreviewImg(v.snapshot_url)}
                          className="px-2.5 py-1 rounded bg-slate-700 hover:bg-slate-600 text-slate-200"
                        >
                          Xem ảnh
                        </button>
                      )}
                      <button
                        onClick={() => deleteViolation(v)}
                        title="Xoá cảnh báo và ảnh này"
                        className="px-2 py-1 rounded bg-rose-950/70 hover:bg-rose-800/80 text-rose-300 border border-rose-800/60"
                      >
                        Xoá
                      </button>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </section>
      </main>

      {previewImg && (
        <div
          onClick={() => setPreviewImg(null)}
          className="fixed inset-0 bg-black/80 z-50 flex items-center justify-center p-6"
        >
          <img
            src={previewImg}
            alt="Violation Evidence"
            className="max-w-4xl max-h-[85vh] rounded-xl border border-slate-700"
          />
        </div>
      )}
    </div>
  );
};

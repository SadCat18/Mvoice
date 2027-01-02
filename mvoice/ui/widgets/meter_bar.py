"""Low-overhead real-time audio level meter bar and refined live telemetry HUD card."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget
from qfluentwidgets import CaptionLabel, CardWidget, StrongBodyLabel

from mvoice.audio.stream_engine import AudioTelemetry


class LevelMeterBar(QWidget):
    """Smooth painted dB VU meter (-60 dB to 0 dB) with peak-hold marker."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._db = -60.0
        self._peak_db = -60.0
        self.setFixedHeight(10)
        self.setMinimumWidth(140)

    def set_level(self, db: float) -> None:
        clamped = max(-60.0, min(0.0, float(db)))
        self._db = self._db * 0.42 + clamped * 0.58
        if clamped >= self._peak_db:
            self._peak_db = clamped
        else:
            self._peak_db = max(self._db, self._peak_db - 1.3)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        h = self.height()

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 24))
        p.drawRoundedRect(QRectF(0, 0, w, h), 5, 5)

        ratio = (self._db + 60.0) / 60.0
        fill_w = max(0.0, min(float(w), ratio * w))
        if fill_w > 1.0:
            grad = QLinearGradient(0, 0, w, 0)
            grad.setColorAt(0.0, QColor("#10B981"))
            grad.setColorAt(0.55, QColor("#3B82F6"))
            grad.setColorAt(0.82, QColor("#F59E0B"))
            grad.setColorAt(1.0, QColor("#EF4444"))
            p.setBrush(grad)
            p.drawRoundedRect(QRectF(0, 0, fill_w, h), 5, 5)

        peak_ratio = (self._peak_db + 60.0) / 60.0
        if peak_ratio > 0.03:
            px = max(2.0, min(float(w - 3), peak_ratio * w))
            p.setBrush(QColor("#F8FAFC"))
            p.drawRoundedRect(QRectF(px, 1, 2.5, h - 2), 1, 1)


def _pill_style(bg: str, fg: str) -> str:
    return (
        f"background-color: {bg}; color: {fg}; padding: 2px 8px; "
        "border-radius: 10px; font-size: 11px; font-weight: 600;"
    )


class TelemetryHudCard(CardWidget):
    """Refined live telemetry strip with dual dB meters, VAD status, latency pill, and VRAM."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QHBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(22)

        # Input meter block
        in_col = QVBoxLayout()
        in_col.setSpacing(6)
        in_hdr = QHBoxLayout()
        in_hdr.addWidget(CaptionLabel("麦克风输入"))
        self.in_db_lbl = CaptionLabel("-60 dB")
        in_hdr.addWidget(self.in_db_lbl)
        in_hdr.addStretch(1)
        self.vad_badge = QLabel("● 已停止")
        self.vad_badge.setStyleSheet(_pill_style("rgba(100,116,139,0.22)", "#94A3B8"))
        in_hdr.addWidget(self.vad_badge)
        self.in_meter = LevelMeterBar()
        in_col.addLayout(in_hdr)
        in_col.addWidget(self.in_meter)
        root.addLayout(in_col, 2)

        # Output meter block
        out_col = QVBoxLayout()
        out_col.setSpacing(6)
        out_hdr = QHBoxLayout()
        out_hdr.addWidget(CaptionLabel("虚拟麦输出"))
        out_hdr.addStretch(1)
        self.out_db_lbl = CaptionLabel("-60 dB")
        out_hdr.addWidget(self.out_db_lbl)
        self.out_meter = LevelMeterBar()
        out_col.addLayout(out_hdr)
        out_col.addWidget(self.out_meter)
        root.addLayout(out_col, 2)

        # Status & Latency / VRAM pills
        stat_col = QVBoxLayout()
        stat_col.setSpacing(6)
        self.mode_lbl = StrongBodyLabel("已停止 · 点击右上角启动")
        pills = QHBoxLayout()
        pills.setSpacing(8)
        self.lat_pill = QLabel("延迟 --")
        self.lat_pill.setStyleSheet(_pill_style("rgba(100,116,139,0.20)", "#CBD5E1"))
        self.inf_pill = QLabel("AI 0ms")
        self.inf_pill.setStyleSheet(_pill_style("rgba(100,116,139,0.20)", "#CBD5E1"))
        self.vram_pill = QLabel("显存 0 MB")
        self.vram_pill.setStyleSheet(_pill_style("rgba(59,130,246,0.18)", "#93C5FD"))
        pills.addWidget(self.lat_pill)
        pills.addWidget(self.inf_pill)
        pills.addWidget(self.vram_pill)
        pills.addStretch(1)
        stat_col.addWidget(self.mode_lbl)
        stat_col.addLayout(pills)
        root.addLayout(stat_col, 3)

    def update_telemetry(self, t: AudioTelemetry) -> None:
        self.in_meter.set_level(t.input_db)
        self.out_meter.set_level(t.output_db)
        self.in_db_lbl.setText(f"{max(-60.0, t.input_db):.0f} dB")
        self.out_db_lbl.setText(f"{max(-60.0, t.output_db):.0f} dB")

        if not t.running:
            self.vad_badge.setText("● 已停止")
            self.vad_badge.setStyleSheet(_pill_style("rgba(100,116,139,0.22)", "#94A3B8"))
        elif t.vad_active:
            self.vad_badge.setText("● 人声激活")
            self.vad_badge.setStyleSheet(_pill_style("rgba(34,197,94,0.22)", "#4ADE80"))
        else:
            self.vad_badge.setText("● 静音省卡")
            self.vad_badge.setStyleSheet(_pill_style("rgba(56,189,248,0.20)", "#38BDF8"))

        model_suffix = f" · {t.model_name}" if t.model_loaded and t.mode == "ai" else ""
        self.mode_lbl.setText(f"{t.status_text}{model_suffix}")

        if not t.running:
            self.lat_pill.setText("延迟 --")
            self.lat_pill.setStyleSheet(_pill_style("rgba(100,116,139,0.20)", "#CBD5E1"))
        else:
            self.lat_pill.setText(f"延迟 {t.total_latency_ms:.0f}ms")
            if t.total_latency_ms <= 170:
                self.lat_pill.setStyleSheet(_pill_style("rgba(34,197,94,0.22)", "#4ADE80"))
            elif t.total_latency_ms <= 260:
                self.lat_pill.setStyleSheet(_pill_style("rgba(245,158,11,0.22)", "#FBBF24"))
            else:
                self.lat_pill.setStyleSheet(_pill_style("rgba(239,68,68,0.22)", "#F87171"))

        if t.running and t.infer_ms > 0.1:
            self.inf_pill.setText(f"AI {t.infer_ms:.0f}ms")
            self.inf_pill.setStyleSheet(_pill_style("rgba(168,85,247,0.22)", "#D8B4FE"))
        else:
            self.inf_pill.setText("AI 休眠")
            self.inf_pill.setStyleSheet(_pill_style("rgba(100,116,139,0.18)", "#94A3B8"))

        if t.vram_total_mb > 0 and t.vram_used_mb > 1.0:
            self.vram_pill.setText(f"本程序显存 {t.vram_used_mb:.0f}MB")
        else:
            self.vram_pill.setText("显存 0 MB (零负担)")

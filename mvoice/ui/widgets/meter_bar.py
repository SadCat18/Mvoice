"""Low-overhead real-time audio level meter bar and live telemetry HUD card."""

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
        self.setFixedHeight(12)
        self.setMinimumWidth(140)

    def set_level(self, db: float) -> None:
        clamped = max(-60.0, min(0.0, float(db)))
        self._db = self._db * 0.45 + clamped * 0.55
        if clamped >= self._peak_db:
            self._peak_db = clamped
        else:
            self._peak_db = max(self._db, self._peak_db - 1.2)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        h = self.height()

        # Background track
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 22))
        p.drawRoundedRect(QRectF(0, 0, w, h), 5, 5)

        ratio = (self._db + 60.0) / 60.0
        fill_w = max(0.0, min(float(w), ratio * w))
        if fill_w > 1.0:
            grad = QLinearGradient(0, 0, w, 0)
            grad.setColorAt(0.0, QColor("#22C55E"))
            grad.setColorAt(0.72, QColor("#EAB308"))
            grad.setColorAt(1.0, QColor("#EF4444"))
            p.setBrush(grad)
            p.drawRoundedRect(QRectF(0, 0, fill_w, h), 5, 5)

        peak_ratio = (self._peak_db + 60.0) / 60.0
        if peak_ratio > 0.03:
            px = max(2.0, min(float(w - 3), peak_ratio * w))
            p.setBrush(QColor("#F8FAFC"))
            p.drawRoundedRect(QRectF(px, 1, 2.5, h - 2), 1, 1)


class TelemetryHudCard(CardWidget):
    """Compact live status strip displaying I/O meters, VAD state, latency, and GPU VRAM."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(20)

        # Input meter block
        in_col = QVBoxLayout()
        in_col.setSpacing(4)
        in_hdr = QHBoxLayout()
        self.in_title = CaptionLabel("麦克风输入")
        self.vad_badge = QLabel("● 静音休眠")
        self.vad_badge.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 600;")
        in_hdr.addWidget(self.in_title)
        in_hdr.addStretch(1)
        in_hdr.addWidget(self.vad_badge)
        self.in_meter = LevelMeterBar()
        in_col.addLayout(in_hdr)
        in_col.addWidget(self.in_meter)
        root.addLayout(in_col, 2)

        # Output meter block
        out_col = QVBoxLayout()
        out_col.setSpacing(4)
        out_hdr = QHBoxLayout()
        self.out_title = CaptionLabel("虚拟麦输出")
        self.out_db_lbl = CaptionLabel("-60 dB")
        out_hdr.addWidget(self.out_title)
        out_hdr.addStretch(1)
        out_hdr.addWidget(self.out_db_lbl)
        self.out_meter = LevelMeterBar()
        out_col.addLayout(out_hdr)
        out_col.addWidget(self.out_meter)
        root.addLayout(out_col, 2)

        # Latency & VRAM stats
        stat_col = QVBoxLayout()
        stat_col.setSpacing(2)
        self.mode_lbl = StrongBodyLabel("未启动")
        self.metrics_lbl = CaptionLabel("延迟: -- ms | 推理: -- ms | 显存: --")
        stat_col.addWidget(self.mode_lbl)
        stat_col.addWidget(self.metrics_lbl)
        root.addLayout(stat_col, 3)

    def update_telemetry(self, t: AudioTelemetry) -> None:
        self.in_meter.set_level(t.input_db)
        self.out_meter.set_level(t.output_db)
        self.out_db_lbl.setText(f"{t.output_db:.0f} dB")

        if not t.running:
            self.vad_badge.setText("● 已停止")
            self.vad_badge.setStyleSheet("color: #64748B; font-size: 11px; font-weight: 600;")
        elif t.vad_active:
            self.vad_badge.setText("● 人声激活")
            self.vad_badge.setStyleSheet("color: #22C55E; font-size: 11px; font-weight: 600;")
        else:
            self.vad_badge.setText("● 静音省卡")
            self.vad_badge.setStyleSheet("color: #38BDF8; font-size: 11px; font-weight: 600;")

        model_suffix = f" ({t.model_name})" if t.model_loaded and t.mode == "ai" else ""
        self.mode_lbl.setText(f"{t.status_text}{model_suffix}")

        vram_txt = (
            f"{t.vram_used_mb:.0f}/{t.vram_total_mb:.0f} MB"
            if t.vram_total_mb > 0
            else "CPU"
        )
        lat_txt = f"{t.total_latency_ms:.0f} ms" if t.running else "--"
        inf_txt = f"{t.infer_ms:.1f} ms" if (t.running and t.infer_ms > 0.1) else "0 ms"
        self.metrics_lbl.setText(
            f"延迟: {lat_txt}  |  AI推理: {inf_txt}  |  显存: {vram_txt}"
        )

"""Game-safe non-stealing translucent On-Screen Display (OSD) notification overlay."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget


class GameOsdToast(QWidget):
    """Click-through, focus-safe HUD notification for in-game hotkey feedback."""

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._accent = QColor("#3B82F6")

        root = QHBoxLayout(self)
        root.setContentsMargins(18, 12, 20, 12)
        root.setSpacing(12)

        self._dot = QLabel("●")
        self._dot.setStyleSheet("color: #3B82F6; font-size: 16px;")
        root.addWidget(self._dot)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        self._title = QLabel("Mvoice")
        self._title.setStyleSheet(
            "color: #F8FAFC; font-size: 14px; font-weight: 700; background: transparent;"
        )
        self._subtitle = QLabel("")
        self._subtitle.setStyleSheet(
            "color: #94A3B8; font-size: 11px; font-weight: 500; background: transparent;"
        )
        text_col.addWidget(self._title)
        text_col.addWidget(self._subtitle)
        root.addLayout(text_col)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._fade_out)

        self._fade_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_anim.setDuration(260)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade_anim.finished.connect(self._on_fade_finished)
        self._fading_out = False

    def _apply_win32_no_activate(self) -> None:
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            GWL_EXSTYLE = -20
            WS_EX_NOACTIVATE = 0x08000000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_TOOLWINDOW = 0x00000080
            WS_EX_TOPMOST = 0x00000008
            user32 = ctypes.windll.user32
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(
                hwnd,
                GWL_EXSTYLE,
                style | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_TOPMOST,
            )
        except Exception:
            pass

    def show_message(
        self,
        title: str,
        subtitle: str = "",
        accent: str = "#3B82F6",
        duration_ms: int = 1800,
    ) -> None:
        self._accent = QColor(accent)
        self._dot.setStyleSheet(f"color: {accent}; font-size: 15px; background: transparent;")
        self._title.setText(title)
        self._subtitle.setText(subtitle)
        self._subtitle.setVisible(bool(subtitle))
        self.adjustSize()
        self.setMinimumWidth(220)

        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            x = geo.right() - self.width() - 28
            y = geo.top() + 28
            self.move(x, y)

        self._fading_out = False
        self._fade_anim.stop()
        self.setWindowOpacity(0.96)
        self.show()
        self._apply_win32_no_activate()
        self.update()
        self._hide_timer.start(duration_ms)

    def _fade_out(self) -> None:
        self._fading_out = True
        self._fade_anim.stop()
        self._fade_anim.setStartValue(self.windowOpacity())
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _on_fade_finished(self) -> None:
        if self._fading_out:
            self.hide()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        p.setBrush(QColor(15, 23, 42, 232))
        border = QColor(self._accent)
        border.setAlpha(170)
        p.setPen(QPen(border, 1.5))
        p.drawRoundedRect(rect, 12, 12)

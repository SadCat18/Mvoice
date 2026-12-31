"""Windows native RegisterHotKey global hotkey manager integrated with PySide6."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import logging
import sys
from typing import Callable

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication

logger = logging.getLogger(__name__)

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

_SPECIAL_VK: dict[str, int] = {
    "SPACE": 0x20,
    "TAB": 0x09,
    "ENTER": 0x0D,
    "RETURN": 0x0D,
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "BACKSPACE": 0x08,
    "DELETE": 0x2E,
    "DEL": 0x2E,
    "INSERT": 0x2D,
    "INS": 0x2D,
    "HOME": 0x24,
    "END": 0x23,
    "PGUP": 0x21,
    "PAGEUP": 0x21,
    "PGDN": 0x22,
    "PAGEDOWN": 0x22,
    "UP": 0x26,
    "DOWN": 0x28,
    "LEFT": 0x25,
    "RIGHT": 0x27,
    "`": 0xC0,
    "-": 0xBD,
    "=": 0xBB,
    "[": 0xDB,
    "]": 0xDD,
    ";": 0xBA,
    "'": 0xDE,
    ",": 0xBC,
    ".": 0xBE,
    "/": 0xBF,
}
for _i in range(1, 13):
    _SPECIAL_VK[f"F{_i}"] = 0x6F + _i
for _i in range(0, 10):
    _SPECIAL_VK[f"NUMPAD{_i}"] = 0x60 + _i
    _SPECIAL_VK[f"NUM{_i}"] = 0x60 + _i


def parse_hotkey(shortcut: str) -> tuple[int, int] | None:
    """Parse a human-readable shortcut like 'Ctrl+Alt+V' or 'F9' into (modifiers, vk)."""
    if not shortcut or not shortcut.strip():
        return None
    parts = [p.strip().upper() for p in shortcut.split("+") if p.strip()]
    if not parts:
        return None

    mods = MOD_NOREPEAT
    vk: int | None = None
    for part in parts:
        if part in ("CTRL", "CONTROL"):
            mods |= MOD_CONTROL
        elif part == "ALT":
            mods |= MOD_ALT
        elif part == "SHIFT":
            mods |= MOD_SHIFT
        elif part in ("WIN", "META", "SUPER"):
            mods |= MOD_WIN
        elif part in _SPECIAL_VK:
            vk = _SPECIAL_VK[part]
        elif len(part) == 1 and ("A" <= part <= "Z" or "0" <= part <= "9"):
            vk = ord(part)
        else:
            return None

    if vk is None:
        return None
    return mods, vk


class WinGlobalHotkeyManager(QAbstractNativeEventFilter):
    """Anti-cheat-safe Windows global hotkey manager using Win32 RegisterHotKey."""

    def __init__(self, app: QCoreApplication | None = None) -> None:
        super().__init__()
        self._app = app
        self._next_id = 100
        self._callbacks: dict[int, Callable[[], None]] = {}
        self._installed = False
        self._is_win = sys.platform == "win32"
        if self._is_win:
            self._user32 = ctypes.windll.user32
        else:
            self._user32 = None

    def install(self) -> None:
        if self._installed or not self._is_win:
            return
        app = self._app or QCoreApplication.instance()
        if app is not None:
            app.installNativeEventFilter(self)
            self._installed = True

    def register(self, shortcut: str, callback: Callable[[], None]) -> int | None:
        """Register a system-wide shortcut; returns hotkey ID on success, else None."""
        if not self._is_win or self._user32 is None:
            return None
        parsed = parse_hotkey(shortcut)
        if parsed is None:
            return None
        self.install()
        mods, vk = parsed
        hk_id = self._next_id
        self._next_id += 1
        ok = bool(self._user32.RegisterHotKey(None, hk_id, mods, vk))
        if not ok:
            logger.warning("Failed to register global hotkey '%s' (already in use?)", shortcut)
            return None
        self._callbacks[hk_id] = callback
        return hk_id

    def unregister_all(self) -> None:
        if self._is_win and self._user32 is not None:
            for hk_id in list(self._callbacks.keys()):
                try:
                    self._user32.UnregisterHotKey(None, hk_id)
                except Exception:
                    pass
        self._callbacks.clear()

    def nativeEventFilter(self, eventType, message):  # noqa: N802 (Qt override)
        if not self._is_win or eventType != b"windows_generic_MSG":
            return False, 0
        try:
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                hk_id = int(msg.wParam)
                cb = self._callbacks.get(hk_id)
                if cb is not None:
                    cb()
                return True, 0
        except Exception as exc:
            logger.debug("Hotkey dispatch error: %s", exc)
        return False, 0

"""Mvoice desktop application entrypoint with single-instance lock and pythonw safety."""

from __future__ import annotations

import ctypes
import logging
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QMessageBox

from mvoice.config import BASE_DIR, AppConfig, ensure_dirs
from mvoice.ui.main_window import MvoiceMainWindow

IPC_SERVER_NAME = "mvoice-desktop-ipc-v1"
WIN_MUTEX_NAME = "Local\\MvoiceDesktopSingleInstanceMutex"
ERROR_ALREADY_EXISTS = 183


def _setup_pythonw_streams() -> None:
    """Ensure `sys.stdout` / `sys.stderr` are never None under `pythonw.exe`."""
    log_path = BASE_DIR / "mvoice.log"
    if sys.stdout is None or sys.stderr is None:
        log_file = open(log_path, "w", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_file
        if sys.stderr is None:
            sys.stderr = log_file
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="a", encoding="utf-8"),
            logging.StreamHandler(sys.stderr),
        ],
    )


def _acquire_win_mutex() -> tuple[int | None, bool]:
    """Acquire a Windows named mutex. Returns (handle, already_running)."""
    if sys.platform != "win32":
        return None, False
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, WIN_MUTEX_NAME)
    already = kernel32.GetLastError() == ERROR_ALREADY_EXISTS
    return handle, already


def _signal_existing_instance(server_name: str = IPC_SERVER_NAME) -> bool:
    """Notify an already-running Mvoice instance to restore and focus its window."""
    sock = QLocalSocket()
    sock.connectToServer(server_name)
    if not sock.waitForConnected(400):
        return False
    sock.write(b"SHOW")
    sock.flush()
    sock.waitForBytesWritten(300)
    sock.waitForDisconnected(100)
    sock.close()
    return True


def _bring_window_to_front(window: MvoiceMainWindow) -> None:
    window.showNormal()
    window.setWindowState(
        (window.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive
    )
    window.raise_()
    window.activateWindow()
    if sys.platform == "win32":
        try:
            hwnd = int(window.winId())
            user32 = ctypes.windll.user32
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
        except Exception:
            pass


def main() -> int:
    _setup_pythonw_streams()
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Mvoice.Desktop.App")
        except Exception:
            pass

    ensure_dirs()

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("Mvoice")
    app.setQuitOnLastWindowClosed(False)

    # Strict single-instance guard: wake existing window and exit immediately if already running
    mutex_handle, already_running = _acquire_win_mutex()
    if already_running:
        _signal_existing_instance()
        logging.info("Mvoice is already running; signaled existing instance to show.")
        return 0

    # Start IPC server so future double-clicks wake this window cleanly
    QLocalServer.removeServer(IPC_SERVER_NAME)
    ipc_server = QLocalServer(app)
    if not ipc_server.listen(IPC_SERVER_NAME):
        logging.warning("Failed to bind single-instance IPC server: %s", ipc_server.errorString())

    try:
        config = AppConfig.load()
        window = MvoiceMainWindow(config)
    except Exception:
        err = traceback.format_exc()
        logging.error("Startup failed:\n%s", err)
        QMessageBox.critical(None, "Mvoice 启动失败", f"启动时发生异常，详情见 mvoice.log：\n\n{err[-600:]}")
        return 1

    def _on_ipc_connection() -> None:
        while ipc_server.hasPendingConnections():
            conn = ipc_server.nextPendingConnection()
            if conn is None:
                continue
            conn.waitForReadyRead(200)
            msg = bytes(conn.readAll()).decode("utf-8", errors="ignore").strip()
            conn.close()
            conn.deleteLater()
            if msg == "SHOW" or not msg:
                _bring_window_to_front(window)

    ipc_server.newConnection.connect(_on_ipc_connection)

    window.show()
    _bring_window_to_front(window)

    try:
        return app.exec()
    finally:
        ipc_server.close()
        if mutex_handle and sys.platform == "win32":
            try:
                ctypes.windll.kernel32.CloseHandle(mutex_handle)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())

"""Main Fluent Design window with lazy AI engine loading, async preloading, tray, and hotkeys."""

from __future__ import annotations

import atexit
import logging
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent, QIcon
from PySide6.QtWidgets import QApplication, QMenu, QStyle, QSystemTrayIcon
from qfluentwidgets import (
    FluentIcon,
    FluentWindow,
    InfoBar,
    NavigationItemPosition,
    Theme,
    setTheme,
    setThemeColor,
)

from mvoice.audio.soundboard import SoundboardEngine
from mvoice.audio.stream_engine import RealtimeAudioEngine
from mvoice.audio.win_default_mic import DefaultMicGuard
from mvoice.config import BASE_DIR, RVC_DIR, AppConfig, VoicePreset
from mvoice.hotkeys.win_hotkey import WinGlobalHotkeyManager
from mvoice.ui.pages.offline_page import OfflinePage
from mvoice.ui.pages.settings_page import SettingsPage
from mvoice.ui.pages.soundboard_page import SoundboardPage
from mvoice.ui.pages.voice_page import VoicePage

if TYPE_CHECKING:
    from mvoice.engines.rvc_torch import RvcTorchEngine

logger = logging.getLogger(__name__)


class _ModelLoadWorker(QThread):
    loaded = Signal(object, str)
    failed = Signal(str)

    def __init__(
        self,
        engine: "RvcTorchEngine | None",
        fp16: bool,
        model_path: str,
        index_path: str,
    ) -> None:
        super().__init__()
        self._engine = engine
        self._fp16 = fp16
        self._model_path = model_path
        self._index_path = index_path

    def run(self) -> None:
        try:
            if self._engine is None:
                from mvoice.engines.rvc_torch import RvcTorchEngine

                self._engine = RvcTorchEngine(fp16=self._fp16)
            self._engine.load_model(self._model_path, self._index_path)
            self.loaded.emit(self._engine, self._engine.model_name)
        except Exception as exc:
            self.failed.emit(str(exc))


class _StartupPreloadWorker(QThread):
    """Preloads Soundboard PCM clips and warms pure-ONNX Silero VAD off the UI thread."""

    def __init__(self, config: AppConfig, soundboard: SoundboardEngine, audio_engine: RealtimeAudioEngine) -> None:
        super().__init__()
        self._config = config
        self._soundboard = soundboard
        self._audio_engine = audio_engine

    def run(self) -> None:
        try:
            self._audio_engine._pre_dsp.warm_up()
        except Exception:
            pass
        for clip in list(self._config.soundboard):
            if clip.file_path and Path(clip.file_path).exists():
                try:
                    self._soundboard.preload(clip.id, clip.file_path)
                except Exception:
                    pass


class MvoiceMainWindow(FluentWindow):
    """Mvoice Win11 Fluent Dark main window (fast <0.6s startup via lazy PyTorch loading)."""

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self._quitting = False
        self._model_loader: _ModelLoadWorker | None = None
        self.ai_engine: RvcTorchEngine | None = None

        setTheme(Theme.DARK)
        setThemeColor("#3B82F6")

        self.setWindowTitle("Mvoice — 本地实时 AI + DSP 变声器")
        self.resize(1140, 780)
        self.setMinimumSize(940, 650)

        # Core lightweight audio engines (zero PyTorch import at startup!)
        self.soundboard = SoundboardEngine(sample_rate=config.audio.sample_rate)
        self.audio_engine = RealtimeAudioEngine(
            config=config,
            soundboard=self.soundboard,
            ai_engine=None,
        )
        self.mic_guard = DefaultMicGuard()
        atexit.register(self._safe_restore_mic)

        # Navigation pages
        self.voice_page = VoicePage(config, self)
        self.soundboard_page = SoundboardPage(
            config, self.soundboard, is_stream_running=lambda: self.audio_engine.is_running, parent=self
        )
        self.offline_page = OfflinePage(config, lambda: self.ai_engine, self)
        self.settings_page = SettingsPage(config, self)

        self.addSubInterface(self.voice_page, FluentIcon.MICROPHONE, "实时变声")
        self.addSubInterface(self.soundboard_page, FluentIcon.MUSIC, "音效板")
        self.addSubInterface(self.offline_page, FluentIcon.DOCUMENT, "离线转换")
        self.addSubInterface(
            self.settings_page,
            FluentIcon.SETTING,
            "路由与设置",
            NavigationItemPosition.BOTTOM,
        )

        # Wire UI signals
        self.voice_page.startStopRequested.connect(self._toggle_stream)
        self.voice_page.voiceToggleRequested.connect(self._set_voice_enabled)
        self.voice_page.monitorToggleRequested.connect(self._set_monitor_enabled)
        self.voice_page.modeSwitchRequested.connect(self._switch_mode)
        self.voice_page.presetSelected.connect(self._activate_preset)
        self.voice_page.importRvcRequested.connect(self._import_rvc_model)
        self.voice_page.savePresetTweaksRequested.connect(self._save_preset_tweaks)
        self.voice_page.unloadVramRequested.connect(self._unload_vram)
        self.voice_page.deletePresetRequested.connect(self._delete_preset)
        self.voice_page.configChanged.connect(self._save_config)

        self.soundboard_page.configChanged.connect(self._save_config)
        self.soundboard_page.hotkeysChanged.connect(self._register_hotkeys)

        self.settings_page.configChanged.connect(self._save_config)
        self.settings_page.audioDevicesChanged.connect(self._on_audio_devices_changed)
        self.settings_page.hotkeysChanged.connect(self._register_hotkeys)

        # Global hotkeys & system tray
        self.hotkey_mgr = WinGlobalHotkeyManager(QApplication.instance())
        self._register_hotkeys()
        self._setup_tray()

        # Async preload Soundboard + ONNX VAD right after window paints
        self._preloader = _StartupPreloadWorker(config, self.soundboard, self.audio_engine)
        QTimer.singleShot(120, self._preloader.start)

        # 50ms telemetry refresh timer (20Hz smooth meters, minimal CPU)
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._refresh_telemetry)
        self._timer.start()

    def _load_app_icon(self) -> QIcon:
        for rel in ("mvoice/assets/mvoice.ico", "mvoice/assets/mvoice.png"):
            p = BASE_DIR / rel
            if p.exists():
                return QIcon(str(p))
        return self.style().standardIcon(QStyle.StandardPixmap.SP_MediaVolume)

    def _setup_tray(self) -> None:
        self.tray = QSystemTrayIcon(self)
        icon = self._load_app_icon()
        self.tray.setIcon(icon)
        self.setWindowIcon(icon)
        app = QApplication.instance()
        if app is not None:
            app.setWindowIcon(icon)
        self.tray.setToolTip("Mvoice 变声器")

        menu = QMenu(self)
        act_show = QAction("显示主窗口", self)
        act_show.triggered.connect(self._restore_window)
        act_voice = QAction("开关变声 / 原声直通", self)
        act_voice.triggered.connect(self._hotkey_toggle_voice)
        act_dsp = QAction("切纯 DSP 零显存模式 (3A省卡)", self)
        act_dsp.triggered.connect(lambda: self._switch_mode("dsp"))
        act_quit = QAction("完全退出 Mvoice", self)
        act_quit.triggered.connect(self._quit_app)

        menu.addAction(act_show)
        menu.addSeparator()
        menu.addAction(act_voice)
        menu.addAction(act_dsp)
        menu.addSeparator()
        menu.addAction(act_quit)

        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._restore_window()

    def _restore_window(self) -> None:
        self.showNormal()
        self.activateWindow()
        self.raise_()

    def _save_config(self) -> None:
        self.config.save()

    def _refresh_telemetry(self) -> None:
        t = self.audio_engine.get_telemetry()
        self.voice_page.update_telemetry(t)

    def _safe_restore_mic(self) -> None:
        if self.config.audio.auto_switch_default_mic:
            try:
                self.mic_guard.restore_real_mic(self.config.audio.input_device_name)
            except Exception:
                pass

    def _toggle_stream(self) -> None:
        if self.audio_engine.is_running:
            self.audio_engine.stop()
            self._safe_restore_mic()
            self.voice_page.set_running(False)
            InfoBar.info("已停止", "实时音频流已停止，系统默认麦克风已自动还原为真麦克风。", parent=self, duration=2800)
        else:
            try:
                self.audio_engine.start()
                switched = False
                if self.config.audio.auto_switch_default_mic:
                    switched = self.mic_guard.activate_virtual_mic(self.config.audio.input_device_name)
                self.voice_page.set_running(True)
                msg = (
                    "实时变声运行中，已自动将系统默认麦克风切至虚拟麦 (CABLE Output)。"
                    if switched
                    else "实时变声音频流运行中。"
                )
                InfoBar.success("已启动", msg, parent=self, duration=3000)
            except Exception as exc:
                self.voice_page.set_running(False)
                InfoBar.error("启动失败", str(exc), parent=self, duration=5000)

    def _set_voice_enabled(self, enabled: bool) -> None:
        self.audio_engine.set_voice_enabled(enabled)

    def _set_monitor_enabled(self, enabled: bool) -> None:
        self.config.audio.monitor_enabled = enabled
        self._save_config()

    def _on_audio_devices_changed(self) -> None:
        if self.audio_engine.is_running:
            try:
                self.audio_engine.restart()
            except Exception as exc:
                InfoBar.error("音频设备重启失败", str(exc), parent=self, duration=4000)

    def _switch_mode(self, mode: str) -> None:
        ai_loaded = self.ai_engine is not None and self.ai_engine.is_loaded
        if mode == "ai" and not ai_loaded:
            if self.config.ai.active_model_path and Path(self.config.ai.active_model_path).exists():
                self._load_rvc_async(
                    self.config.ai.active_model_path,
                    self.config.ai.active_index_path,
                )
            else:
                first_ai = next(
                    (p for p in self.config.presets if p.mode == "ai" and p.model_path and Path(p.model_path).exists()),
                    None,
                )
                if first_ai is not None:
                    self._activate_preset(first_ai.id)
                    return
                InfoBar.warning(
                    "请先导入 RVC 模型",
                    "请点击「导入 RVC 模型」加载一个音色模型后再切换到 AI 模式。",
                    parent=self,
                    duration=4000,
                )
                self.voice_page.refresh_mode_buttons()
                return

        self.config.ai.mode = mode
        if mode == "dsp" and self.config.ai.unload_vram_on_dsp and ai_loaded and self.ai_engine is not None:
            self.ai_engine.unload_model(keep_base_assets=False)
            InfoBar.info(
                "已切纯 DSP 零显存模式",
                "已自动卸载 AI 模型并释放显存，游戏帧率零负担。",
                parent=self,
                duration=3000,
            )
        self.voice_page.refresh_mode_buttons()
        self._save_config()

    def _unload_vram(self) -> None:
        self.config.ai.mode = "dsp"
        if self.ai_engine is not None:
            self.ai_engine.unload_model(keep_base_assets=False)
        self.voice_page.refresh_mode_buttons()
        self._save_config()
        InfoBar.success("显存已释放", "AI 权重已从 GPU 卸载，当前为纯 DSP 零显存模式。", parent=self, duration=3000)

    def _save_preset_tweaks(self) -> None:
        preset = next(
            (p for p in self.config.presets if p.id == self.config.active_preset_id), None
        )
        if preset is None:
            return
        preset.pitch_semitones = self.config.dsp.pitch_semitones
        preset.formant_shift = self.config.dsp.formant_shift
        preset.reverb_wet = self.config.dsp.reverb_wet
        preset.index_rate = self.config.ai.index_rate
        self._save_config()
        self.voice_page.rebuild_presets()
        InfoBar.success("调音已保存", f"已将当前音高/混响参数保存到「{preset.name}」。", parent=self, duration=2500)

    def _import_rvc_model(self, pth_path: str, index_path: str) -> None:
        src_pth = Path(pth_path)
        RVC_DIR.mkdir(parents=True, exist_ok=True)
        model_dir = RVC_DIR / src_pth.stem
        model_dir.mkdir(parents=True, exist_ok=True)

        dest_pth = model_dir / src_pth.name
        if src_pth.resolve() != dest_pth.resolve():
            shutil.copy2(src_pth, dest_pth)

        dest_idx = ""
        if index_path and Path(index_path).exists():
            src_idx = Path(index_path)
            target_idx = model_dir / src_idx.name
            if src_idx.resolve() != target_idx.resolve():
                shutil.copy2(src_idx, target_idx)
            dest_idx = str(target_idx)

        preset = VoicePreset(
            name=src_pth.stem,
            mode="ai",
            model_path=str(dest_pth),
            index_path=dest_idx,
            pitch_semitones=0.0,
            index_rate=0.35 if dest_idx else 0.0,
            reverb_wet=0.0,
        )
        self.config.presets.insert(0, preset)
        self.config.active_preset_id = preset.id
        self.config.ai.active_model_path = preset.model_path
        self.config.ai.active_index_path = preset.index_path
        self._save_config()
        self.voice_page.rebuild_presets()
        self._load_rvc_async(preset.model_path, preset.index_path)

    def _load_rvc_async(self, model_path: str, index_path: str) -> None:
        if self._model_loader is not None and self._model_loader.isRunning():
            InfoBar.warning("正在加载模型", "请等待当前模型加载完成。", parent=self, duration=2500)
            return

        InfoBar.info("正在加载并预热 RVC 模型...", Path(model_path).stem, parent=self, duration=3000)
        self._model_loader = _ModelLoadWorker(
            self.ai_engine, self.config.ai.fp16, model_path, index_path
        )
        self._model_loader.loaded.connect(self._on_rvc_loaded)
        self._model_loader.failed.connect(self._on_rvc_failed)
        self._model_loader.start()

    def _on_rvc_loaded(self, engine: object, name: str) -> None:
        self.ai_engine = engine  # type: ignore[assignment]
        self.audio_engine.set_ai_engine(self.ai_engine)
        self.config.ai.mode = "ai"
        self.voice_page.refresh_mode_buttons()
        self._save_config()
        InfoBar.success("RVC 音色就绪", f"已启用 AI 音色：{name}（GPU 已预热）", parent=self, duration=3500)

    def _on_rvc_failed(self, err: str) -> None:
        self.voice_page.refresh_mode_buttons()
        InfoBar.error("RVC 模型加载失败", err, parent=self, duration=6000)

    def _activate_preset(self, preset_id: str) -> None:
        preset = next((p for p in self.config.presets if p.id == preset_id), None)
        if preset is None:
            return
        self.config.active_preset_id = preset.id
        self.config.dsp.pitch_semitones = preset.pitch_semitones
        self.config.dsp.formant_shift = preset.formant_shift
        self.config.dsp.reverb_wet = preset.reverb_wet
        self.config.ai.index_rate = preset.index_rate

        if preset.mode == "ai" and preset.model_path:
            self.config.ai.active_model_path = preset.model_path
            self.config.ai.active_index_path = preset.index_path
            self._load_rvc_async(preset.model_path, preset.index_path)
        else:
            self._switch_mode("dsp")

        self.voice_page.sync_sliders_from_config()
        self.voice_page.rebuild_presets()
        self._save_config()

    def _delete_preset(self, preset_id: str) -> None:
        self.config.presets = [p for p in self.config.presets if p.id != preset_id]
        if self.config.active_preset_id == preset_id and self.config.presets:
            self.config.active_preset_id = self.config.presets[0].id
        self._save_config()
        self.voice_page.rebuild_presets()
        self._register_hotkeys()

    def _register_hotkeys(self) -> None:
        self.hotkey_mgr.unregister_all()
        if not self.config.hotkeys.enabled:
            return
        hk = self.config.hotkeys
        if hk.toggle_voice:
            self.hotkey_mgr.register(hk.toggle_voice, self._hotkey_toggle_voice)
        if hk.toggle_dsp_mode:
            self.hotkey_mgr.register(hk.toggle_dsp_mode, self._hotkey_toggle_dsp)
        if hk.toggle_monitor:
            self.hotkey_mgr.register(hk.toggle_monitor, self._hotkey_toggle_monitor)
        if hk.stop_soundboard:
            self.hotkey_mgr.register(hk.stop_soundboard, self.soundboard.stop_all)

        for preset in self.config.presets:
            if preset.hotkey:
                self.hotkey_mgr.register(
                    preset.hotkey, lambda pid=preset.id: self._activate_preset(pid)
                )
        for clip in self.config.soundboard:
            if clip.hotkey:
                self.hotkey_mgr.register(
                    clip.hotkey, lambda c=clip: self.soundboard_page.play_clip(c)
                )

    def _hotkey_toggle_voice(self) -> None:
        new_state = not self.audio_engine.voice_enabled
        self.voice_page.voice_switch.setChecked(new_state)
        self._set_voice_enabled(new_state)

    def _hotkey_toggle_dsp(self) -> None:
        target = "dsp" if self.config.ai.mode == "ai" else "ai"
        self._switch_mode(target)

    def _hotkey_toggle_monitor(self) -> None:
        new_state = not self.config.audio.monitor_enabled
        self.voice_page.monitor_switch.setChecked(new_state)
        self._set_monitor_enabled(new_state)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if not self._quitting and self.config.minimize_to_tray and self.tray.isVisible():
            event.ignore()
            self.hide()
            self.tray.showMessage(
                "Mvoice 已最小化到托盘",
                "实时变声与游戏全局快捷键仍在后台运行，右键托盘图标可退出。",
                QSystemTrayIcon.MessageIcon.Information,
                2500,
            )
            return
        self._cleanup()
        super().closeEvent(event)

    def _cleanup(self) -> None:
        self._timer.stop()
        self.hotkey_mgr.unregister_all()
        self.audio_engine.stop()
        self._safe_restore_mic()
        if self.ai_engine is not None:
            self.ai_engine.unload_model(keep_base_assets=False)
        if self._preloader.isRunning():
            self._preloader.wait(1000)
        self.config.save()
        self.tray.hide()

    def _quit_app(self) -> None:
        self._quitting = True
        self._cleanup()
        QApplication.quit()

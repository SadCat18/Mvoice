"""Main Fluent Design window with lazy AI engines (CUDA/DirectML), 5s self-test, ZIP import, OSD, and tray."""

from __future__ import annotations

import atexit
import logging
import shutil
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import sounddevice as sd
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

from mvoice.audio.devices import list_audio_devices, resolve_device_id
from mvoice.audio.soundboard import SoundboardEngine
from mvoice.audio.stream_engine import RealtimeAudioEngine
from mvoice.audio.win_default_mic import DefaultMicGuard
from mvoice.config import BASE_DIR, RVC_DIR, AppConfig, VoicePreset
from mvoice.dsp.effects import DspEffectChain
from mvoice.dsp.pitch_calibrate import estimate_speaking_f0, recommend_voice_tuning
from mvoice.dsp.vad_denoise import PreDspProcessor
from mvoice.engines.base import BaseVoiceEngine, ConversionParams
from mvoice.hotkeys.win_hotkey import WinGlobalHotkeyManager
from mvoice.ui.pages.offline_page import OfflinePage
from mvoice.ui.pages.settings_page import SettingsPage
from mvoice.ui.pages.soundboard_page import SoundboardPage
from mvoice.ui.pages.voice_page import VoicePage
from mvoice.ui.widgets.osd_toast import GameOsdToast

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class _ModelLoadWorker(QThread):
    loaded = Signal(object, str)
    failed = Signal(str)

    def __init__(
        self,
        engine: BaseVoiceEngine | None,
        engine_kind: str,
        fp16: bool,
        directml_device_id: int,
        model_path: str,
        index_path: str,
    ) -> None:
        super().__init__()
        self._engine = engine
        self._engine_kind = engine_kind
        self._fp16 = fp16
        self._dml_id = directml_device_id
        self._model_path = model_path
        self._index_path = index_path

    def run(self) -> None:
        try:
            if self._engine is None:
                if self._engine_kind == "rvc_onnx":
                    from mvoice.engines.rvc_onnx import RvcOnnxDirectMlEngine

                    self._engine = RvcOnnxDirectMlEngine(device_id=self._dml_id)
                else:
                    from mvoice.engines.rvc_torch import RvcTorchEngine

                    self._engine = RvcTorchEngine(fp16=self._fp16)
            self._engine.load_model(self._model_path, self._index_path)
            self.loaded.emit(self._engine, self._engine.model_name)
        except Exception as exc:
            self.failed.emit(str(exc))


class _StartupPreloadWorker(QThread):
    """Preloads Soundboard PCM clips and warms pure-CPU ONNX VAD + RNNoise off the UI thread."""

    def __init__(
        self,
        config: AppConfig,
        soundboard: SoundboardEngine,
        audio_engine: RealtimeAudioEngine,
    ) -> None:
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


def _record_continuous_mono(
    device_id: int,
    sample_rate: int,
    duration_sec: int,
    status_cb,
    prompt_prefix: str,
) -> np.ndarray:
    """Record unbroken mono audio via a single WASAPI stream (discards Realtek 450ms wakeup zeros!)."""
    import time as _time

    in_ch = RealtimeAudioEngine._pick_stream_channels(device_id, is_input=True, samplerate=sample_rate)
    buf: list[np.ndarray] = []

    def _cb(indata: np.ndarray, frames: int, time_info, status) -> None:
        buf.append(indata[:, 0].copy())

    with sd.InputStream(
        device=device_id,
        samplerate=sample_rate,
        channels=in_ch,
        dtype="float32",
        blocksize=int(sample_rate * 0.02),
        callback=_cb,
    ):
        # Discard Realtek / USB mic initial hardware wakeup silence (~450ms)
        status_cb("准备麦克风...")
        _time.sleep(0.45)
        buf.clear()
        for sec in range(duration_sec, 0, -1):
            status_cb(f"{prompt_prefix} ({sec}s)...")
            _time.sleep(1.0)

    if not buf:
        return np.zeros(sample_rate * duration_sec, dtype=np.float32)
    raw = np.concatenate(buf).astype(np.float32)
    return raw[: sample_rate * duration_sec]


class _SelfTestWorker(QThread):
    """Records 5s continuously from physical mic, runs active AI/DSP chain, and plays back to headphones."""

    status_changed = Signal(str)
    finished_ok = Signal()
    failed = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        ai_engine: BaseVoiceEngine | None,
    ) -> None:
        super().__init__()
        self._config = config
        self._ai_engine = ai_engine

    def run(self) -> None:
        try:
            sr = self._config.audio.sample_rate
            ins, outs = list_audio_devices(prefer_wasapi=True)
            in_dev = resolve_device_id(
                ins,
                self._config.audio.input_device_id,
                self._config.audio.input_device_name,
                prefer_virtual=False,
            )
            mon_dev = resolve_device_id(
                outs,
                self._config.audio.monitor_device_id,
                self._config.audio.monitor_device_name,
                prefer_virtual=False,
            )
            if in_dev is None or mon_dev is None:
                raise RuntimeError("未找到可用的物理麦克风或耳机输出设备。")

            raw = _record_continuous_mono(
                in_dev, sr, 5, self.status_changed.emit, "正在录音，请正常说话"
            )

            self.status_changed.emit("正在应用当前变声管线...")
            pre = PreDspProcessor(sample_rate=sr)
            fx = DspEffectChain(sample_rate=sr)
            dsp_copy = self._config.dsp.__class__(**self._config.dsp.__dict__)
            dsp_copy.vad_enabled = False
            cleaned = pre.process(raw, dsp_copy, input_gain_db=self._config.audio.input_gain_db).audio

            if (
                self._config.ai.mode == "ai"
                and self._ai_engine is not None
                and self._ai_engine.is_loaded
            ):
                params = ConversionParams(
                    pitch_semitones=self._config.dsp.pitch_semitones,
                    formant_shift=self._config.dsp.formant_shift,
                    index_rate=self._config.ai.index_rate,
                    protect=self._config.ai.protect,
                    rms_mix_rate=self._config.ai.rms_mix_rate,
                    f0_method=self._config.ai.f0_method_realtime,
                )
                converted = self._ai_engine.convert_full(cleaned, sr, params)
            else:
                converted = fx.process_pure_dsp(cleaned, self._config.dsp, offline=True)

            final = fx.process_post(
                converted, self._config.dsp, output_gain_db=self._config.audio.output_gain_db
            )

            self.status_changed.emit("正在回放队友实际听到的变声效果...")
            out_ch = RealtimeAudioEngine._pick_stream_channels(mon_dev, is_input=False, samplerate=sr)
            playback = np.repeat(final[:, None], out_ch, axis=1)
            sd.play(playback, samplerate=sr, device=mon_dev)
            sd.wait()
            self.finished_ok.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class _PitchCalibrateWorker(QThread):
    """Records 3s of continuous normal speech, estimates speaking F0, and recommends pitch + formant."""

    status_changed = Signal(str)
    finished_ok = Signal(float, float, float, str)  # user_f0, rec_pitch, rec_formant, preset_name
    failed = Signal(str)

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self._config = config

    def run(self) -> None:
        try:
            sr = self._config.audio.sample_rate
            ins, _ = list_audio_devices(prefer_wasapi=True)
            in_dev = resolve_device_id(
                ins,
                self._config.audio.input_device_id,
                self._config.audio.input_device_name,
                prefer_virtual=False,
            )
            if in_dev is None:
                raise RuntimeError("未找到可用的物理麦克风设备。")

            raw = _record_continuous_mono(
                in_dev, sr, 3, self.status_changed.emit, "请正常说话测音高"
            )

            self.status_changed.emit("正在分析声线基频...")
            user_f0, _ = estimate_speaking_f0(raw, sample_rate=sr)
            preset = next(
                (p for p in self._config.presets if p.id == self._config.active_preset_id),
                self._config.presets[0],
            )
            rec_pitch, rec_formant, _ = recommend_voice_tuning(user_f0, preset)
            self.finished_ok.emit(user_f0, rec_pitch, rec_formant, preset.name)
        except Exception as exc:
            self.failed.emit(str(exc))


class MvoiceMainWindow(FluentWindow):
    """Mvoice Win11 Fluent Dark main window."""

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self._quitting = False
        self._model_loader: _ModelLoadWorker | None = None
        self._self_tester: _SelfTestWorker | None = None
        self._pitch_calibrator: _PitchCalibrateWorker | None = None
        self._was_running_before_selftest = False
        self.ai_engine: BaseVoiceEngine | None = None
        self._active_engine_kind: str = config.ai.engine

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

        # Game-safe non-stealing OSD overlay
        self.osd = GameOsdToast()

        # Navigation pages
        self.voice_page = VoicePage(config, self)
        self.soundboard_page = SoundboardPage(
            config,
            self.soundboard,
            is_stream_running=lambda: self.audio_engine.is_running,
            parent=self,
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
        self.voice_page.selfTestRequested.connect(self._start_self_test)
        self.voice_page.pitchCalibrateRequested.connect(self._start_pitch_calibrate)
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
        self.settings_page.engineBackendChanged.connect(self._on_engine_backend_changed)
        self.settings_page.hotkeysChanged.connect(self._register_hotkeys)

        # Global hotkeys & system tray
        self.hotkey_mgr = WinGlobalHotkeyManager(QApplication.instance())
        self._register_hotkeys()
        self._setup_tray()

        # Async preload Soundboard + ONNX VAD + RNNoise right after window paints
        self._preloader = _StartupPreloadWorker(config, self.soundboard, self.audio_engine)
        QTimer.singleShot(120, self._preloader.start)

        # 50ms telemetry & soundboard progress refresh timer
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._refresh_telemetry)
        self._timer.start()

    def _show_osd(self, title: str, subtitle: str = "", accent: str = "#3B82F6") -> None:
        if self.config.osd_enabled:
            self.osd.show_message(title, subtitle, accent=accent)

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
        self.soundboard_page.update_progress(self.soundboard.get_playback_progress())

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

    def _start_self_test(self) -> None:
        if self._self_tester is not None and self._self_tester.isRunning():
            return
        self._was_running_before_selftest = self.audio_engine.is_running
        if self._was_running_before_selftest:
            self.audio_engine.stop()
            self.voice_page.set_running(False)

        self.voice_page.self_test_btn.setEnabled(False)
        self.voice_page.start_btn.setEnabled(False)
        self._self_tester = _SelfTestWorker(self.config, self.ai_engine)
        self._self_tester.status_changed.connect(
            lambda txt: self.voice_page.self_test_btn.setText(txt)
        )
        self._self_tester.finished_ok.connect(self._on_self_test_done)
        self._self_tester.failed.connect(self._on_self_test_failed)
        self._self_tester.start()

    def _on_self_test_done(self) -> None:
        self.voice_page.self_test_btn.setText("录 5 秒自测回放")
        self.voice_page.self_test_btn.setEnabled(True)
        self.voice_page.start_btn.setEnabled(True)
        if self._was_running_before_selftest:
            try:
                self.audio_engine.start()
                self.voice_page.set_running(True)
            except Exception:
                pass
        InfoBar.success("自测回放完成", "刚刚听到的就是队友/微信对方实际听到的效果！", parent=self, duration=3000)

    def _on_self_test_failed(self, err: str) -> None:
        self.voice_page.self_test_btn.setText("录 5 秒自测回放")
        self.voice_page.self_test_btn.setEnabled(True)
        self.voice_page.start_btn.setEnabled(True)
        InfoBar.error("自测失败", err, parent=self, duration=4500)

    def _start_pitch_calibrate(self) -> None:
        if self._pitch_calibrator is not None and self._pitch_calibrator.isRunning():
            return
        self._was_running_before_selftest = self.audio_engine.is_running
        if self._was_running_before_selftest:
            self.audio_engine.stop()
            self.voice_page.set_running(False)

        self.voice_page.pitch_cal_btn.setEnabled(False)
        self.voice_page.self_test_btn.setEnabled(False)
        self.voice_page.start_btn.setEnabled(False)
        self._pitch_calibrator = _PitchCalibrateWorker(self.config)
        self._pitch_calibrator.status_changed.connect(
            lambda txt: self.voice_page.pitch_cal_btn.setText(txt)
        )
        self._pitch_calibrator.finished_ok.connect(self._on_pitch_cal_done)
        self._pitch_calibrator.failed.connect(self._on_pitch_cal_failed)
        self._pitch_calibrator.start()

    def _on_pitch_cal_done(
        self, user_f0: float, rec_pitch: float, rec_formant: float, preset_name: str
    ) -> None:
        self.voice_page.pitch_cal_btn.setText("3 秒测音高匹配")
        self.voice_page.pitch_cal_btn.setEnabled(True)
        self.voice_page.self_test_btn.setEnabled(True)
        self.voice_page.start_btn.setEnabled(True)

        self.config.dsp.pitch_semitones = rec_pitch
        self.config.dsp.formant_shift = rec_formant
        preset = next(
            (p for p in self.config.presets if p.id == self.config.active_preset_id), None
        )
        if preset is not None:
            preset.pitch_semitones = rec_pitch
            preset.formant_shift = rec_formant
        self.voice_page.sync_sliders_from_config()
        self.voice_page.rebuild_presets()
        self._save_config()

        if self._was_running_before_selftest:
            try:
                self.audio_engine.start()
                self.voice_page.set_running(True)
            except Exception:
                pass
        InfoBar.success(
            "音高自动匹配完成",
            f"你的基频约 {user_f0:.0f} Hz，已为「{preset_name}」设为 音高 {rec_pitch:+.1f} 半音 · 共振峰 {rec_formant:+.2f}！",
            parent=self,
            duration=5000,
        )

    def _on_pitch_cal_failed(self, err: str) -> None:
        self.voice_page.pitch_cal_btn.setText("3 秒测音高匹配")
        self.voice_page.pitch_cal_btn.setEnabled(True)
        self.voice_page.self_test_btn.setEnabled(True)
        self.voice_page.start_btn.setEnabled(True)
        InfoBar.warning("测音高未完成", err, parent=self, duration=4500)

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

    def _on_engine_backend_changed(self) -> None:
        """Switch cleanly between PyTorch CUDA FP16 and ONNX DirectML Intel iGPU."""
        was_ai = self.config.ai.mode == "ai"
        old_path = self.config.ai.active_model_path
        old_idx = self.config.ai.active_index_path

        if self.ai_engine is not None:
            self.ai_engine.unload_model(keep_base_assets=False)
        self.ai_engine = None
        self.audio_engine.set_ai_engine(None)
        self._active_engine_kind = self.config.ai.engine

        if was_ai and old_path and Path(old_path).exists():
            self._load_rvc_async(old_path, old_idx)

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
                    (
                        p
                        for p in self.config.presets
                        if p.mode == "ai" and p.model_path and Path(p.model_path).exists()
                    ),
                    None,
                )
                if first_ai is not None:
                    self._activate_preset(first_ai.id)
                    return
                InfoBar.warning(
                    "请先导入 RVC 模型",
                    "请点击「导入 RVC (.pth / .zip)」加载一个音色模型后再切换到 AI 模式。",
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
            self._show_osd("⚡ 纯 DSP 零显存模式", "AI 显存已释放 · 3A 省卡", accent="#22C55E")
        elif mode == "ai":
            self._show_osd("🤖 AI 音色模式", self.ai_engine.model_name if self.ai_engine else "", accent="#A855F7")
        self.voice_page.refresh_mode_buttons()
        self._save_config()

    def _unload_vram(self) -> None:
        self.config.ai.mode = "dsp"
        if self.ai_engine is not None:
            self.ai_engine.unload_model(keep_base_assets=False)
        self.voice_page.refresh_mode_buttons()
        self._save_config()
        InfoBar.success("显存已释放", "AI 权重已从 GPU 卸载，当前为纯 DSP 零显存模式。", parent=self, duration=3000)
        self._show_osd("🧹 GPU 显存已释放", "已切换至纯 DSP 模式", accent="#22C55E")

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

    def _import_rvc_model(self, pth_or_zip: str, index_path: str) -> None:
        src = Path(pth_or_zip)
        RVC_DIR.mkdir(parents=True, exist_ok=True)
        model_dir = RVC_DIR / src.stem
        model_dir.mkdir(parents=True, exist_ok=True)

        dest_pth: Path | None = None
        dest_idx = ""

        if src.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(src, "r") as zf:
                    for member in zf.namelist():
                        if "__MACOSX" in member or member.endswith("/"):
                            continue
                        low = member.lower()
                        if low.endswith(".pth"):
                            out_p = model_dir / Path(member).name
                            with zf.open(member) as s, open(out_p, "wb") as d:
                                d.write(s.read())
                            dest_pth = out_p
                        elif low.endswith(".index"):
                            out_i = model_dir / Path(member).name
                            with zf.open(member) as s, open(out_i, "wb") as d:
                                d.write(s.read())
                            dest_idx = str(out_i)
            except Exception as exc:
                InfoBar.error("压缩包解压失败", str(exc), parent=self, duration=5000)
                return
            if dest_pth is None:
                InfoBar.warning("未找到模型文件", "该 .zip 压缩包里不包含 .pth 模型文件。", parent=self, duration=4000)
                return
        else:
            dest_pth = model_dir / src.name
            if src.resolve() != dest_pth.resolve():
                shutil.copy2(src, dest_pth)
            if index_path and Path(index_path).exists():
                src_idx = Path(index_path)
                target_idx = model_dir / src_idx.name
                if src_idx.resolve() != target_idx.resolve():
                    shutil.copy2(src_idx, target_idx)
                dest_idx = str(target_idx)

        preset = VoicePreset(
            name=src.stem,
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

        if self._active_engine_kind != self.config.ai.engine:
            if self.ai_engine is not None:
                self.ai_engine.unload_model(keep_base_assets=False)
            self.ai_engine = None
            self.audio_engine.set_ai_engine(None)
            self._active_engine_kind = self.config.ai.engine

        # Detach engine from live audio worker while swapping weights to avoid CUDA Graph race conditions
        self.audio_engine.set_ai_engine(None)
        hint = (
            "正在导出/加载至 Intel 核显 (DirectML)..."
            if self.config.ai.engine == "rvc_onnx"
            else "正在加载并预热 RVC 模型..."
        )
        InfoBar.info(hint, Path(model_path).stem, parent=self, duration=3500)
        self._model_loader = _ModelLoadWorker(
            self.ai_engine,
            self.config.ai.engine,
            self.config.ai.fp16,
            self.config.ai.directml_device_id,
            model_path,
            index_path,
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
        dev = self.ai_engine.capabilities.device_label if self.ai_engine else ""
        InfoBar.success("RVC 音色就绪", f"已启用：{name} ({dev})", parent=self, duration=3500)
        self._show_osd(f"🎤 {name}", f"音高 {self.config.dsp.pitch_semitones:+.1f} · {dev}", accent="#A855F7")

    def _on_rvc_failed(self, err: str) -> None:
        if self.ai_engine is not None and self.ai_engine.is_loaded:
            self.audio_engine.set_ai_engine(self.ai_engine)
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
            self._show_osd(
                f"⚡ {preset.name}",
                f"纯 DSP · 音高 {preset.pitch_semitones:+.1f}",
                accent="#22C55E",
            )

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
            self.hotkey_mgr.register(hk.stop_soundboard, self._hotkey_stop_soundboard)

        for preset in self.config.presets:
            if preset.hotkey:
                self.hotkey_mgr.register(
                    preset.hotkey, lambda pid=preset.id: self._activate_preset(pid)
                )
        for clip in self.config.soundboard:
            if clip.hotkey:
                self.hotkey_mgr.register(
                    clip.hotkey, lambda c=clip: self._hotkey_play_clip(c)
                )

    def _hotkey_toggle_voice(self) -> None:
        new_state = not self.audio_engine.voice_enabled
        self.voice_page.voice_switch.setChecked(new_state)
        self._set_voice_enabled(new_state)
        self._show_osd(
            "🎙️ 变声已开启" if new_state else "🔊 已切回原声直通",
            "快捷键 Ctrl+Alt+V",
            accent="#3B82F6" if new_state else "#94A3B8",
        )

    def _hotkey_toggle_dsp(self) -> None:
        target = "dsp" if self.config.ai.mode == "ai" else "ai"
        self._switch_mode(target)

    def _hotkey_toggle_monitor(self) -> None:
        new_state = not self.config.audio.monitor_enabled
        self.voice_page.monitor_switch.setChecked(new_state)
        self._set_monitor_enabled(new_state)
        self._show_osd(
            "🎧 耳返监听已开" if new_state else "🎧 耳返监听已关",
            "快捷键 Ctrl+Alt+M",
            accent="#38BDF8" if new_state else "#64748B",
        )

    def _hotkey_stop_soundboard(self) -> None:
        self.soundboard.stop_all()
        self._show_osd("⏹ 音效板已停止", "", accent="#EF4444")

    def _hotkey_play_clip(self, clip) -> None:
        self.soundboard_page.play_clip(clip)
        self._show_osd(f"🎵 {clip.name}", "音效板播放中", accent=clip.color or "#3B82F6")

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
        self.osd.close()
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

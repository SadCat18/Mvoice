"""Real-time Voice Console page: start/stop, AI/DSP mode, presets, and live mixer."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    FluentIcon,
    InfoBar,
    PrimaryPushButton,
    PushButton,
    ScrollArea,
    SegmentedWidget,
    Slider,
    StrongBodyLabel,
    SubtitleLabel,
    SwitchButton,
    TitleLabel,
)

from mvoice.audio.stream_engine import AudioTelemetry
from mvoice.config import AppConfig, VoicePreset
from mvoice.ui.widgets.meter_bar import TelemetryHudCard


class _LabeledSlider(QWidget):
    valueChangedFloat = Signal(float)

    def __init__(
        self,
        title: str,
        min_val: float,
        max_val: float,
        step: float,
        initial: float,
        unit: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._step = step
        self._unit = unit
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(4)

        hdr = QHBoxLayout()
        self.title_lbl = BodyLabel(title)
        self.val_lbl = CaptionLabel("")
        hdr.addWidget(self.title_lbl)
        hdr.addStretch(1)
        hdr.addWidget(self.val_lbl)
        layout.addLayout(hdr)

        self.slider = Slider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(int(round(min_val / step)))
        self.slider.setMaximum(int(round(max_val / step)))
        self.slider.setValue(int(round(initial / step)))
        self.slider.valueChanged.connect(self._on_change)
        layout.addWidget(self.slider)
        self._update_label(initial)

    def _update_label(self, val: float) -> None:
        if abs(self._step) >= 1.0:
            txt = f"{val:.0f}{self._unit}"
        elif abs(self._step) >= 0.1:
            txt = f"{val:+.1f}{self._unit}" if self._unit in (" 半音", " dB") else f"{val:.1f}{self._unit}"
        else:
            txt = f"{val:.2f}{self._unit}"
        self.val_lbl.setText(txt)

    def _on_change(self, iv: int) -> None:
        val = iv * self._step
        self._update_label(val)
        self.valueChangedFloat.emit(val)

    def set_float(self, val: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(val / self._step)))
        self._update_label(val)
        self.slider.blockSignals(False)


class VoicePage(ScrollArea):
    """Main live voice changer control console."""

    startStopRequested = Signal()
    voiceToggleRequested = Signal(bool)
    monitorToggleRequested = Signal(bool)
    modeSwitchRequested = Signal(str)  # "ai" | "dsp"
    presetSelected = Signal(str)  # preset id
    importRvcRequested = Signal(str, str)  # pth_path, index_path
    unloadVramRequested = Signal()
    deletePresetRequested = Signal(str)
    configChanged = Signal()

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.setObjectName("voicePage")
        self.setWidgetResizable(True)
        self.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        self.setWidget(container)

        root = QVBoxLayout(container)
        root.setContentsMargins(24, 20, 24, 24)
        root.setSpacing(16)

        # Header + Hero Controls
        hdr = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title_box.addWidget(TitleLabel("实时变声控制台"))
        title_box.addWidget(
            CaptionLabel("RVC v2 AI 音色转换 + 零显存纯 DSP 兜底 + Silero VAD 静音省卡")
        )
        hdr.addLayout(title_box)
        hdr.addStretch(1)

        self.start_btn = PrimaryPushButton(FluentIcon.PLAY, "启动实时变声")
        self.start_btn.setFixedHeight(40)
        self.start_btn.setMinimumWidth(150)
        self.start_btn.clicked.connect(self.startStopRequested.emit)
        hdr.addWidget(self.start_btn)
        root.addLayout(hdr)

        # Live Telemetry HUD
        self.hud = TelemetryHudCard()
        root.addWidget(self.hud)

        # Quick Toggle Strip
        quick_card = CardWidget()
        q_lay = QHBoxLayout(quick_card)
        q_lay.setContentsMargins(16, 12, 16, 12)
        q_lay.setSpacing(18)

        self.voice_switch = SwitchButton("变声生效")
        self.voice_switch.setOnText("变声已开启")
        self.voice_switch.setOffText("原声直通")
        self.voice_switch.setChecked(True)
        self.voice_switch.checkedChanged.connect(self.voiceToggleRequested.emit)
        q_lay.addWidget(self.voice_switch)

        self.monitor_switch = SwitchButton("耳机监听")
        self.monitor_switch.setOnText("监听已开")
        self.monitor_switch.setOffText("监听关闭")
        self.monitor_switch.setChecked(config.audio.monitor_enabled)
        self.monitor_switch.checkedChanged.connect(self.monitorToggleRequested.emit)
        q_lay.addWidget(self.monitor_switch)

        q_lay.addStretch(1)

        self.mode_segment = SegmentedWidget()
        self.mode_segment.addItem("ai", "AI 音色模式", lambda: self.modeSwitchRequested.emit("ai"))
        self.mode_segment.addItem("dsp", "纯 DSP 零显存 (3A省卡)", lambda: self.modeSwitchRequested.emit("dsp"))
        self.unload_btn = PushButton(FluentIcon.DELETE, "释放显存")
        self.unload_btn.clicked.connect(self.unloadVramRequested.emit)
        q_lay.addWidget(self.mode_segment)
        q_lay.addWidget(self.unload_btn)
        root.addWidget(quick_card)

        # Voice Presets & RVC Models Section
        preset_hdr = QHBoxLayout()
        preset_hdr.addWidget(SubtitleLabel("音色预设与 RVC 模型"))
        preset_hdr.addStretch(1)
        self.import_btn = PrimaryPushButton(FluentIcon.ADD, "导入 RVC 模型 (.pth)")
        self.import_btn.clicked.connect(self._on_import_rvc)
        preset_hdr.addWidget(self.import_btn)
        root.addLayout(preset_hdr)

        self.preset_grid_host = QWidget()
        self.preset_grid = QGridLayout(self.preset_grid_host)
        self.preset_grid.setContentsMargins(0, 0, 0, 0)
        self.preset_grid.setSpacing(12)
        root.addWidget(self.preset_grid_host)

        # Live Mixer & DSP Controls (2 columns)
        mixer_row = QHBoxLayout()
        mixer_row.setSpacing(14)

        # Left Card: Pitch / AI / Tone
        left_card = CardWidget()
        l_lay = QVBoxLayout(left_card)
        l_lay.setContentsMargins(16, 14, 16, 14)
        l_lay.setSpacing(10)
        l_lay.addWidget(StrongBodyLabel("音色与变调调节"))

        self.pitch_slider = _LabeledSlider(
            "音高偏移 (Pitch)", -12.0, 12.0, 0.5, config.dsp.pitch_semitones, " 半音"
        )
        self.pitch_slider.valueChangedFloat.connect(self._set_pitch)
        l_lay.addWidget(self.pitch_slider)

        self.formant_slider = _LabeledSlider(
            "共振峰/明亮度 (纯 DSP)", -1.0, 1.0, 0.05, config.dsp.formant_shift
        )
        self.formant_slider.valueChangedFloat.connect(self._set_formant)
        l_lay.addWidget(self.formant_slider)

        self.index_slider = _LabeledSlider(
            "RVC 检索权重 (Index Rate)", 0.0, 1.0, 0.05, config.ai.index_rate
        )
        self.index_slider.valueChangedFloat.connect(self._set_index_rate)
        l_lay.addWidget(self.index_slider)

        self.protect_slider = _LabeledSlider(
            "清辅音保护 (Protect)", 0.0, 0.5, 0.02, config.ai.protect
        )
        self.protect_slider.valueChangedFloat.connect(self._set_protect)
        l_lay.addWidget(self.protect_slider)

        self.reverb_slider = _LabeledSlider(
            "空间混响 (Reverb)", 0.0, 0.6, 0.02, config.dsp.reverb_wet
        )
        self.reverb_slider.valueChangedFloat.connect(self._set_reverb)
        l_lay.addWidget(self.reverb_slider)
        mixer_row.addWidget(left_card, 1)

        # Right Card: Noise Suppression / VAD / Gains
        right_card = CardWidget()
        r_lay = QVBoxLayout(right_card)
        r_lay.setContentsMargins(16, 14, 16, 14)
        r_lay.setSpacing(10)
        r_lay.addWidget(StrongBodyLabel("降噪、静音门控与增益"))

        sw_row = QHBoxLayout()
        sw_row.setSpacing(10)
        sw_row.addWidget(BodyLabel("AI/频谱降噪"))
        self.denoise_sw = SwitchButton()
        self.denoise_sw.setOnText("开")
        self.denoise_sw.setOffText("关")
        self.denoise_sw.setChecked(config.dsp.denoise_enabled)
        self.denoise_sw.checkedChanged.connect(self._set_denoise_enabled)
        sw_row.addWidget(self.denoise_sw)
        sw_row.addStretch(1)
        sw_row.addWidget(BodyLabel("VAD 静音省显存"))
        self.vad_sw = SwitchButton()
        self.vad_sw.setOnText("开")
        self.vad_sw.setOffText("关")
        self.vad_sw.setChecked(config.dsp.vad_enabled)
        self.vad_sw.checkedChanged.connect(self._set_vad_enabled)
        sw_row.addWidget(self.vad_sw)
        r_lay.addLayout(sw_row)

        self.denoise_slider = _LabeledSlider(
            "降噪强度", 0.0, 1.0, 0.05, config.dsp.denoise_strength
        )
        self.denoise_slider.valueChangedFloat.connect(self._set_denoise_strength)
        r_lay.addWidget(self.denoise_slider)

        self.vad_slider = _LabeledSlider(
            "VAD 触发灵敏度阈值", 0.1, 0.9, 0.05, config.dsp.vad_threshold
        )
        self.vad_slider.valueChangedFloat.connect(self._set_vad_threshold)
        r_lay.addWidget(self.vad_slider)

        self.in_gain_slider = _LabeledSlider(
            "麦克风输入增益", -12.0, 18.0, 0.5, config.audio.input_gain_db, " dB"
        )
        self.in_gain_slider.valueChangedFloat.connect(self._set_in_gain)
        r_lay.addWidget(self.in_gain_slider)

        self.out_gain_slider = _LabeledSlider(
            "虚拟麦输出增益", -12.0, 12.0, 0.5, config.audio.output_gain_db, " dB"
        )
        self.out_gain_slider.valueChangedFloat.connect(self._set_out_gain)
        r_lay.addWidget(self.out_gain_slider)

        self.mon_gain_slider = _LabeledSlider(
            "耳机监听音量", -24.0, 6.0, 0.5, config.audio.monitor_gain_db, " dB"
        )
        self.mon_gain_slider.valueChangedFloat.connect(self._set_mon_gain)
        r_lay.addWidget(self.mon_gain_slider)

        mixer_row.addWidget(right_card, 1)
        root.addLayout(mixer_row)
        root.addStretch(1)

        self.rebuild_presets()
        self.refresh_mode_buttons()

    def set_running(self, running: bool) -> None:
        if running:
            self.start_btn.setText("停止实时变声")
            self.start_btn.setIcon(FluentIcon.PAUSE)
        else:
            self.start_btn.setText("启动实时变声")
            self.start_btn.setIcon(FluentIcon.PLAY)

    def refresh_mode_buttons(self) -> None:
        key = "ai" if self.config.ai.mode == "ai" else "dsp"
        self.mode_segment.blockSignals(True)
        self.mode_segment.setCurrentItem(key)
        self.mode_segment.blockSignals(False)

    def sync_sliders_from_config(self) -> None:
        self.pitch_slider.set_float(self.config.dsp.pitch_semitones)
        self.formant_slider.set_float(self.config.dsp.formant_shift)
        self.index_slider.set_float(self.config.ai.index_rate)
        self.protect_slider.set_float(self.config.ai.protect)
        self.reverb_slider.set_float(self.config.dsp.reverb_wet)
        self.refresh_mode_buttons()

    def rebuild_presets(self) -> None:
        while self.preset_grid.count():
            item = self.preset_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        cols = 4
        for idx, preset in enumerate(self.config.presets):
            card = self._make_preset_card(preset)
            self.preset_grid.addWidget(card, idx // cols, idx % cols)

    def _make_preset_card(self, preset: VoicePreset) -> CardWidget:
        card = CardWidget()
        is_active = preset.id == self.config.active_preset_id
        if is_active:
            card.setStyleSheet(
                "CardWidget { border: 1.5px solid #3B82F6; background-color: rgba(59,130,246,0.14); border-radius: 8px; }"
            )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        top = QHBoxLayout()
        badge = QLabel("AI RVC" if preset.mode == "ai" else "纯 DSP")
        badge.setStyleSheet(
            "background-color: rgba(168,85,247,0.28); color: #E9D5FF; padding: 2px 6px; border-radius: 4px; font-size: 10px; font-weight: 600;"
            if preset.mode == "ai"
            else "background-color: rgba(34,197,94,0.22); color: #BBF7D0; padding: 2px 6px; border-radius: 4px; font-size: 10px; font-weight: 600;"
        )
        top.addWidget(badge)
        top.addStretch(1)
        if preset.hotkey:
            hk = CaptionLabel(preset.hotkey)
            top.addWidget(hk)
        lay.addLayout(top)

        lay.addWidget(StrongBodyLabel(preset.name))
        meta = CaptionLabel(f"音高 {preset.pitch_semitones:+.1f} | 混响 {int(preset.reverb_wet * 100)}%")
        lay.addWidget(meta)

        btns = QHBoxLayout()
        use_btn = PushButton("启用" if not is_active else "当前使用")
        use_btn.clicked.connect(lambda _=False, pid=preset.id: self.presetSelected.emit(pid))
        btns.addWidget(use_btn, 1)
        if not preset.id.startswith("dsp-"):
            del_btn = PushButton("删")
            del_btn.setFixedWidth(36)
            del_btn.clicked.connect(lambda _=False, pid=preset.id: self.deletePresetRequested.emit(pid))
            btns.addWidget(del_btn)
        lay.addLayout(btns)
        return card

    def _on_import_rvc(self) -> None:
        pth, _ = QFileDialog.getOpenFileName(
            self, "选择 RVC v2 模型文件 (.pth)", "", "RVC 模型 (*.pth)"
        )
        if not pth:
            return
        # Auto-look for matching .index in the same folder
        pth_path = Path(pth)
        candidates = list(pth_path.parent.glob("*.index"))
        index_path = ""
        if len(candidates) == 1:
            index_path = str(candidates[0])
        elif len(candidates) > 1:
            idx_file, _ = QFileDialog.getOpenFileName(
                self, "可选：选择配套特征索引 (.index)，取消则跳过", str(pth_path.parent), "FAISS 索引 (*.index)"
            )
            index_path = idx_file
        self.importRvcRequested.emit(pth, index_path)

    def update_telemetry(self, t: AudioTelemetry) -> None:
        self.hud.update_telemetry(t)

    def _set_pitch(self, v: float) -> None:
        self.config.dsp.pitch_semitones = v
        self.configChanged.emit()

    def _set_formant(self, v: float) -> None:
        self.config.dsp.formant_shift = v
        self.configChanged.emit()

    def _set_index_rate(self, v: float) -> None:
        self.config.ai.index_rate = v
        self.configChanged.emit()

    def _set_protect(self, v: float) -> None:
        self.config.ai.protect = v
        self.configChanged.emit()

    def _set_reverb(self, v: float) -> None:
        self.config.dsp.reverb_wet = v
        self.configChanged.emit()

    def _set_denoise_enabled(self, v: bool) -> None:
        self.config.dsp.denoise_enabled = v
        self.configChanged.emit()

    def _set_vad_enabled(self, v: bool) -> None:
        self.config.dsp.vad_enabled = v
        self.configChanged.emit()

    def _set_denoise_strength(self, v: float) -> None:
        self.config.dsp.denoise_strength = v
        self.configChanged.emit()

    def _set_vad_threshold(self, v: float) -> None:
        self.config.dsp.vad_threshold = v
        self.configChanged.emit()

    def _set_in_gain(self, v: float) -> None:
        self.config.audio.input_gain_db = v
        self.configChanged.emit()

    def _set_out_gain(self, v: float) -> None:
        self.config.audio.output_gain_db = v
        self.configChanged.emit()

    def _set_mon_gain(self, v: float) -> None:
        self.config.audio.monitor_gain_db = v
        self.configChanged.emit()

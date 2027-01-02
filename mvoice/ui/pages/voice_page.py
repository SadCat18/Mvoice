"""Real-time Voice Console page: start/stop, AI/DSP mode, filtered preset cards, and live mixer."""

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
    PrimaryPushButton,
    PushButton,
    ScrollArea,
    SegmentedWidget,
    Slider,
    StrongBodyLabel,
    SubtitleLabel,
    SwitchButton,
    TitleLabel,
    ToolButton,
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
        self.val_lbl = QLabel("")
        self.val_lbl.setStyleSheet("color: #93C5FD; font-size: 12px; font-weight: 600;")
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
            txt = (
                f"{val:+.1f}{self._unit}"
                if self._unit in (" 半音", " dB")
                else f"{val:.1f}{self._unit}"
            )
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
    selfTestRequested = Signal()
    pitchCalibrateRequested = Signal()
    voiceToggleRequested = Signal(bool)
    monitorToggleRequested = Signal(bool)
    modeSwitchRequested = Signal(str)  # "ai" | "dsp"
    presetSelected = Signal(str)  # preset id
    importRvcRequested = Signal(str, str)  # pth_or_zip_path, index_path
    savePresetTweaksRequested = Signal()
    unloadVramRequested = Signal()
    deletePresetRequested = Signal(str)
    configChanged = Signal()

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._filter_mode = "all"
        self.setObjectName("voicePage")
        self.setWidgetResizable(True)
        self.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        self.setWidget(container)

        root = QVBoxLayout(container)
        root.setContentsMargins(24, 18, 24, 24)
        root.setSpacing(14)

        # Header + Hero CTA
        hdr = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title_box.addWidget(TitleLabel("实时变声控制台"))
        title_box.addWidget(
            CaptionLabel("RVC v2 旗舰引擎 (RMVPE + 1.5s 长上下文 + skip_head) · 纯 DSP 零显存兜底")
        )
        hdr.addLayout(title_box)
        hdr.addStretch(1)

        self.pitch_cal_btn = PushButton(FluentIcon.SPEED_HIGH, "3 秒测音高匹配")
        self.pitch_cal_btn.setFixedHeight(42)
        self.pitch_cal_btn.clicked.connect(self.pitchCalibrateRequested.emit)
        hdr.addWidget(self.pitch_cal_btn)

        self.self_test_btn = PushButton(FluentIcon.MICROPHONE, "录 5 秒自测回放")
        self.self_test_btn.setFixedHeight(42)
        self.self_test_btn.clicked.connect(self.selfTestRequested.emit)
        hdr.addWidget(self.self_test_btn)

        self.start_btn = PrimaryPushButton(FluentIcon.PLAY, "启动实时变声")
        self.start_btn.setFixedHeight(42)
        self.start_btn.setMinimumWidth(164)
        self.start_btn.clicked.connect(self.startStopRequested.emit)
        hdr.addWidget(self.start_btn)
        root.addLayout(hdr)

        # Live Telemetry HUD
        self.hud = TelemetryHudCard()
        root.addWidget(self.hud)

        # Quick Toggle Strip
        quick_card = CardWidget()
        q_lay = QHBoxLayout(quick_card)
        q_lay.setContentsMargins(18, 12, 18, 12)
        q_lay.setSpacing(16)

        q_lay.addWidget(BodyLabel("变声"))
        self.voice_switch = SwitchButton()
        self.voice_switch.setOnText("已开启")
        self.voice_switch.setOffText("原声直通")
        self.voice_switch.setChecked(True)
        self.voice_switch.checkedChanged.connect(self.voiceToggleRequested.emit)
        q_lay.addWidget(self.voice_switch)

        q_lay.addSpacing(8)
        q_lay.addWidget(BodyLabel("耳返监听"))
        self.monitor_switch = SwitchButton()
        self.monitor_switch.setOnText("开")
        self.monitor_switch.setOffText("关")
        self.monitor_switch.setChecked(config.audio.monitor_enabled)
        self.monitor_switch.checkedChanged.connect(self.monitorToggleRequested.emit)
        q_lay.addWidget(self.monitor_switch)

        q_lay.addStretch(1)

        self.mode_segment = SegmentedWidget()
        self.mode_segment.addItem("ai", "AI 音色模式", lambda: self.modeSwitchRequested.emit("ai"))
        self.mode_segment.addItem(
            "dsp", "纯 DSP 零显存 (3A省卡)", lambda: self.modeSwitchRequested.emit("dsp")
        )
        self.unload_btn = PushButton(FluentIcon.DELETE, "释放显存")
        self.unload_btn.clicked.connect(self.unloadVramRequested.emit)
        q_lay.addWidget(self.mode_segment)
        q_lay.addWidget(self.unload_btn)
        root.addWidget(quick_card)

        # Voice Presets Section with Filter Tabs
        preset_hdr = QHBoxLayout()
        preset_hdr.addWidget(SubtitleLabel("音色库与预设"))
        preset_hdr.addSpacing(12)
        self.filter_seg = SegmentedWidget()
        self.filter_seg.addItem("all", "全部", lambda: self._set_filter("all"))
        self.filter_seg.addItem("ai", "AI RVC", lambda: self._set_filter("ai"))
        self.filter_seg.addItem("dsp", "纯 DSP", lambda: self._set_filter("dsp"))
        self.filter_seg.setCurrentItem("all")
        preset_hdr.addWidget(self.filter_seg)
        preset_hdr.addStretch(1)

        self.save_tweak_btn = PushButton(FluentIcon.SAVE, "保存当前调音")
        self.save_tweak_btn.clicked.connect(self.savePresetTweaksRequested.emit)
        self.import_btn = PrimaryPushButton(FluentIcon.ADD, "导入 RVC (.pth / .zip)")
        self.import_btn.clicked.connect(self._on_import_rvc)
        preset_hdr.addWidget(self.save_tweak_btn)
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

        left_card = CardWidget()
        l_lay = QVBoxLayout(left_card)
        l_lay.setContentsMargins(18, 16, 18, 16)
        l_lay.setSpacing(10)
        l_lay.addWidget(StrongBodyLabel("音色与变调调节"))

        self.pitch_slider = _LabeledSlider(
            "音高偏移 (男变女建议 +8~+12)", -12.0, 12.0, 0.5, config.dsp.pitch_semitones, " 半音"
        )
        self.pitch_slider.valueChangedFloat.connect(self._set_pitch)
        l_lay.addWidget(self.pitch_slider)

        self.formant_slider = _LabeledSlider(
            "共振峰/声道微调 (AI+DSP 均生效，男变女推荐 +0.2~+0.4)", -1.0, 1.0, 0.05, config.dsp.formant_shift
        )
        self.formant_slider.valueChangedFloat.connect(self._set_formant)
        l_lay.addWidget(self.formant_slider)

        self.index_slider = _LabeledSlider(
            "RVC 音色检索权重 (Index Rate)", 0.0, 1.0, 0.05, config.ai.index_rate
        )
        self.index_slider.valueChangedFloat.connect(self._set_index_rate)
        l_lay.addWidget(self.index_slider)

        self.protect_slider = _LabeledSlider(
            "清辅音/呼吸保护 (Protect)", 0.0, 0.5, 0.02, config.ai.protect
        )
        self.protect_slider.valueChangedFloat.connect(self._set_protect)
        l_lay.addWidget(self.protect_slider)

        self.reverb_slider = _LabeledSlider(
            "空间混响 (Reverb)", 0.0, 0.6, 0.02, config.dsp.reverb_wet
        )
        self.reverb_slider.valueChangedFloat.connect(self._set_reverb)
        l_lay.addWidget(self.reverb_slider)
        mixer_row.addWidget(left_card, 1)

        right_card = CardWidget()
        r_lay = QVBoxLayout(right_card)
        r_lay.setContentsMargins(18, 16, 18, 16)
        r_lay.setSpacing(10)
        r_lay.addWidget(StrongBodyLabel("降噪、静音省卡与增益"))

        sw_row = QHBoxLayout()
        sw_row.setSpacing(8)
        sw_row.addWidget(BodyLabel("GTCRN 神经降噪"))
        self.ai_denoise_sw = SwitchButton()
        self.ai_denoise_sw.setOnText("开")
        self.ai_denoise_sw.setOffText("关")
        self.ai_denoise_sw.setChecked(config.dsp.ai_denoise_enabled)
        self.ai_denoise_sw.checkedChanged.connect(self._set_ai_denoise_enabled)
        sw_row.addWidget(self.ai_denoise_sw)
        sw_row.addStretch(1)
        sw_row.addWidget(BodyLabel("静音降噪"))
        self.denoise_sw = SwitchButton()
        self.denoise_sw.setOnText("开")
        self.denoise_sw.setOffText("关")
        self.denoise_sw.setChecked(config.dsp.denoise_enabled)
        self.denoise_sw.checkedChanged.connect(self._set_denoise_enabled)
        sw_row.addWidget(self.denoise_sw)
        sw_row.addStretch(1)
        sw_row.addWidget(BodyLabel("VAD 省显存"))
        self.vad_sw = SwitchButton()
        self.vad_sw.setOnText("开")
        self.vad_sw.setOffText("关")
        self.vad_sw.setChecked(config.dsp.vad_enabled)
        self.vad_sw.checkedChanged.connect(self._set_vad_enabled)
        sw_row.addWidget(self.vad_sw)
        r_lay.addLayout(sw_row)

        sw_row2 = QHBoxLayout()
        sw_row2.setSpacing(8)
        sw_row2.addWidget(BodyLabel("轻声防吞字均衡"))
        self.leveler_sw = SwitchButton()
        self.leveler_sw.setOnText("开")
        self.leveler_sw.setOffText("关")
        self.leveler_sw.setChecked(config.dsp.speech_leveler_enabled)
        self.leveler_sw.checkedChanged.connect(self._set_speech_leveler)
        sw_row2.addWidget(self.leveler_sw)
        sw_row2.addStretch(1)
        sw_row2.addWidget(BodyLabel("人声清晰度增强"))
        self.clarity_sw = SwitchButton()
        self.clarity_sw.setOnText("开")
        self.clarity_sw.setOffText("关")
        self.clarity_sw.setChecked(config.dsp.vocal_clarity_enabled)
        self.clarity_sw.checkedChanged.connect(self._set_vocal_clarity)
        sw_row2.addWidget(self.clarity_sw)
        r_lay.addLayout(sw_row2)

        self.gate_slider = _LabeledSlider(
            "噪声门限 (过滤风扇/底噪，越大越严格)", -65.0, -20.0, 1.0, config.dsp.noise_gate_db, " dB"
        )
        self.gate_slider.valueChangedFloat.connect(self._set_noise_gate)
        r_lay.addWidget(self.gate_slider)

        self.vad_slider = _LabeledSlider(
            "VAD 触发灵敏度 (越小越灵敏、越不吞字)", 0.10, 0.80, 0.02, config.dsp.vad_threshold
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

    def _set_filter(self, mode: str) -> None:
        self._filter_mode = mode
        self.rebuild_presets()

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

        filtered = [
            p
            for p in self.config.presets
            if self._filter_mode == "all" or p.mode == self._filter_mode
        ]
        cols = 4
        for idx, preset in enumerate(filtered):
            card = self._make_preset_card(preset)
            self.preset_grid.addWidget(card, idx // cols, idx % cols)

    def _make_preset_card(self, preset: VoicePreset) -> CardWidget:
        card = CardWidget()
        is_active = preset.id == self.config.active_preset_id
        if is_active:
            border = "#A855F7" if preset.mode == "ai" else "#3B82F6"
            bg = "rgba(168,85,247,0.14)" if preset.mode == "ai" else "rgba(59,130,246,0.14)"
            card.setStyleSheet(
                f"CardWidget {{ border: 1.5px solid {border}; background-color: {bg}; border-radius: 10px; }}"
            )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        top = QHBoxLayout()
        badge = QLabel("AI RVC" if preset.mode == "ai" else "纯 DSP")
        badge.setStyleSheet(
            "background-color: rgba(168,85,247,0.28); color: #E9D5FF; padding: 2px 8px; border-radius: 8px; font-size: 10px; font-weight: 700;"
            if preset.mode == "ai"
            else "background-color: rgba(16,185,129,0.24); color: #A7F3D0; padding: 2px 8px; border-radius: 8px; font-size: 10px; font-weight: 700;"
        )
        top.addWidget(badge)
        top.addStretch(1)
        if preset.hotkey:
            hk = QLabel(preset.hotkey)
            hk.setStyleSheet(
                "background-color: rgba(255,255,255,0.08); color: #94A3B8; padding: 2px 6px; border-radius: 5px; font-size: 10px;"
            )
            top.addWidget(hk)
        lay.addLayout(top)

        lay.addWidget(StrongBodyLabel(preset.name))
        meta = CaptionLabel(
            f"音高 {preset.pitch_semitones:+.1f}  ·  混响 {int(preset.reverb_wet * 100)}%"
        )
        lay.addWidget(meta)

        btns = QHBoxLayout()
        btns.setSpacing(6)
        if is_active:
            use_btn = PrimaryPushButton(FluentIcon.ACCEPT, "使用中")
        else:
            use_btn = PushButton("启用")
        use_btn.clicked.connect(lambda _=False, pid=preset.id: self.presetSelected.emit(pid))
        btns.addWidget(use_btn, 1)

        if not preset.id.startswith("dsp-"):
            del_btn = ToolButton(FluentIcon.DELETE)
            del_btn.setFixedSize(34, 34)
            del_btn.clicked.connect(
                lambda _=False, pid=preset.id: self.deletePresetRequested.emit(pid)
            )
            btns.addWidget(del_btn)
        lay.addLayout(btns)
        return card

    def _on_import_rvc(self) -> None:
        pth, _ = QFileDialog.getOpenFileName(
            self,
            "选择 RVC 模型 (.pth) 或模型压缩包 (.zip)",
            "",
            "RVC 模型或压缩包 (*.pth *.zip)",
        )
        if not pth:
            return
        pth_path = Path(pth)
        if pth_path.suffix.lower() == ".zip":
            self.importRvcRequested.emit(pth, "")
            return
        candidates = list(pth_path.parent.glob("*.index"))
        index_path = ""
        if len(candidates) == 1:
            index_path = str(candidates[0])
        elif len(candidates) > 1:
            idx_file, _ = QFileDialog.getOpenFileName(
                self,
                "可选：选择配套特征索引 (.index)，取消则跳过",
                str(pth_path.parent),
                "FAISS 索引 (*.index)",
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

    def _set_ai_denoise_enabled(self, v: bool) -> None:
        self.config.dsp.ai_denoise_enabled = v
        self.configChanged.emit()

    def _set_denoise_enabled(self, v: bool) -> None:
        self.config.dsp.denoise_enabled = v
        self.configChanged.emit()

    def _set_vad_enabled(self, v: bool) -> None:
        self.config.dsp.vad_enabled = v
        self.configChanged.emit()

    def _set_speech_leveler(self, v: bool) -> None:
        self.config.dsp.speech_leveler_enabled = v
        self.configChanged.emit()

    def _set_vocal_clarity(self, v: bool) -> None:
        self.config.dsp.vocal_clarity_enabled = v
        self.configChanged.emit()

    def _set_noise_gate(self, v: float) -> None:
        self.config.dsp.noise_gate_db = v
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

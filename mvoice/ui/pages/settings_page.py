"""Settings page: VB-Cable detection, WASAPI audio routing, base asset download, and hotkeys."""

from __future__ import annotations

import os
import webbrowser

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    ComboBox,
    FluentIcon,
    InfoBar,
    LineEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    ScrollArea,
    StrongBodyLabel,
    SwitchButton,
    TitleLabel,
)

from mvoice.audio.devices import (
    AudioDeviceInfo,
    VB_CABLE_DOWNLOAD_URL,
    detect_vb_cable,
    list_audio_devices,
    resolve_device_id,
)
from mvoice.config import AppConfig
from mvoice.engines.rvc_onnx import list_directml_adapters
from scripts.download_assets import download_contentvec, is_contentvec_ready, is_gtcrn_ready, is_rmvpe_ready


class _AssetDownloadWorker(QThread):
    progress = Signal(str, int)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, mirror: str) -> None:
        super().__init__()
        self._mirror = mirror

    def run(self) -> None:
        try:
            out = download_contentvec(
                mirror=self._mirror,
                progress_cb=lambda lbl, p: self.progress.emit(lbl, int(p * 100)),
            )
            self.finished_ok.emit(str(out))
        except Exception as exc:
            self.failed.emit(str(exc))


class SettingsPage(ScrollArea):
    """Audio routing, virtual cable setup, AI engine/DirectML backend, assets, and hotkeys."""

    audioDevicesChanged = Signal()
    engineBackendChanged = Signal()
    hotkeysChanged = Signal()
    configChanged = Signal()

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._inputs: list[AudioDeviceInfo] = []
        self._outputs: list[AudioDeviceInfo] = []
        self._dl_worker: _AssetDownloadWorker | None = None

        self.setObjectName("settingsPage")
        self.setWidgetResizable(True)
        self.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        self.setWidget(container)

        root = QVBoxLayout(container)
        root.setContentsMargins(24, 20, 24, 24)
        root.setSpacing(16)

        root.addWidget(TitleLabel("音频路由与系统设置"))
        root.addWidget(
            CaptionLabel("配置 WASAPI 麦克风/虚拟声卡路由、下载 AI 基础模型权重与游戏全局快捷键")
        )

        # 1. VB-Cable Virtual Mic Status Card
        vb_card = CardWidget()
        vb_lay = QVBoxLayout(vb_card)
        vb_lay.setContentsMargins(18, 14, 18, 14)
        vb_lay.setSpacing(8)
        vb_hdr = QHBoxLayout()
        vb_hdr.addWidget(StrongBodyLabel("虚拟麦克风驱动检测 (VB-Cable)"))
        vb_hdr.addStretch(1)
        self.vb_badge = QLabel("")
        vb_hdr.addWidget(self.vb_badge)
        vb_lay.addLayout(vb_hdr)

        self.vb_desc = CaptionLabel("")
        self.vb_desc.setWordWrap(True)
        vb_lay.addWidget(self.vb_desc)

        vb_btns = QHBoxLayout()
        self.vb_dl_btn = PrimaryPushButton(FluentIcon.LINK, "打开 VB-Cable 免费官方下载页")
        self.vb_dl_btn.clicked.connect(lambda: webbrowser.open(VB_CABLE_DOWNLOAD_URL))
        self.win_sound_btn = PushButton(FluentIcon.VOLUME, "打开 Windows 声音设置")
        self.win_sound_btn.clicked.connect(lambda: os.startfile("ms-settings:sound"))
        self.refresh_dev_btn = PushButton(FluentIcon.SYNC, "刷新音频设备")
        self.refresh_dev_btn.clicked.connect(self.refresh_devices)
        vb_btns.addWidget(self.vb_dl_btn)
        vb_btns.addWidget(self.win_sound_btn)
        vb_btns.addWidget(self.refresh_dev_btn)
        vb_btns.addStretch(1)
        vb_lay.addLayout(vb_btns)
        root.addWidget(vb_card)

        # 2. WASAPI Audio Routing Card
        route_card = CardWidget()
        r_lay = QGridLayout(route_card)
        r_lay.setContentsMargins(18, 16, 18, 16)
        r_lay.setSpacing(12)

        r_lay.addWidget(StrongBodyLabel("WASAPI 音频设备与延迟配置"), 0, 0, 1, 2)

        r_lay.addWidget(BodyLabel("物理麦克风 (输入)"), 1, 0)
        self.in_combo = ComboBox()
        r_lay.addWidget(self.in_combo, 1, 1)

        r_lay.addWidget(BodyLabel("虚拟麦输出 (选 CABLE Input)"), 2, 0)
        self.out_combo = ComboBox()
        r_lay.addWidget(self.out_combo, 2, 1)

        r_lay.addWidget(BodyLabel("耳机监听输出 (选你的耳机)"), 3, 0)
        self.mon_combo = ComboBox()
        r_lay.addWidget(self.mon_combo, 3, 1)

        r_lay.addWidget(BodyLabel("AI 延迟性能档位 (CUDA Graph 旗舰引擎 · 1.5s 长上下文)"), 4, 0)
        self.block_combo = ComboBox()
        for ms, label in (
            (40, "极限电竞低延迟 (40 ms · ~75~85ms 真延迟)"),
            (60, "竞技低延迟 (60 ms · ~103ms 真延迟)"),
            (80, "旗舰推荐 (80 ms · ~138ms 低延迟+超低占用)"),
            (100, "均衡流畅 (100 ms)"),
            (128, "稳定自然 (128 ms)"),
            (256, "核显兼容大缓冲 (256 ms · Intel DirectML)"),
        ):
            self.block_combo.addItem(label, userData=ms)
        self._select_combo_data(self.block_combo, config.audio.block_ms)
        r_lay.addWidget(self.block_combo, 4, 1)

        r_lay.addWidget(BodyLabel("实时音高提取算法 (RMVPE 音质最佳，FCPE 最轻)"), 5, 0)
        self.f0_combo = ComboBox()
        self.f0_combo.addItem("RMVPE (官方旗舰 · 抗噪最自然)", userData="rmvpe")
        self.f0_combo.addItem("FCPE (极速轻量)", userData="fcpe")
        self._select_combo_data(self.f0_combo, config.ai.f0_method_realtime)
        r_lay.addWidget(self.f0_combo, 5, 1)

        unload_row = QHBoxLayout()
        unload_row.addWidget(BodyLabel("切「纯 DSP 模式」自动释放显存 + 空闲 90 秒自动清理显存缓存"))
        unload_row.addStretch(1)
        self.unload_dsp_sw = SwitchButton()
        self.unload_dsp_sw.setOnText("开")
        self.unload_dsp_sw.setOffText("关")
        self.unload_dsp_sw.setChecked(config.ai.unload_vram_on_dsp)
        unload_row.addWidget(self.unload_dsp_sw)
        r_lay.addLayout(unload_row, 6, 0, 1, 2)

        auto_mic_row = QHBoxLayout()
        auto_mic_row.addWidget(BodyLabel("自动托管系统默认麦克风 (启动切虚拟麦，停止/退出自动还原真麦)"))
        auto_mic_row.addStretch(1)
        self.auto_mic_sw = SwitchButton()
        self.auto_mic_sw.setOnText("开")
        self.auto_mic_sw.setOffText("关")
        self.auto_mic_sw.setChecked(config.audio.auto_switch_default_mic)
        self.auto_mic_sw.checkedChanged.connect(lambda _: self._apply_audio_settings(silent=True))
        auto_mic_row.addWidget(self.auto_mic_sw)
        r_lay.addLayout(auto_mic_row, 7, 0, 1, 2)

        osd_row = QHBoxLayout()
        osd_row.addWidget(BodyLabel("游戏内悬浮提示 (按快捷键切音色/开关变声时角落闪现提示，不抢焦点)"))
        osd_row.addStretch(1)
        self.osd_sw = SwitchButton()
        self.osd_sw.setOnText("开")
        self.osd_sw.setOffText("关")
        self.osd_sw.setChecked(config.osd_enabled)
        self.osd_sw.checkedChanged.connect(self._on_osd_toggled)
        osd_row.addWidget(self.osd_sw)
        r_lay.addLayout(osd_row, 8, 0, 1, 2)

        r_lay.addWidget(BodyLabel("AI 推理引擎 (RTX 4060 独显 vs Intel 核显 0 独显占用)"), 9, 0)
        self.engine_combo = ComboBox()
        self.engine_combo.addItem("PyTorch CUDA FP16 (RTX 4060 · 最低延迟)", userData="rvc_torch")
        self.engine_combo.addItem("ONNX DirectML (Intel 核显分流 · 3A 零独显显存)", userData="rvc_onnx")
        self._select_combo_data(self.engine_combo, config.ai.engine)
        r_lay.addWidget(self.engine_combo, 9, 1)

        r_lay.addWidget(BodyLabel("DirectML 核显分流目标显卡"), 10, 0)
        self.dml_combo = ComboBox()
        self.dml_combo.addItem("自动优先选择 Intel 核显 (推荐)", userData=-1)
        for did, dname in list_directml_adapters():
            self.dml_combo.addItem(f"GPU #{did}: {dname}", userData=did)
        self._select_combo_data(self.dml_combo, config.ai.directml_device_id)
        r_lay.addWidget(self.dml_combo, 10, 1)

        apply_audio_btn = PrimaryPushButton(FluentIcon.ACCEPT, "应用音频与推理引擎设置")
        apply_audio_btn.clicked.connect(self._apply_audio_settings)
        r_lay.addWidget(apply_audio_btn, 11, 0)
        root.addWidget(route_card)

        # 3. AI Base Assets Card
        asset_card = CardWidget()
        as_lay = QVBoxLayout(asset_card)
        as_lay.setContentsMargins(18, 16, 18, 16)
        as_lay.setSpacing(10)
        as_hdr = QHBoxLayout()
        as_hdr.addWidget(StrongBodyLabel("AI 基础模型权重 (ContentVec + RMVPE + GTCRN)"))
        as_hdr.addStretch(1)
        self.asset_status_lbl = CaptionLabel("")
        as_hdr.addWidget(self.asset_status_lbl)
        as_lay.addLayout(as_hdr)

        mirror_row = QHBoxLayout()
        mirror_row.addWidget(BodyLabel("下载镜像源"))
        self.mirror_edit = LineEdit()
        self.mirror_edit.setText(config.hf_mirror)
        self.dl_asset_btn = PrimaryPushButton(FluentIcon.DOWNLOAD, "一键下载 ContentVec (~360MB)")
        self.dl_asset_btn.clicked.connect(self._start_download_assets)
        mirror_row.addWidget(self.mirror_edit, 1)
        mirror_row.addWidget(self.dl_asset_btn)
        as_lay.addLayout(mirror_row)

        self.dl_progress = ProgressBar()
        self.dl_progress.setRange(0, 100)
        self.dl_progress.setValue(0)
        self.dl_progress.setVisible(False)
        self.dl_lbl = CaptionLabel("")
        as_lay.addWidget(self.dl_progress)
        as_lay.addWidget(self.dl_lbl)
        root.addWidget(asset_card)

        # 4. Global Hotkeys Card (Win32 RegisterHotKey)
        hk_card = CardWidget()
        hk_lay = QGridLayout(hk_card)
        hk_lay.setContentsMargins(18, 16, 18, 16)
        hk_lay.setSpacing(10)

        hk_hdr = QHBoxLayout()
        hk_hdr.addWidget(StrongBodyLabel("游戏全局快捷键 (Win32 原生 RegisterHotKey，反作弊安全)"))
        hk_hdr.addStretch(1)
        hk_hdr.addWidget(BodyLabel("启用全局热键"))
        self.hk_enable_sw = SwitchButton()
        self.hk_enable_sw.setOnText("开")
        self.hk_enable_sw.setOffText("关")
        self.hk_enable_sw.setChecked(config.hotkeys.enabled)
        hk_hdr.addWidget(self.hk_enable_sw)
        hk_lay.addLayout(hk_hdr, 0, 0, 1, 2)

        hk_lay.addWidget(BodyLabel("开关变声 / 原声直通"), 1, 0)
        self.hk_voice = LineEdit()
        self.hk_voice.setText(config.hotkeys.toggle_voice)
        hk_lay.addWidget(self.hk_voice, 1, 1)

        hk_lay.addWidget(BodyLabel("一键切纯 DSP 零显存 (3A 省卡热键)"), 2, 0)
        self.hk_dsp = LineEdit()
        self.hk_dsp.setText(config.hotkeys.toggle_dsp_mode)
        hk_lay.addWidget(self.hk_dsp, 2, 1)

        hk_lay.addWidget(BodyLabel("开关耳机监听"), 3, 0)
        self.hk_mon = LineEdit()
        self.hk_mon.setText(config.hotkeys.toggle_monitor)
        hk_lay.addWidget(self.hk_mon, 3, 1)

        hk_lay.addWidget(BodyLabel("立即停止所有音效板声音"), 4, 0)
        self.hk_sb = LineEdit()
        self.hk_sb.setText(config.hotkeys.stop_soundboard)
        hk_lay.addWidget(self.hk_sb, 4, 1)

        apply_hk_btn = PrimaryPushButton(FluentIcon.SAVE, "保存并重新注册热键")
        apply_hk_btn.clicked.connect(self._apply_hotkeys)
        hk_lay.addWidget(apply_hk_btn, 5, 0)
        root.addWidget(hk_card)
        root.addStretch(1)

        self._populating_devices = False
        self.refresh_devices()
        self.refresh_asset_status()
        self.in_combo.currentIndexChanged.connect(self._on_device_combo_changed)
        self.out_combo.currentIndexChanged.connect(self._on_device_combo_changed)
        self.mon_combo.currentIndexChanged.connect(self._on_device_combo_changed)

    def _on_device_combo_changed(self) -> None:
        if self._populating_devices:
            return
        self._apply_audio_settings(silent=True)

    def _select_combo_data(self, combo: ComboBox, target) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == target:
                combo.setCurrentIndex(i)
                return

    def refresh_devices(self) -> None:
        self._populating_devices = True
        try:
            self._refresh_devices_inner()
        finally:
            self._populating_devices = False

    def _refresh_devices_inner(self) -> None:
        self._inputs, self._outputs = list_audio_devices(prefer_wasapi=True)
        vb = detect_vb_cable()

        if vb.installed and vb.cable_input_device is not None:
            self.vb_badge.setText("✅ 已检测到虚拟声卡")
            self.vb_badge.setStyleSheet("color: #22C55E; font-weight: 600;")
            self.vb_desc.setText(
                f"检测到输出设备「{vb.cable_input_device.name}」。"
                "请在下方「虚拟麦输出」选择它，并在游戏 / Discord / QQ / 微信里把麦克风设为「CABLE Output」。"
            )
            self.vb_dl_btn.setVisible(False)
        else:
            self.vb_badge.setText("⚠️ 未检测到 VB-Cable")
            self.vb_badge.setStyleSheet("color: #F59E0B; font-weight: 600;")
            self.vb_desc.setText(
                "要让游戏/语音软件收到变声后的声音，建议安装免费的已签名虚拟声卡 VB-Cable（100% 过游戏反作弊）：\n"
                "1. 点击下方下载解压，右键以管理员身份运行 VBCABLE_Setup_x64.exe 安装；\n"
                "2. 点击「刷新音频设备」；3. 在游戏/语聊中将麦克风设为「CABLE Output」。\n"
                "（未安装前你也可以先把「虚拟麦输出」选成耳机，直接本地试听效果！）"
            )
            self.vb_dl_btn.setVisible(True)

        self.in_combo.clear()
        for d in self._inputs:
            self.in_combo.addItem(d.label, userData=d.id)

        self.out_combo.clear()
        self.mon_combo.clear()
        for d in self._outputs:
            self.out_combo.addItem(d.label, userData=d.id)
            self.mon_combo.addItem(d.label, userData=d.id)

        in_id = resolve_device_id(
            self._inputs,
            self.config.audio.input_device_id,
            self.config.audio.input_device_name,
            prefer_virtual=False,
        )
        out_id = resolve_device_id(
            self._outputs,
            self.config.audio.output_device_id,
            self.config.audio.output_device_name,
            prefer_virtual=True,
        )
        mon_id = resolve_device_id(
            self._outputs,
            self.config.audio.monitor_device_id,
            self.config.audio.monitor_device_name,
            prefer_virtual=False,
        )

        self._select_combo_data(self.in_combo, in_id)
        self._select_combo_data(self.out_combo, out_id)
        self._select_combo_data(self.mon_combo, mon_id)

        # Persist resolved defaults if none were set yet
        if self.config.audio.input_device_id is None and in_id is not None:
            self.config.audio.input_device_id = in_id
            self.config.audio.input_device_name = next((d.name for d in self._inputs if d.id == in_id), "")
        if self.config.audio.output_device_id is None and out_id is not None:
            self.config.audio.output_device_id = out_id
            self.config.audio.output_device_name = next((d.name for d in self._outputs if d.id == out_id), "")
        if self.config.audio.monitor_device_id is None and mon_id is not None:
            self.config.audio.monitor_device_id = mon_id
            self.config.audio.monitor_device_name = next((d.name for d in self._outputs if d.id == mon_id), "")

    def _on_osd_toggled(self, checked: bool) -> None:
        self.config.osd_enabled = checked
        self.configChanged.emit()

    def _apply_audio_settings(self, silent: bool = False) -> None:
        in_id = self.in_combo.currentData()
        out_id = self.out_combo.currentData()
        mon_id = self.mon_combo.currentData()

        old_engine = self.config.ai.engine
        old_dml = self.config.ai.directml_device_id

        self.config.audio.input_device_id = in_id
        self.config.audio.input_device_name = next((d.name for d in self._inputs if d.id == in_id), "")
        self.config.audio.output_device_id = out_id
        self.config.audio.output_device_name = next((d.name for d in self._outputs if d.id == out_id), "")
        self.config.audio.monitor_device_id = mon_id
        self.config.audio.monitor_device_name = next((d.name for d in self._outputs if d.id == mon_id), "")
        self.config.audio.block_ms = int(self.block_combo.currentData() or 80)
        self.config.audio.crossfade_ms = (
            12
            if self.config.audio.block_ms <= 45
            else (15 if self.config.audio.block_ms <= 60 else (20 if self.config.audio.block_ms <= 100 else 25))
        )
        self.config.audio.extra_context_ms = 1500
        self.config.audio.auto_switch_default_mic = self.auto_mic_sw.isChecked()
        self.config.ai.f0_method_realtime = str(self.f0_combo.currentData() or "rmvpe")
        self.config.ai.unload_vram_on_dsp = self.unload_dsp_sw.isChecked()
        self.config.ai.idle_trim_seconds = 90 if self.unload_dsp_sw.isChecked() else 0
        self.config.ai.engine = str(self.engine_combo.currentData() or "rvc_torch")
        self.config.ai.directml_device_id = int(
            self.dml_combo.currentData() if self.dml_combo.currentData() is not None else -1
        )

        self.configChanged.emit()
        self.audioDevicesChanged.emit()
        if old_engine != self.config.ai.engine or old_dml != self.config.ai.directml_device_id:
            self.engineBackendChanged.emit()
        if not silent:
            InfoBar.success("设置已生效", "音频路由与推理引擎参数已保存。", parent=self, duration=2500)

    def refresh_asset_status(self) -> None:
        cv_ok = is_contentvec_ready()
        rm_ok = is_rmvpe_ready()
        gt_ok = is_gtcrn_ready()
        if cv_ok and rm_ok and gt_ok:
            self.asset_status_lbl.setText("✅ ContentVec | ✅ RMVPE | ✅ GTCRN 已就绪")
            self.dl_asset_btn.setText("重新校验基础权重")
        else:
            missing = []
            if not cv_ok:
                missing.append("ContentVec")
            if not rm_ok:
                missing.append("RMVPE")
            if not gt_ok:
                missing.append("GTCRN")
            self.asset_status_lbl.setText(f"❌ 待下载: {', '.join(missing)}")
            self.dl_asset_btn.setText("一键下载基础权重")

    def _start_download_assets(self) -> None:
        mirror = self.mirror_edit.text().strip() or "https://hf-mirror.com"
        self.config.hf_mirror = mirror
        self.configChanged.emit()

        self.dl_asset_btn.setEnabled(False)
        self.dl_progress.setVisible(True)
        self.dl_progress.setValue(0)
        self.dl_lbl.setText(f"正在连接 {mirror} ...")

        self._dl_worker = _AssetDownloadWorker(mirror)
        self._dl_worker.progress.connect(self._on_dl_prog)
        self._dl_worker.finished_ok.connect(self._on_dl_ok)
        self._dl_worker.failed.connect(self._on_dl_fail)
        self._dl_worker.start()

    def _on_dl_prog(self, label: str, pct: int) -> None:
        self.dl_progress.setValue(pct)
        self.dl_lbl.setText(f"正在下载 {label} ({pct}%)")

    def _on_dl_ok(self, out_dir: str) -> None:
        self.dl_asset_btn.setEnabled(True)
        self.dl_progress.setValue(100)
        self.dl_lbl.setText(f"下载完成：{out_dir}")
        self.refresh_asset_status()
        InfoBar.success("基础模型就绪", "ContentVec 已下载完成，现在可以直接导入 RVC .pth 模型！", parent=self, duration=4000)

    def _on_dl_fail(self, err: str) -> None:
        self.dl_asset_btn.setEnabled(True)
        self.dl_lbl.setText(f"下载失败：{err}")
        InfoBar.error("下载失败", err, parent=self, duration=5000)

    def _apply_hotkeys(self) -> None:
        self.config.hotkeys.enabled = self.hk_enable_sw.isChecked()
        self.config.hotkeys.toggle_voice = self.hk_voice.text().strip()
        self.config.hotkeys.toggle_dsp_mode = self.hk_dsp.text().strip()
        self.config.hotkeys.toggle_monitor = self.hk_mon.text().strip()
        self.config.hotkeys.stop_soundboard = self.hk_sb.text().strip()
        self.configChanged.emit()
        self.hotkeysChanged.emit()
        InfoBar.success("快捷键已更新", "全局快捷键已重新注册。", parent=self, duration=2500)

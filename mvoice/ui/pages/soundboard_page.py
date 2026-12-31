"""Soundboard page: low-latency hotkey audio pads mixed into Virtual Mic."""

from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    FluentIcon,
    InfoBar,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    ScrollArea,
    Slider,
    StrongBodyLabel,
    TitleLabel,
    ToolButton,
)

from mvoice.audio.soundboard import SoundboardEngine
from mvoice.config import SOUNDBOARD_DIR, AppConfig, SoundboardClip


class SoundboardPage(ScrollArea):
    """Interactive Soundboard pad grid with per-clip hotkeys and volume."""

    configChanged = Signal()
    hotkeysChanged = Signal()

    def __init__(
        self,
        config: AppConfig,
        soundboard: SoundboardEngine,
        is_stream_running=None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.soundboard = soundboard
        self._is_stream_running = is_stream_running or (lambda: False)
        self.setObjectName("soundboardPage")
        self.setWidgetResizable(True)
        self.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        self.setWidget(container)

        root = QVBoxLayout(container)
        root.setContentsMargins(24, 20, 24, 24)
        root.setSpacing(16)

        hdr = QHBoxLayout()
        t_col = QVBoxLayout()
        t_col.setSpacing(2)
        t_col.addWidget(TitleLabel("游戏音效板 (Soundboard)"))
        t_col.addWidget(
            CaptionLabel("点击或按全局热键立即把音频混入虚拟麦克风，队友可实时听到（支持 WAV/MP3/FLAC/M4A）")
        )
        hdr.addLayout(t_col)
        hdr.addStretch(1)

        self.stop_btn = PushButton(FluentIcon.CLOSE, "全部停止")
        self.stop_btn.clicked.connect(self.soundboard.stop_all)
        self.add_btn = PrimaryPushButton(FluentIcon.ADD, "添加音效")
        self.add_btn.clicked.connect(self._on_add_clip)
        hdr.addWidget(self.stop_btn)
        hdr.addWidget(self.add_btn)
        root.addLayout(hdr)

        # Master Volume Card
        vol_card = CardWidget()
        v_lay = QHBoxLayout(vol_card)
        v_lay.setContentsMargins(16, 10, 16, 10)
        v_lay.addWidget(BodyLabel("音效板总音量"))
        self.master_slider = Slider(Qt.Orientation.Horizontal)
        self.master_slider.setRange(0, 150)
        self.master_slider.setValue(90)
        self.master_lbl = CaptionLabel("90%")
        self.master_slider.valueChanged.connect(self._on_master_vol)
        v_lay.addWidget(self.master_slider, 1)
        v_lay.addWidget(self.master_lbl)
        root.addWidget(vol_card)

        # Pad grid
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(12)
        root.addWidget(self.grid_host)

        self.empty_hint = CaptionLabel("还没有音效卡片，点击右上角「添加音效」导入任意搞笑音频或语音包。")
        root.addWidget(self.empty_hint)
        root.addStretch(1)

        self.rebuild_grid()

    def _on_master_vol(self, val: int) -> None:
        self.master_lbl.setText(f"{val}%")
        self.soundboard.set_master_volume(val / 100.0)

    def _on_add_clip(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择音效音频文件",
            "",
            "音频文件 (*.wav *.mp3 *.flac *.ogg *.m4a *.aac)",
        )
        if not files:
            return
        SOUNDBOARD_DIR.mkdir(parents=True, exist_ok=True)
        added = 0
        for f in files:
            src = Path(f)
            dest = SOUNDBOARD_DIR / src.name
            if src.resolve() != dest.resolve():
                shutil.copy2(src, dest)
            clip = SoundboardClip(name=src.stem, file_path=str(dest), volume=0.85)
            try:
                self.soundboard.preload(clip.id, clip.file_path)
            except Exception as exc:
                InfoBar.error("导入失败", f"{src.name}: {exc}", parent=self, duration=4000)
                continue
            self.config.soundboard.append(clip)
            added += 1
        if added:
            self.configChanged.emit()
            self.rebuild_grid()
            InfoBar.success("已添加音效", f"成功导入 {added} 个音效并预加载到内存。", parent=self, duration=2500)

    def play_clip(self, clip: SoundboardClip) -> None:
        if self._is_stream_running():
            ok = self.soundboard.play(clip.id, clip.file_path, volume=clip.volume)
        else:
            ok = self.soundboard.play_local_preview(
                clip.id,
                clip.file_path,
                volume=clip.volume,
                device_id=self.config.audio.monitor_device_id,
                device_name=self.config.audio.monitor_device_name,
            )
        if not ok:
            InfoBar.warning("播放失败", f"无法播放音频: {clip.name}", parent=self, duration=3000)

    def rebuild_grid(self) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        self.empty_hint.setVisible(len(self.config.soundboard) == 0)
        cols = 3
        for idx, clip in enumerate(self.config.soundboard):
            self.grid.addWidget(self._make_pad(clip), idx // cols, idx % cols)

    def _make_pad(self, clip: SoundboardClip) -> CardWidget:
        card = CardWidget()
        accent = clip.color or "#3B82F6"
        card.setStyleSheet(
            f"CardWidget {{ border-left: 3px solid {accent}; border-radius: 8px; }}"
        )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        play_btn = PrimaryPushButton(FluentIcon.VOLUME, clip.name)
        play_btn.setFixedHeight(42)
        play_btn.clicked.connect(lambda _=False, c=clip: self.play_clip(c))
        lay.addWidget(play_btn)

        hk_row = QHBoxLayout()
        hk_edit = LineEdit()
        hk_edit.setPlaceholderText("热键如 Ctrl+Alt+F1")
        hk_edit.setText(clip.hotkey)
        hk_edit.editingFinished.connect(
            lambda e=hk_edit, c=clip: self._update_hotkey(c, e.text().strip())
        )
        del_btn = ToolButton(FluentIcon.DELETE)
        del_btn.setFixedSize(34, 34)
        del_btn.clicked.connect(lambda _=False, cid=clip.id: self._delete_clip(cid))
        hk_row.addWidget(hk_edit, 1)
        hk_row.addWidget(del_btn)
        lay.addLayout(hk_row)

        vol_row = QHBoxLayout()
        vol_row.addWidget(CaptionLabel("音量"))
        sl = Slider(Qt.Orientation.Horizontal)
        sl.setRange(10, 140)
        sl.setValue(int(clip.volume * 100))
        sl.valueChanged.connect(lambda v, c=clip: self._update_clip_vol(c, v / 100.0))
        vol_row.addWidget(sl, 1)
        lay.addLayout(vol_row)
        return card

    def _update_hotkey(self, clip: SoundboardClip, hk: str) -> None:
        if clip.hotkey != hk:
            clip.hotkey = hk
            self.configChanged.emit()
            self.hotkeysChanged.emit()

    def _update_clip_vol(self, clip: SoundboardClip, vol: float) -> None:
        clip.volume = vol
        self.configChanged.emit()

    def _delete_clip(self, clip_id: str) -> None:
        self.soundboard.remove(clip_id)
        self.config.soundboard = [c for c in self.config.soundboard if c.id != clip_id]
        self.configChanged.emit()
        self.hotkeysChanged.emit()
        self.rebuild_grid()

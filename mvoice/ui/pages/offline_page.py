"""Offline audio file conversion page (WAV/MP3/FLAC/M4A via AI RVC v2 or Pure DSP)."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QVBoxLayout, QWidget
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

from mvoice.config import AppConfig
from mvoice.engines.base import BaseVoiceEngine
from mvoice.offline.converter import convert_audio_file


class _OfflineWorker(QThread):
    progress = Signal(int, str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        in_path: str,
        out_path: str,
        config: AppConfig,
        ai_engine: BaseVoiceEngine | None,
        use_ai: bool,
    ) -> None:
        super().__init__()
        self._in_path = in_path
        self._out_path = out_path
        self._config = config
        self._ai_engine = ai_engine
        self._use_ai = use_ai

    def run(self) -> None:
        try:
            saved = convert_audio_file(
                self._in_path,
                self._out_path,
                self._config,
                ai_engine=self._ai_engine,
                use_ai=self._use_ai,
                progress_cb=lambda p, msg: self.progress.emit(int(p * 100), msg),
            )
            self.finished_ok.emit(str(saved))
        except Exception as exc:
            self.failed.emit(str(exc))


class OfflinePage(ScrollArea):
    """Offline single-file voice conversion UI."""

    def __init__(
        self,
        config: AppConfig,
        get_ai_engine,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self._get_ai_engine = get_ai_engine
        self._worker: _OfflineWorker | None = None
        self._last_output: str = ""

        self.setObjectName("offlinePage")
        self.setWidgetResizable(True)
        self.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        self.setWidget(container)

        root = QVBoxLayout(container)
        root.setContentsMargins(24, 20, 24, 24)
        root.setSpacing(16)

        root.addWidget(TitleLabel("离线音频转换"))
        root.addWidget(
            CaptionLabel("复用当前音色模型与变调/混响参数，将录音或配音文件高质量转换导出（支持 WAV/MP3/FLAC/M4A）")
        )

        # File Selection Card
        file_card = CardWidget()
        f_lay = QVBoxLayout(file_card)
        f_lay.setContentsMargins(18, 16, 18, 16)
        f_lay.setSpacing(12)
        f_lay.addWidget(StrongBodyLabel("选择待转换音频"))

        in_row = QHBoxLayout()
        self.in_edit = LineEdit()
        self.in_edit.setPlaceholderText("选择输入音频文件 (.wav / .mp3 / .flac / .m4a)")
        in_btn = PushButton(FluentIcon.FOLDER, "浏览文件")
        in_btn.clicked.connect(self._pick_input)
        in_row.addWidget(self.in_edit, 1)
        in_row.addWidget(in_btn)
        f_lay.addLayout(in_row)

        out_row = QHBoxLayout()
        self.out_edit = LineEdit()
        self.out_edit.setPlaceholderText("输出文件路径（留空则自动生成在源文件同目录）")
        self.fmt_combo = ComboBox()
        self.fmt_combo.addItems([".wav", ".mp3", ".flac"])
        self.fmt_combo.setCurrentText(".wav")
        self.fmt_combo.setFixedWidth(96)
        out_btn = PushButton(FluentIcon.SAVE, "另存为")
        out_btn.clicked.connect(self._pick_output)
        out_row.addWidget(self.out_edit, 1)
        out_row.addWidget(self.fmt_combo)
        out_row.addWidget(out_btn)
        f_lay.addLayout(out_row)

        opt_row = QHBoxLayout()
        opt_row.addWidget(BodyLabel("使用已加载的 RVC AI 模型"))
        self.use_ai_sw = SwitchButton()
        self.use_ai_sw.setOnText("开")
        self.use_ai_sw.setOffText("关")
        self.use_ai_sw.setChecked(True)
        opt_row.addWidget(self.use_ai_sw)
        opt_row.addStretch(1)
        self.param_hint = CaptionLabel("将自动沿用控制台里的音高、Index 权重、降噪与混响参数")
        opt_row.addWidget(self.param_hint)
        f_lay.addLayout(opt_row)
        root.addWidget(file_card)

        # Action & Progress Card
        act_card = CardWidget()
        a_lay = QVBoxLayout(act_card)
        a_lay.setContentsMargins(18, 16, 18, 16)
        a_lay.setSpacing(12)

        btn_row = QHBoxLayout()
        self.convert_btn = PrimaryPushButton(FluentIcon.PLAY, "开始转换")
        self.convert_btn.setFixedHeight(38)
        self.convert_btn.setMinimumWidth(140)
        self.convert_btn.clicked.connect(self._start_convert)
        self.open_dir_btn = PushButton(FluentIcon.FOLDER_ADD, "打开输出文件夹")
        self.open_dir_btn.setEnabled(False)
        self.open_dir_btn.clicked.connect(self._open_output_dir)
        btn_row.addWidget(self.convert_btn)
        btn_row.addWidget(self.open_dir_btn)
        btn_row.addStretch(1)
        a_lay.addLayout(btn_row)

        self.progress_bar = ProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_lbl = BodyLabel("等待选择文件...")
        a_lay.addWidget(self.progress_bar)
        a_lay.addWidget(self.status_lbl)
        root.addWidget(act_card)
        root.addStretch(1)

    def _pick_input(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择输入音频", "", "音频文件 (*.wav *.mp3 *.flac *.ogg *.m4a *.aac)"
        )
        if path:
            self.in_edit.setText(path)
            p = Path(path)
            ext = self.fmt_combo.currentText()
            self.out_edit.setText(str(p.with_name(f"{p.stem}_mvoice{ext}")))

    def _pick_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "导出音频路径", self.out_edit.text(), "音频文件 (*.wav *.mp3 *.flac)"
        )
        if path:
            self.out_edit.setText(path)

    def _start_convert(self) -> None:
        in_path = self.in_edit.text().strip()
        if not in_path or not Path(in_path).exists():
            InfoBar.warning("未选择文件", "请先选择一个有效的输入音频文件。", parent=self, duration=3000)
            return

        out_path = self.out_edit.text().strip()
        if not out_path:
            p = Path(in_path)
            out_path = str(p.with_name(f"{p.stem}_mvoice{self.fmt_combo.currentText()}"))
            self.out_edit.setText(out_path)

        ai_engine = self._get_ai_engine()
        use_ai = self.use_ai_sw.isChecked()
        if use_ai and (ai_engine is None or not ai_engine.is_loaded):
            InfoBar.info(
                "未加载 AI 模型",
                "当前未加载 RVC 模型，将自动改用纯 DSP 模式转换。",
                parent=self,
                duration=3500,
            )
            use_ai = False

        self.convert_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_lbl.setText("正在启动转换任务...")

        self._worker = _OfflineWorker(in_path, out_path, self.config, ai_engine, use_ai)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.status_lbl.setText(msg)

    def _on_finished(self, saved_path: str) -> None:
        self.convert_btn.setEnabled(True)
        self._last_output = saved_path
        self.open_dir_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.status_lbl.setText(f"转换完成：{saved_path}")
        InfoBar.success("离线转换完成", f"已导出至 {Path(saved_path).name}", parent=self, duration=4000)

    def _on_failed(self, err: str) -> None:
        self.convert_btn.setEnabled(True)
        self.status_lbl.setText(f"转换失败：{err}")
        InfoBar.error("转换失败", err, parent=self, duration=5000)

    def _open_output_dir(self) -> None:
        if self._last_output:
            folder = str(Path(self._last_output).parent)
            os.startfile(folder)

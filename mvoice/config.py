"""Configuration models and JSON persistence for Mvoice."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = MODELS_DIR / "assets"
RVC_DIR = MODELS_DIR / "rvc"
SOUNDBOARD_DIR = MODELS_DIR / "soundboard"
CONFIG_PATH = BASE_DIR / "config.json"


def ensure_dirs() -> None:
    """Create required application directories."""
    for path in (MODELS_DIR, ASSETS_DIR, RVC_DIR, SOUNDBOARD_DIR):
        path.mkdir(parents=True, exist_ok=True)


@dataclass
class AudioSettings:
    input_device_id: int | None = None
    input_device_name: str = ""
    output_device_id: int | None = None
    output_device_name: str = ""
    monitor_device_id: int | None = None
    monitor_device_name: str = ""
    monitor_enabled: bool = False
    sample_rate: int = 48000
    block_ms: int = 80
    crossfade_ms: int = 20
    extra_context_ms: int = 1500
    input_gain_db: float = 12.0
    output_gain_db: float = 0.0
    monitor_gain_db: float = 0.0
    auto_switch_default_mic: bool = True
    soundboard_ducking_enabled: bool = True
    soundboard_ducking_level: float = 0.38


@dataclass
class DspSettings:
    denoise_enabled: bool = True
    ai_denoise_enabled: bool = False
    denoise_strength: float = 0.75
    vad_enabled: bool = True
    vad_threshold: float = 0.16
    noise_gate_db: float = -58.0
    highpass_hz: float = 85.0
    speech_leveler_enabled: bool = True
    vocal_clarity_enabled: bool = True
    pitch_semitones: float = 0.0
    formant_shift: float = 0.0
    reverb_wet: float = 0.0
    reverb_room: float = 0.35
    eq_low_db: float = 0.0
    eq_mid_db: float = 0.0
    eq_high_db: float = 0.0
    limiter_enabled: bool = True


@dataclass
class AiSettings:
    engine: str = "rvc_torch"  # "rvc_torch" | "rvc_onnx"
    mode: str = "dsp"  # "ai" | "dsp" | "bypass"
    active_model_path: str = ""
    active_index_path: str = ""
    f0_method_realtime: str = "rmvpe"
    f0_method_offline: str = "rmvpe"
    index_rate: float = 0.20
    protect: float = 0.33
    rms_mix_rate: float = 0.25
    fp16: bool = True
    unload_vram_on_dsp: bool = True
    idle_trim_seconds: int = 90  # 0 = disabled; >0 = release unused CUDA cache after N sec silence
    directml_device_id: int = -1  # -1 = auto-select Intel iGPU if available, else 0


@dataclass
class VoicePreset:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    name: str = "新音色预设"
    mode: str = "dsp"  # "ai" | "dsp"
    model_path: str = ""
    index_path: str = ""
    pitch_semitones: float = 0.0
    formant_shift: float = 0.0
    index_rate: float = 0.35
    reverb_wet: float = 0.0
    hotkey: str = ""


@dataclass
class SoundboardClip:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    name: str = "新音效"
    file_path: str = ""
    volume: float = 0.85
    hotkey: str = ""
    color: str = "#3B82F6"
    loop: bool = False


@dataclass
class HotkeySettings:
    enabled: bool = True
    toggle_voice: str = "Ctrl+Alt+V"
    toggle_dsp_mode: str = "Ctrl+Alt+D"
    toggle_monitor: str = "Ctrl+Alt+M"
    stop_soundboard: str = "Ctrl+Alt+S"


def default_presets() -> list[VoicePreset]:
    return [
        VoicePreset(
            id="dsp-clean",
            name="原声降噪",
            mode="dsp",
            pitch_semitones=0.0,
            formant_shift=0.0,
            reverb_wet=0.0,
            hotkey="Ctrl+Alt+1",
        ),
        VoicePreset(
            id="dsp-bright",
            name="明亮偏细 (纯DSP)",
            mode="dsp",
            pitch_semitones=4.5,
            formant_shift=0.35,
            reverb_wet=0.05,
            hotkey="Ctrl+Alt+2",
        ),
        VoicePreset(
            id="dsp-deep",
            name="低沉大叔 (纯DSP)",
            mode="dsp",
            pitch_semitones=-4.0,
            formant_shift=-0.35,
            reverb_wet=0.08,
            hotkey="Ctrl+Alt+3",
        ),
        VoicePreset(
            id="dsp-studio",
            name="播音混响 (纯DSP)",
            mode="dsp",
            pitch_semitones=-1.0,
            formant_shift=-0.1,
            reverb_wet=0.18,
            hotkey="Ctrl+Alt+4",
        ),
    ]


@dataclass
class AppConfig:
    audio: AudioSettings = field(default_factory=AudioSettings)
    dsp: DspSettings = field(default_factory=DspSettings)
    ai: AiSettings = field(default_factory=AiSettings)
    hotkeys: HotkeySettings = field(default_factory=HotkeySettings)
    presets: list[VoicePreset] = field(default_factory=default_presets)
    soundboard: list[SoundboardClip] = field(default_factory=list)
    active_preset_id: str = "dsp-clean"
    hf_mirror: str = "https://hf-mirror.com"
    minimize_to_tray: bool = True
    osd_enabled: bool = True

    def save(self, path: Path = CONFIG_PATH) -> None:
        ensure_dirs()
        path.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "AppConfig":
        ensure_dirs()
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        try:
            raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            cfg = cls()
            cfg.save(path)
            return cfg

        def _merge(dc_cls: type, data: dict[str, Any] | None) -> Any:
            if not isinstance(data, dict):
                return dc_cls()
            valid = {f for f in dc_cls.__dataclass_fields__}
            filtered = {k: v for k, v in data.items() if k in valid}
            return dc_cls(**filtered)

        presets_raw = raw.get("presets")
        presets = (
            [_merge(VoicePreset, p) for p in presets_raw if isinstance(p, dict)]
            if isinstance(presets_raw, list) and presets_raw
            else default_presets()
        )
        sb_raw = raw.get("soundboard")
        soundboard = (
            [_merge(SoundboardClip, s) for s in sb_raw if isinstance(s, dict)]
            if isinstance(sb_raw, list)
            else []
        )

        cfg = cls(
            audio=_merge(AudioSettings, raw.get("audio")),
            dsp=_merge(DspSettings, raw.get("dsp")),
            ai=_merge(AiSettings, raw.get("ai")),
            hotkeys=_merge(HotkeySettings, raw.get("hotkeys")),
            presets=presets,
            soundboard=soundboard,
            active_preset_id=str(raw.get("active_preset_id", "dsp-clean")),
            hf_mirror=str(raw.get("hf_mirror", "https://hf-mirror.com")),
            minimize_to_tray=bool(raw.get("minimize_to_tray", True)),
            osd_enabled=bool(raw.get("osd_enabled", True)),
        )
        cfg._discover_local_rvc_models()
        cfg._discover_local_soundboard()
        return cfg

    def _discover_local_soundboard(self) -> None:
        """Auto-register starter clips in `models/soundboard/` if missing from config."""
        if not SOUNDBOARD_DIR.exists():
            return
        known_paths = {
            str(Path(c.file_path).resolve())
            for c in self.soundboard
            if c.file_path and Path(c.file_path).exists()
        }
        starter_sb = {
            "sb_vine_boom.wav": ("sb-vine-boom", "震惊低音炮 (Vine Boom)", "Ctrl+Alt+F1", "#8B5CF6"),
            "sb_laugh_clap.wav": ("sb-laugh-clap", "哄堂大笑 + 掌声", "Ctrl+Alt+F2", "#F59E0B"),
            "sb_sad_trombone.wav": ("sb-sad-trombone", "失败滑音 (凉凉)", "Ctrl+Alt+F3", "#64748B"),
            "sb_badumtss.wav": ("sb-badumtss", "冷笑话鼓点 (Ba-Dum-Tss)", "Ctrl+Alt+F4", "#EC4899"),
            "sb_censor_beep.wav": ("sb-censor-beep", "消音哔——", "Ctrl+Alt+F5", "#EF4444"),
            "sb_victory.wav": ("sb-victory", "胜利号角 (Level Up)", "Ctrl+Alt+F6", "#22C55E"),
            "sb_red_alert.wav": ("sb-red-alert", "紧急警报", "Ctrl+Alt+F7", "#DC2626"),
            "sb_countdown.wav": ("sb-countdown", "冲锋倒计时 (3-2-1-GO)", "Ctrl+Alt+F8", "#3B82F6"),
            "sb_ding.wav": ("sb-ding", "答对叮咚", "Ctrl+Alt+F9", "#10B981"),
        }
        for fname, (cid, name, hk, color) in starter_sb.items():
            p = SOUNDBOARD_DIR / fname
            if p.exists() and str(p.resolve()) not in known_paths:
                self.soundboard.append(
                    SoundboardClip(
                        id=cid,
                        name=name,
                        file_path=str(p),
                        volume=0.85,
                        hotkey=hk,
                        color=color,
                    )
                )

    def _discover_local_rvc_models(self) -> None:
        """Auto-register downloaded RVC models in `models/rvc/` if missing from presets."""
        if not RVC_DIR.exists():
            return
        known_paths = {
            str(Path(p.model_path).resolve())
            for p in self.presets
            if p.model_path and Path(p.model_path).exists()
        }
        starter_meta = {
            "ai-yangyang": ("温柔少女 · 秧秧", 10.0, 0.22, "Ctrl+Alt+5"),
            "ai-phrolova": ("清冷御姐 · 弗洛洛", 8.0, 0.22, "Ctrl+Alt+6"),
            "ai-dafeiyu": ("元气萌妹 · 大肥鱼", 11.0, 0.20, "Ctrl+Alt+7"),
            "ai-nanpiao": ("磁性男声 · 男漂", 0.0, 0.20, "Ctrl+Alt+8"),
            "ai-shinchan": ("搞怪 · 蜡笔小新", 6.0, 0.22, "Ctrl+Alt+9"),
            "ai-nahida": ("软萌二次元 · 纳西妲", 12.0, 0.22, "Ctrl+Alt+0"),
            "ai-frieren": ("动漫 · 芙莉莲", 9.0, 0.20, ""),
            "ai-lanyangyang": ("国漫 · 懒羊羊", 6.0, 0.22, ""),
            "ai-dingzhen": ("爆梗 · 丁真", 0.0, 0.25, ""),
            "ai-trump": ("懂王 · 特朗普", -2.0, 0.25, ""),
            "ai-miku": ("歌姬 · 初音未来", 12.0, 0.20, ""),
            "ai-manbo": ("鬼畜 · 曼波", 8.0, 0.22, ""),
            "ai-yansang": ("写实 · 烟嗓男神", -2.0, 0.20, ""),
            "ai-xuejie": ("写实 · 温柔学姐", 9.0, 0.20, ""),
        }
        discovered: list[VoicePreset] = []
        for pth in sorted(RVC_DIR.rglob("*.pth")):
            resolved = str(pth.resolve())
            if resolved in known_paths:
                continue
            parent_name = pth.parent.name
            idx_files = sorted(pth.parent.glob("*.index"))
            idx_path = str(idx_files[0]) if idx_files else ""
            if parent_name in starter_meta:
                name, pitch, idx_rate, hk = starter_meta[parent_name]
                pid = parent_name
            else:
                name, pitch, idx_rate, hk = pth.stem, 0.0, 0.35 if idx_path else 0.0, ""
                pid = f"ai-{pth.stem.lower()[:12]}"
            discovered.append(
                VoicePreset(
                    id=pid,
                    name=name,
                    mode="ai",
                    model_path=str(pth),
                    index_path=idx_path,
                    pitch_semitones=pitch,
                    index_rate=idx_rate,
                    hotkey=hk,
                )
            )
        if discovered:
            self.presets = discovered + self.presets

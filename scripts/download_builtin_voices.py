"""Download 4 curated free public Chinese RVC v2 starter voices and register them as presets."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mvoice.audio.devices import detect_vb_cable, list_audio_devices, resolve_device_id
from mvoice.config import RVC_DIR, AppConfig, VoicePreset
from scripts.download_assets import _download_file


@dataclass(frozen=True)
class StarterVoiceSpec:
    preset_id: str
    name: str
    repo: str
    pth_file: str
    index_file: str
    default_pitch: float
    default_index_rate: float
    hotkey: str


STARTER_VOICES: tuple[StarterVoiceSpec, ...] = (
    StarterVoiceSpec(
        preset_id="ai-yangyang",
        name="温柔少女 · 秧秧",
        repo="Richopera/Yangyang-rvc-v2",
        pth_file="Yangyang_200e_82400s.pth",
        index_file="Yangyang_compressed.index",
        default_pitch=10.0,
        default_index_rate=0.40,
        hotkey="Ctrl+Alt+5",
    ),
    StarterVoiceSpec(
        preset_id="ai-phrolova",
        name="清冷御姐 · 弗洛洛",
        repo="Richopera/phrolova-rvc-v2",
        pth_file="Phrolova_200e_39200s.pth",
        index_file="Phrolova.index",
        default_pitch=8.0,
        default_index_rate=0.40,
        hotkey="Ctrl+Alt+6",
    ),
    StarterVoiceSpec(
        preset_id="ai-dafeiyu",
        name="元气萌妹 · 大肥鱼",
        repo="YukiKaze1337/DaFeiYu_rvc_v2_40k",
        pth_file="dafeiyu.pth",
        index_file="added_IVF1314_Flat_nprobe_1_dafeiyu_v2.index",
        default_pitch=11.0,
        default_index_rate=0.35,
        hotkey="Ctrl+Alt+7",
    ),
    StarterVoiceSpec(
        preset_id="ai-nanpiao",
        name="磁性男声 · 男漂",
        repo="Richopera/nanpiao-rvc-v2",
        pth_file="nanzhu_200e_77800s.pth",
        index_file="nanzhu_compressed.index",
        default_pitch=0.0,
        default_index_rate=0.35,
        hotkey="Ctrl+Alt+8",
    ),
)


def download_starter_voices(mirror: str = "https://hf-mirror.com") -> list[VoicePreset]:
    base = mirror.rstrip("/")
    RVC_DIR.mkdir(parents=True, exist_ok=True)
    presets: list[VoicePreset] = []

    for spec in STARTER_VOICES:
        folder = RVC_DIR / spec.preset_id
        folder.mkdir(parents=True, exist_ok=True)

        pth_dest = folder / spec.pth_file
        if not pth_dest.exists() or pth_dest.stat().st_size < 1024:
            url = f"{base}/{spec.repo}/resolve/main/{spec.pth_file}"
            _download_file(url, pth_dest, label=f"{spec.name} (.pth)")

        idx_dest = folder / spec.index_file
        if spec.index_file and (not idx_dest.exists() or idx_dest.stat().st_size < 1024):
            url = f"{base}/{spec.repo}/resolve/main/{spec.index_file}"
            _download_file(url, idx_dest, label=f"{spec.name} (.index)")

        presets.append(
            VoicePreset(
                id=spec.preset_id,
                name=spec.name,
                mode="ai",
                model_path=str(pth_dest),
                index_path=str(idx_dest) if idx_dest.exists() else "",
                pitch_semitones=spec.default_pitch,
                formant_shift=0.0,
                index_rate=spec.default_index_rate,
                reverb_wet=0.0,
                hotkey=spec.hotkey,
            )
        )
    return presets


def sync_config_with_starters_and_devices(presets: list[VoicePreset]) -> AppConfig:
    cfg = AppConfig.load()

    # Auto-bind WASAPI mic, VB-Cable Input, and default speakers/headphones
    ins, outs = list_audio_devices(prefer_wasapi=True)
    in_id = resolve_device_id(ins, None, "", prefer_virtual=False)
    vb = detect_vb_cable()
    out_id = (
        vb.cable_input_device.id
        if (vb.installed and vb.cable_input_device is not None)
        else resolve_device_id(outs, None, "", prefer_virtual=True)
    )
    mon_id = resolve_device_id(outs, None, "", prefer_virtual=False)

    if in_id is not None:
        cfg.audio.input_device_id = in_id
        cfg.audio.input_device_name = next((d.name for d in ins if d.id == in_id), "")
    if out_id is not None:
        cfg.audio.output_device_id = out_id
        cfg.audio.output_device_name = next((d.name for d in outs if d.id == out_id), "")
    if mon_id is not None:
        cfg.audio.monitor_device_id = mon_id
        cfg.audio.monitor_device_name = next((d.name for d in outs if d.id == mon_id), "")

    # Upsert starter AI presets right after built-in DSP presets
    existing_by_id = {p.id: p for p in cfg.presets}
    for p in presets:
        existing_by_id[p.id] = p

    # Preserve order: AI voices first (for immediate showcase), then DSP presets, then user custom
    ai_ids = [p.id for p in presets]
    ordered = [existing_by_id[i] for i in ai_ids if i in existing_by_id]
    for p in cfg.presets:
        if p.id not in ai_ids:
            ordered.append(p)
    cfg.presets = ordered

    # Set first AI voice as ready default model
    if presets:
        cfg.active_preset_id = presets[0].id
        cfg.ai.active_model_path = presets[0].model_path
        cfg.ai.active_index_path = presets[0].index_path
        cfg.ai.index_rate = presets[0].index_rate
        cfg.dsp.pitch_semitones = presets[0].pitch_semitones

    cfg.save()
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 4 款内置中文 RVC v2 音色模型并写入预设")
    parser.add_argument("--mirror", default="https://hf-mirror.com")
    args = parser.parse_args()
    presets = download_starter_voices(mirror=args.mirror)
    cfg = sync_config_with_starters_and_devices(presets)
    print(f"已完成 {len(presets)} 款 AI 音色内置，虚拟麦输出已绑定为：{cfg.audio.output_device_name}")


if __name__ == "__main__":
    main()

"""Windows WASAPI audio device enumeration and VB-Cable detection."""

from __future__ import annotations

from dataclasses import dataclass

import sounddevice as sd

VB_CABLE_DOWNLOAD_URL = "https://vb-audio.com/Cable/"


@dataclass(frozen=True)
class AudioDeviceInfo:
    id: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    is_virtual_cable: bool = False

    @property
    def label(self) -> str:
        tag = " [虚拟声卡]" if self.is_virtual_cable else ""
        return f"{self.name}{tag} ({self.hostapi})"


@dataclass(frozen=True)
class VbCableStatus:
    installed: bool
    cable_input_device: AudioDeviceInfo | None
    cable_output_device: AudioDeviceInfo | None
    download_url: str = VB_CABLE_DOWNLOAD_URL


def _is_virtual_device_name(name: str) -> bool:
    low = name.lower()
    keywords = (
        "cable input",
        "cable output",
        "vb-audio",
        "voicemeeter",
        "virtual audio cable",
        "hi-fi cable",
    )
    return any(k in low for k in keywords)


def _hostapi_priority(hostapi_name: str) -> int:
    low = hostapi_name.lower()
    if "wasapi" in low:
        return 0
    if "wdm-ks" in low:
        return 1
    if "directsound" in low:
        return 2
    return 3


def _physical_mic_rank(name: str) -> int:
    """Prefer external headset / USB / boom microphones over built-in laptop microphone arrays."""
    low = name.lower()
    if _is_virtual_device_name(name):
        return 100
    headset_kw = ("hyperx", "headset", "usb", "耳麦", "耳机", "cloud", "razer", "logitech", "steelseries", "sennheiser", "sony", "rode", "shure", "blue", "fifine", "maono")
    if any(k in low for k in headset_kw):
        return 0
    array_kw = ("麦克风阵列", "microphone array", "internal", "内置")
    if any(k in low for k in array_kw):
        return 20
    return 10


def list_audio_devices(prefer_wasapi: bool = True) -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
    """Return (input_devices, output_devices), preferring WASAPI and deduplicating nicely."""
    hostapis = sd.query_hostapis()
    raw_devices = sd.query_devices()

    inputs: list[AudioDeviceInfo] = []
    outputs: list[AudioDeviceInfo] = []

    for idx, dev in enumerate(raw_devices):
        ha_name = str(hostapis[dev["hostapi"]]["name"])
        name = str(dev["name"])
        info = AudioDeviceInfo(
            id=idx,
            name=name,
            hostapi=ha_name,
            max_input_channels=int(dev["max_input_channels"]),
            max_output_channels=int(dev["max_output_channels"]),
            default_samplerate=float(dev["default_samplerate"]),
            is_virtual_cable=_is_virtual_device_name(name),
        )
        if info.max_input_channels > 0:
            inputs.append(info)
        if info.max_output_channels > 0:
            outputs.append(info)

    if prefer_wasapi:
        wasapi_in = [d for d in inputs if "wasapi" in d.hostapi.lower()]
        wasapi_out = [d for d in outputs if "wasapi" in d.hostapi.lower()]
        if wasapi_in:
            inputs = wasapi_in
        if wasapi_out:
            outputs = wasapi_out

    inputs.sort(
        key=lambda d: (
            _hostapi_priority(d.hostapi),
            d.is_virtual_cable,
            _physical_mic_rank(d.name),
            d.name.lower(),
        )
    )
    outputs.sort(key=lambda d: (_hostapi_priority(d.hostapi), not d.is_virtual_cable, d.name.lower()))
    return inputs, outputs


def _virtual_cable_rank(name: str) -> int:
    """Lower rank is preferred when auto-selecting VB-Cable virtual mic output."""
    low = name.lower()
    if "cable input" in low:
        return 0
    if "voicemeeter input" in low:
        return 1
    if "cable in 16ch" in low:
        return 2
    if _is_virtual_device_name(name):
        return 3
    return 10


def detect_vb_cable() -> VbCableStatus:
    """Detect whether VB-Cable (or VoiceMeeter) virtual routing is installed."""
    inputs, outputs = list_audio_devices(prefer_wasapi=True)
    virtual_outs = sorted(
        [d for d in outputs if d.is_virtual_cable],
        key=lambda d: _virtual_cable_rank(d.name),
    )
    cable_in = virtual_outs[0] if virtual_outs else None

    cable_out = next(
        (d for d in inputs if "cable output" in d.name.lower()),
        None,
    )
    if cable_out is None:
        cable_out = next((d for d in inputs if d.is_virtual_cable), None)

    return VbCableStatus(
        installed=cable_in is not None,
        cable_input_device=cable_in,
        cable_output_device=cable_out,
    )


def resolve_device_id(
    devices: list[AudioDeviceInfo],
    saved_id: int | None,
    saved_name: str,
    prefer_virtual: bool = False,
) -> int | None:
    """Resolve a persisted device across restarts by exact name, then id, then smart default."""
    if not devices:
        return None
    if saved_name:
        for d in devices:
            if d.name == saved_name:
                return d.id
    if saved_id is not None:
        for d in devices:
            if d.id == saved_id:
                return d.id
    if prefer_virtual:
        virtuals = sorted(
            [d for d in devices if d.is_virtual_cable],
            key=lambda d: _virtual_cable_rank(d.name),
        )
        if virtuals:
            return virtuals[0].id
    # Fallback to system default if present in the filtered list
    try:
        default_in, default_out = sd.default.device
        candidate = default_out if prefer_virtual else default_in
        for d in devices:
            if d.id == candidate:
                return d.id
    except Exception:
        pass
    # Prefer external headset mic over built-in laptop array when falling back on physical devices
    if not prefer_virtual:
        physicals = [d for d in devices if not d.is_virtual_cable]
        if physicals:
            return physicals[0].id
    return devices[0].id

"""Build a 9-clip (3x3 grid) starter gaming Soundboard pack into models/soundboard/."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import requests
import soundfile as sf
from pedalboard import Compressor, Distortion, HighpassFilter, LowpassFilter, Pedalboard, Reverb
from scipy.signal import butter, sosfilt

from mvoice.audio.soundboard import load_audio_mono
from mvoice.config import SOUNDBOARD_DIR, AppConfig, SoundboardClip

SR = 48000


def _normalize(x: np.ndarray, peak: float = 0.85) -> np.ndarray:
    m = float(np.max(np.abs(x))) if x.size else 0.0
    if m < 1e-6:
        return x.astype(np.float32)
    return (x * (peak / m)).astype(np.float32)


def _fade(x: np.ndarray, in_ms: float = 8.0, out_ms: float = 40.0) -> np.ndarray:
    y = x.copy()
    ni = min(y.size, int(SR * in_ms / 1000))
    no = min(y.size, int(SR * out_ms / 1000))
    if ni > 1:
        y[:ni] *= np.linspace(0.0, 1.0, ni, dtype=np.float32)
    if no > 1:
        y[-no:] *= np.linspace(1.0, 0.0, no, dtype=np.float32)
    return y


def synth_vine_boom() -> np.ndarray:
    """Iconic dramatic meme sub-bass boom (Vine Boom)."""
    dur = 1.6
    t = np.arange(int(SR * dur), dtype=np.float32) / SR
    # Fast pitch drop from 140Hz down to 36Hz
    freq = 36.0 + 105.0 * np.exp(-t * 22.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    sub = np.sin(phase) * np.exp(-t * 2.4)
    # Punchy transient click + mid-bass thump
    thump = np.sin(2.0 * np.pi * 88.0 * t) * np.exp(-t * 14.0) * 0.7
    rng = np.random.default_rng(42)
    hit = rng.standard_normal(t.size).astype(np.float32) * np.exp(-t * 35.0) * 0.35
    sos = butter(2, 600.0, btype="lowpass", fs=SR, output="sos")
    hit = sosfilt(sos, hit).astype(np.float32)
    raw = sub + thump + hit
    board = Pedalboard([
        Distortion(drive_db=10.0),
        LowpassFilter(cutoff_frequency_hz=450.0),
        Reverb(room_size=0.65, wet_level=0.28, dry_level=0.9),
    ])
    out = board(raw, SR)
    return _normalize(_fade(out, in_ms=2, out_ms=120), 0.92)


def synth_censor_beep() -> np.ndarray:
    """Classic TV broadcast 1000 Hz censor beep."""
    dur = 0.75
    t = np.arange(int(SR * dur), dtype=np.float32) / SR
    sig = np.sin(2.0 * np.pi * 1000.0 * t) * 0.72
    return _fade(sig.astype(np.float32), in_ms=6, out_ms=12)


def synth_sad_trombone() -> np.ndarray:
    """Classic 4-note descending comedy fail trombone (Wah-Wah-Wah-Waaaaah)."""
    notes = [(311.13, 0.36, 0.0), (293.66, 0.36, 0.0), (277.18, 0.36, 0.0), (261.63, 1.15, -35.0)]
    parts: list[np.ndarray] = []
    for freq, dur, bend_hz in notes:
        t = np.arange(int(SR * dur), dtype=np.float32) / SR
        vib = 4.5 * np.sin(2.0 * np.pi * 5.2 * t) * np.clip(t / 0.25, 0.0, 1.0)
        f_curve = freq + (bend_hz * (t / dur) ** 1.6) + vib
        ph = 2.0 * np.pi * np.cumsum(f_curve) / SR
        # Warm brass harmonic stack
        brass = (
            1.00 * np.sin(ph)
            + 0.62 * np.sin(2 * ph)
            + 0.40 * np.sin(3 * ph)
            + 0.22 * np.sin(4 * ph)
            + 0.12 * np.sin(5 * ph)
        )
        env = np.minimum(1.0, t / 0.04) * np.exp(-t * (1.2 if dur > 0.6 else 1.8))
        # Subtle muted-wah filter sweep
        seg = brass * env
        parts.append(_fade(seg.astype(np.float32), in_ms=10, out_ms=25))
        parts.append(np.zeros(int(SR * 0.04), dtype=np.float32))
    raw = np.concatenate(parts)
    board = Pedalboard([
        LowpassFilter(cutoff_frequency_hz=1900.0),
        Reverb(room_size=0.45, wet_level=0.22, dry_level=0.9),
    ])
    return _normalize(board(raw, SR), 0.85)


def synth_badumtss() -> np.ndarray:
    """Classic comedy rimshot: Ba-Dum-Tss!"""
    total = int(SR * 1.45)
    out = np.zeros(total, dtype=np.float32)
    rng = np.random.default_rng(7)

    def add_drum(start_s: float, f_start: float, f_end: float, decay: float, snare: float = 0.0) -> None:
        i0 = int(start_s * SR)
        n = min(int(SR * 0.35), total - i0)
        t = np.arange(n, dtype=np.float32) / SR
        f = f_end + (f_start - f_end) * np.exp(-t * 28.0)
        ph = 2.0 * np.pi * np.cumsum(f) / SR
        body = np.sin(ph) * np.exp(-t * decay)
        if snare > 0:
            noise = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 16.0) * snare
            sos = butter(2, [900.0, 7500.0], btype="bandpass", fs=SR, output="sos")
            body = body + sosfilt(sos, noise).astype(np.float32)
        out[i0 : i0 + n] += body

    # "Ba" (snare), "Dum" (floor tom)
    add_drum(0.02, 230.0, 150.0, 16.0, snare=0.75)
    add_drum(0.20, 155.0, 82.0, 11.0, snare=0.15)

    # "Tss!" (metallic crash cymbal)
    i_cym = int(0.46 * SR)
    nc = total - i_cym
    tc = np.arange(nc, dtype=np.float32) / SR
    cym = rng.standard_normal(nc).astype(np.float32) * np.exp(-tc * 3.8)
    # Add metallic inharmonic shimmer
    for f_m in (3120.0, 4490.0, 6130.0, 8240.0):
        cym += 0.12 * np.sin(2.0 * np.pi * f_m * tc) * np.exp(-tc * 5.0)
    sos_hp = butter(3, 3800.0, btype="highpass", fs=SR, output="sos")
    out[i_cym:] += sosfilt(sos_hp, cym).astype(np.float32) * 0.65

    board = Pedalboard([Reverb(room_size=0.35, wet_level=0.18, dry_level=0.95)])
    return _normalize(_fade(board(out, SR), in_ms=2, out_ms=80), 0.88)


def synth_victory_fanfare() -> np.ndarray:
    """Bright arcade / RPG victory fanfare jingle."""
    # C5 - E5 - G5 - C6 (held chord)
    seq = [
        (523.25, 0.00, 0.13),
        (659.25, 0.13, 0.13),
        (783.99, 0.26, 0.13),
        (1046.50, 0.40, 0.85),
        (659.25, 0.40, 0.85),
        (783.99, 0.40, 0.85),
    ]
    total = int(SR * 1.45)
    out = np.zeros(total, dtype=np.float32)
    for freq, start, dur in seq:
        i0 = int(start * SR)
        n = min(int(dur * SR), total - i0)
        t = np.arange(n, dtype=np.float32) / SR
        ph = 2.0 * np.pi * freq * t
        tone = 0.65 * np.sin(ph) + 0.30 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph)
        env = np.minimum(1.0, t / 0.015) * np.exp(-t * (1.7 if dur > 0.3 else 3.5))
        out[i0 : i0 + n] += (tone * env).astype(np.float32) * 0.45
    board = Pedalboard([Reverb(room_size=0.5, wet_level=0.25, dry_level=0.9)])
    return _normalize(_fade(board(out, SR), in_ms=4, out_ms=100), 0.86)


def synth_red_alert() -> np.ndarray:
    """Urgent gaming red-alert siren klaxon (2 pulses)."""
    dur = 1.6
    t = np.arange(int(SR * dur), dtype=np.float32) / SR
    cycle = (t % 0.8) / 0.8
    freq = 560.0 + 380.0 * np.sin(np.pi * np.clip(cycle * 1.35, 0.0, 1.0))
    ph = 2.0 * np.pi * np.cumsum(freq) / SR
    raw = (0.7 * np.sin(ph) + 0.35 * np.sin(3 * ph) + 0.2 * np.sin(5 * ph)).astype(np.float32)
    gate = (cycle < 0.78).astype(np.float32)
    # Smooth gate edges
    sos = butter(2, 25.0, btype="lowpass", fs=SR, output="sos")
    gate = np.clip(sosfilt(sos, gate), 0.0, 1.0).astype(np.float32)
    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=300.0),
        LowpassFilter(cutoff_frequency_hz=3400.0),
        Reverb(room_size=0.4, wet_level=0.22, dry_level=0.9),
    ])
    return _normalize(_fade(board(raw * gate, SR), in_ms=5, out_ms=50), 0.82)


def synth_countdown() -> np.ndarray:
    """Classic 3-2-1-GO gaming countdown beeps."""
    total = int(SR * 2.55)
    out = np.zeros(total, dtype=np.float32)
    beeps = [(0.05, 587.33, 0.22), (0.65, 587.33, 0.22), (1.25, 587.33, 0.22), (1.85, 1174.66, 0.58)]
    for start, freq, dur in beeps:
        i0 = int(start * SR)
        n = min(int(dur * SR), total - i0)
        t = np.arange(n, dtype=np.float32) / SR
        ph = 2.0 * np.pi * freq * t
        sig = (0.75 * np.sin(ph) + 0.22 * np.sin(2 * ph)) * np.minimum(1.0, t / 0.008) * np.exp(-t * 2.2)
        out[i0 : i0 + n] += _fade(sig.astype(np.float32), in_ms=4, out_ms=20)
    board = Pedalboard([Reverb(room_size=0.3, wet_level=0.14, dry_level=0.95)])
    return _normalize(board(out, SR), 0.85)


def synth_ding_dong() -> np.ndarray:
    """Crisp quiz-show correct answer bell chime (Ding-Dong!)."""
    total = int(SR * 1.15)
    out = np.zeros(total, dtype=np.float32)
    for start, freq in ((0.0, 1046.5), (0.16, 1318.5)):
        i0 = int(start * SR)
        n = total - i0
        t = np.arange(n, dtype=np.float32) / SR
        bell = (
            1.0 * np.sin(2 * np.pi * freq * t) * np.exp(-t * 4.2)
            + 0.4 * np.sin(2 * np.pi * freq * 2.0 * t) * np.exp(-t * 7.0)
            + 0.2 * np.sin(2 * np.pi * freq * 3.0 * t) * np.exp(-t * 11.0)
        )
        out[i0:] += bell.astype(np.float32) * 0.6
    board = Pedalboard([Reverb(room_size=0.45, wet_level=0.22, dry_level=0.92)])
    return _normalize(_fade(board(out, SR), in_ms=2, out_ms=60), 0.86)


def fetch_crowd_laugh_applause(dest: Path) -> bool:
    """Download real studio crowd laughter & applause from Wikimedia Commons and trim to 3.8s."""
    hdr = {"User-Agent": "MvoiceSoundboard/0.1 (https://github.com/SadCat18/Mvoice)"}
    try:
        r = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "titles": "File:72844 lonemonk approx-800-laughter-and-clapter-1.wav",
                "prop": "imageinfo",
                "iiprop": "url",
                "format": "json",
            },
            headers=hdr,
            timeout=20,
        )
        pages = r.json()["query"]["pages"]
        url = next(iter(pages.values()))["imageinfo"][0]["url"]
        resp = requests.get(url, headers=hdr, timeout=30)
        resp.raise_for_status()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(resp.content)
            tmp_path = Path(tf.name)
        try:
            audio = load_audio_mono(tmp_path, target_sr=SR)
        finally:
            tmp_path.unlink(missing_ok=True)
        # Trim to snappy 3.8s with smooth fade-out
        max_len = int(SR * 3.8)
        if audio.size > max_len:
            audio = audio[:max_len]
        audio = _normalize(_fade(audio, in_ms=25, out_ms=450), 0.86)
        sf.write(str(dest), audio, SR)
        return True
    except Exception:
        return False


def synth_fallback_applause() -> np.ndarray:
    """Fallback synthetic applause if network download fails."""
    rng = np.random.default_rng(99)
    dur = 2.6
    out = np.zeros(int(SR * dur), dtype=np.float32)
    for _ in range(180):
        pos = int(rng.uniform(0.0, dur - 0.12) * SR)
        n = int(SR * rng.uniform(0.03, 0.08))
        t = np.arange(n, dtype=np.float32) / SR
        clap = rng.standard_normal(n).astype(np.float32) * np.exp(-t * rng.uniform(35.0, 75.0))
        out[pos : pos + n] += clap * rng.uniform(0.3, 1.0)
    sos = butter(2, [700.0, 5200.0], btype="bandpass", fs=SR, output="sos")
    out = sosfilt(sos, out).astype(np.float32)
    board = Pedalboard([Compressor(threshold_db=-16, ratio=3), Reverb(room_size=0.5, wet_level=0.3)])
    return _normalize(_fade(board(out, SR), in_ms=50, out_ms=450), 0.82)


BUILTIN_CLIPS = (
    ("sb-vine-boom", "震惊低音炮 (Vine Boom)", "sb_vine_boom.wav", "Ctrl+Alt+F1", "#8B5CF6"),
    ("sb-laugh-clap", "哄堂大笑 + 掌声", "sb_laugh_clap.wav", "Ctrl+Alt+F2", "#F59E0B"),
    ("sb-sad-trombone", "失败滑音 (凉凉)", "sb_sad_trombone.wav", "Ctrl+Alt+F3", "#64748B"),
    ("sb-badumtss", "冷笑话鼓点 (Ba-Dum-Tss)", "sb_badumtss.wav", "Ctrl+Alt+F4", "#EC4899"),
    ("sb-censor-beep", "消音哔——", "sb_censor_beep.wav", "Ctrl+Alt+F5", "#EF4444"),
    ("sb-victory", "胜利号角 (Level Up)", "sb_victory.wav", "Ctrl+Alt+F6", "#22C55E"),
    ("sb-red-alert", "紧急警报", "sb_red_alert.wav", "Ctrl+Alt+F7", "#DC2626"),
    ("sb-countdown", "冲锋倒计时 (3-2-1-GO)", "sb_countdown.wav", "Ctrl+Alt+F8", "#3B82F6"),
    ("sb-ding", "答对叮咚", "sb_ding.wav", "Ctrl+Alt+F9", "#10B981"),
)


def build_all() -> list[SoundboardClip]:
    SOUNDBOARD_DIR.mkdir(parents=True, exist_ok=True)
    synths = {
        "sb-vine-boom": synth_vine_boom,
        "sb-sad-trombone": synth_sad_trombone,
        "sb-badumtss": synth_badumtss,
        "sb-censor-beep": synth_censor_beep,
        "sb-victory": synth_victory_fanfare,
        "sb-red-alert": synth_red_alert,
        "sb-countdown": synth_countdown,
        "sb-ding": synth_ding_dong,
    }

    clips: list[SoundboardClip] = []
    for cid, name, fname, hk, color in BUILTIN_CLIPS:
        dest = SOUNDBOARD_DIR / fname
        if cid == "sb-laugh-clap":
            ok = fetch_crowd_laugh_applause(dest)
            if not ok:
                sf.write(str(dest), synth_fallback_applause(), SR)
                print(f"[合成兜底] {name} -> {dest.name}")
            else:
                print(f"[真实录制] {name} -> {dest.name}")
        else:
            sf.write(str(dest), synths[cid](), SR)
            print(f"[音效就绪] {name} -> {dest.name}")

        clips.append(
            SoundboardClip(
                id=cid,
                name=name,
                file_path=str(dest),
                volume=0.85,
                hotkey=hk,
                color=color,
            )
        )

    cfg = AppConfig.load()
    existing_ids = {c.id for c in cfg.soundboard}
    for clip in clips:
        if clip.id not in existing_ids:
            cfg.soundboard.append(clip)
    cfg.save()
    print(f"已内置 {len(clips)} 个游戏音效到音效板！")
    return clips


if __name__ == "__main__":
    build_all()

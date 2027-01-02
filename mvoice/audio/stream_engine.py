"""Real-time audio streaming engine with decoupled worker thread, SOLA, VAD, and dual outputs."""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sounddevice as sd

from mvoice.audio.devices import list_audio_devices, resolve_device_id
from mvoice.audio.sola import SolaStitcher
from mvoice.audio.soundboard import SoundboardEngine
from mvoice.config import AppConfig
from mvoice.dsp.effects import DspEffectChain
from mvoice.dsp.vad_denoise import PreDspProcessor, db_to_linear, rms_db
from mvoice.engines.base import BaseVoiceEngine, ConversionParams

logger = logging.getLogger(__name__)


class AudioRingBuffer:
    """Thread-safe circular float32 ring buffer for real-time audio streams."""

    def __init__(self, capacity: int) -> None:
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._cap = capacity
        self._read = 0
        self._write = 0
        self._size = 0
        self._lock = threading.Lock()
        self.overruns = 0
        self.underruns = 0

    def clear(self) -> None:
        with self._lock:
            self._read = 0
            self._write = 0
            self._size = 0

    @property
    def available(self) -> int:
        with self._lock:
            return self._size

    def push(self, data: np.ndarray) -> None:
        x = np.asarray(data, dtype=np.float32).reshape(-1)
        n = x.size
        if n == 0:
            return
        with self._lock:
            if n >= self._cap:
                self._buf[:] = x[-self._cap :]
                self._read = 0
                self._write = 0
                self._size = self._cap
                self.overruns += 1
                return
            free = self._cap - self._size
            if n > free:
                drop = n - free
                self._read = (self._read + drop) % self._cap
                self._size -= drop
                self.overruns += 1

            first = min(n, self._cap - self._write)
            self._buf[self._write : self._write + first] = x[:first]
            rem = n - first
            if rem > 0:
                self._buf[:rem] = x[first:]
            self._write = (self._write + n) % self._cap
            self._size += n

    def pop(self, n: int, pad_zeros: bool = False) -> np.ndarray | None:
        with self._lock:
            if self._size < n:
                if not pad_zeros:
                    return None
                self.underruns += 1
                avail = self._size
                out = np.zeros(n, dtype=np.float32)
                if avail > 0:
                    first = min(avail, self._cap - self._read)
                    out[:first] = self._buf[self._read : self._read + first]
                    rem = avail - first
                    if rem > 0:
                        out[first:avail] = self._buf[:rem]
                    self._read = (self._read + avail) % self._cap
                    self._size = 0
                return out

            out = np.empty(n, dtype=np.float32)
            first = min(n, self._cap - self._read)
            out[:first] = self._buf[self._read : self._read + first]
            rem = n - first
            if rem > 0:
                out[first:] = self._buf[:rem]
            self._read = (self._read + n) % self._cap
            self._size -= n
            return out


@dataclass
class AudioTelemetry:
    running: bool = False
    mode: str = "dsp"
    input_db: float = -96.0
    output_db: float = -96.0
    vad_active: bool = False
    vad_prob: float = 0.0
    infer_ms: float = 0.0
    total_latency_ms: float = 0.0
    vram_used_mb: float = 0.0
    vram_total_mb: float = 0.0
    xruns: int = 0
    model_loaded: bool = False
    model_name: str = ""
    status_text: str = "未启动"


class RealtimeAudioEngine:
    """Manages mic capture, worker processing (AI/DSP), Soundboard mixing, and dual outputs."""

    def __init__(
        self,
        config: AppConfig,
        soundboard: SoundboardEngine,
        ai_engine: BaseVoiceEngine | None = None,
    ) -> None:
        self.config = config
        self.soundboard = soundboard
        self.ai_engine = ai_engine

        self._sr = config.audio.sample_rate
        self._hw_block = int(self._sr * 0.010)  # 10ms low-latency hardware callback block (480 @ 48k)
        self._in_ring = AudioRingBuffer(self._sr * 2)
        self._out_ring = AudioRingBuffer(self._sr * 2)
        self._mon_ring = AudioRingBuffer(self._sr * 2)
        self._sb_mon_ring = AudioRingBuffer(self._sr * 2)
        self._in_ready = threading.Event()
        self._wanted_block = int(self._sr * 0.080)

        self._pre_dsp = PreDspProcessor(sample_rate=self._sr)
        self._effects = DspEffectChain(sample_rate=self._sr)
        self._sola = SolaStitcher(
            crossfade_samples=int(self._sr * config.audio.crossfade_ms / 1000),
            search_samples=int(self._sr * 0.010),
        )
        # 3.0s continuous context buffer so ContentVec + RMVPE get full 1.5s-2.0s context!
        self._ai_context_buf = np.zeros(self._sr * 3, dtype=np.float32)

        self._in_stream: sd.InputStream | None = None
        self._out_stream: sd.OutputStream | None = None
        self._mon_stream: sd.OutputStream | None = None
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._telemetry_lock = threading.Lock()
        self._telemetry = AudioTelemetry(mode=config.ai.mode)
        self._voice_enabled = True
        self._on_error: Callable[[str], None] | None = None
        self._last_vram_poll = 0.0
        self._prev_ai_active = False
        self._warmed_key: tuple[int, str, int, str, int] = (0, "", 0, "", 0)
        self._prev_raw_chunk: np.ndarray | None = None
        self._prev_vad_active: bool = False
        self._last_speech_ts: float = time.perf_counter()
        self._idle_trimmed: bool = False

    def set_error_callback(self, callback: Callable[[str], None]) -> None:
        self._on_error = callback

    def set_ai_engine(self, engine: BaseVoiceEngine | None) -> None:
        with self._state_lock:
            self.ai_engine = engine

    @property
    def is_running(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    @property
    def voice_enabled(self) -> bool:
        return self._voice_enabled

    def set_voice_enabled(self, enabled: bool) -> None:
        self._voice_enabled = bool(enabled)

    def get_telemetry(self) -> AudioTelemetry:
        with self._telemetry_lock:
            t = AudioTelemetry(**self._telemetry.__dict__)
        if self.ai_engine is not None:
            t.model_loaded = self.ai_engine.is_loaded
            t.model_name = self.ai_engine.model_name
        return t

    @staticmethod
    def _pick_stream_channels(device_id: int | None, is_input: bool, samplerate: int) -> int:
        """Choose a channel count accepted by WASAPI for `device_id` (avoids PaErrorCode -9998)."""
        info = sd.query_devices(device_id, kind="input" if is_input else "output")
        max_ch = int(info["max_input_channels"] if is_input else info["max_output_channels"])
        if max_ch <= 0:
            raise RuntimeError(f"设备 '{info['name']}' 不支持{'输入' if is_input else '输出'}。")
        # Windows WASAPI outputs almost always prefer stereo (2ch); inputs try 1ch then 2ch
        candidates = [1, 2] if is_input else [2, 1]
        candidates = [c for c in candidates if c <= max_ch] or [min(2, max_ch)]
        check_fn = sd.check_input_settings if is_input else sd.check_output_settings
        for ch in candidates:
            try:
                check_fn(device=device_id, channels=ch, dtype="float32", samplerate=samplerate)
                return ch
            except Exception:
                continue
        return candidates[0]

    def start(self) -> None:
        if self.is_running:
            return
        self._sr = self.config.audio.sample_rate
        self._hw_block = int(self._sr * 0.010)
        self.soundboard.set_sample_rate(self._sr)

        self._in_ring.clear()
        self._out_ring.clear()
        self._mon_ring.clear()
        self._sb_mon_ring.clear()
        self._pre_dsp.reset()
        self._pre_dsp.warm_up()
        self._effects.reset()
        self._sola = SolaStitcher(
            crossfade_samples=int(self._sr * self.config.audio.crossfade_ms / 1000),
            search_samples=int(self._sr * (0.008 if self.config.audio.block_ms <= 45 else 0.010)),
        )
        self._ai_context_buf = np.zeros(self._sr * 3, dtype=np.float32)
        self._in_ready.clear()
        self._prev_ai_active = False
        self._prev_raw_chunk = None
        self._prev_vad_active = False
        self._last_speech_ts = time.perf_counter()
        self._idle_trimmed = False
        self._in_ring.overruns = 0
        self._out_ring.underruns = 0

        # Always re-resolve devices by name to stay immune to USB/Bluetooth index shifts
        ins, outs = list_audio_devices(prefer_wasapi=True)
        in_dev = resolve_device_id(
            ins,
            self.config.audio.input_device_id,
            self.config.audio.input_device_name,
            prefer_virtual=False,
        )
        out_dev = resolve_device_id(
            outs,
            self.config.audio.output_device_id,
            self.config.audio.output_device_name,
            prefer_virtual=True,
        )
        mon_dev = resolve_device_id(
            outs,
            self.config.audio.monitor_device_id,
            self.config.audio.monitor_device_name,
            prefer_virtual=False,
        )
        self.config.audio.input_device_id = in_dev
        self.config.audio.output_device_id = out_dev
        self.config.audio.monitor_device_id = mon_dev

        try:
            in_ch = self._pick_stream_channels(in_dev, is_input=True, samplerate=self._sr)
            out_ch = self._pick_stream_channels(out_dev, is_input=False, samplerate=self._sr)

            self._in_stream = sd.InputStream(
                device=in_dev,
                samplerate=self._sr,
                channels=in_ch,
                dtype="float32",
                blocksize=self._hw_block,
                latency="low",
                callback=self._input_callback,
            )
            self._out_stream = sd.OutputStream(
                device=out_dev,
                samplerate=self._sr,
                channels=out_ch,
                dtype="float32",
                blocksize=self._hw_block,
                latency="low",
                callback=self._output_callback,
            )
            if mon_dev is not None and mon_dev != out_dev:
                mon_ch = self._pick_stream_channels(mon_dev, is_input=False, samplerate=self._sr)
                self._mon_stream = sd.OutputStream(
                    device=mon_dev,
                    samplerate=self._sr,
                    channels=mon_ch,
                    dtype="float32",
                    blocksize=self._hw_block,
                    latency="low",
                    callback=self._monitor_callback,
                )
            else:
                self._mon_stream = None

            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._worker_loop, name="mvoice-audio-worker", daemon=True
            )
            self._worker_thread.start()

            self._in_stream.start()
            self._out_stream.start()
            if self._mon_stream is not None:
                self._mon_stream.start()

            with self._telemetry_lock:
                self._telemetry.running = True
                self._telemetry.status_text = "运行中"
        except Exception as exc:
            self.stop()
            msg = f"音频流启动失败: {exc}"
            logger.exception(msg)
            if self._on_error:
                self._on_error(msg)
            raise

    def stop(self) -> None:
        self._stop_event.set()
        self._in_ready.set()
        for stream in (self._in_stream, self._out_stream, self._mon_stream):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
        self._in_stream = None
        self._out_stream = None
        self._mon_stream = None

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._worker_thread = None

        with self._telemetry_lock:
            self._telemetry.running = False
            self._telemetry.input_db = -96.0
            self._telemetry.output_db = -96.0
            self._telemetry.vad_active = False
            self._telemetry.infer_ms = 0.0
            self._telemetry.status_text = "已停止"

    def restart(self) -> None:
        was_running = self.is_running
        self.stop()
        if was_running:
            self.start()

    def _input_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            self._in_ring.overruns += 1
        # Use ch0 directly instead of L+R average to avoid negative-correlation phase cancellation on array mics
        mono = indata[:, 0]
        self._in_ring.push(mono)
        if self._in_ring.available >= self._wanted_block:
            self._in_ready.set()

    def _output_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        voice = self._out_ring.pop(frames, pad_zeros=True)
        assert voice is not None
        sb = self.soundboard.render(frames)
        has_sb = bool(np.any(sb))
        if has_sb and self._mon_stream is not None:
            self._sb_mon_ring.push(sb)
        mixed = np.tanh(voice + sb) if has_sb else voice
        outdata[:] = mixed[:, None]

    def _monitor_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        sb = self._sb_mon_ring.pop(frames, pad_zeros=True)
        assert sb is not None
        if self.config.audio.monitor_enabled:
            voice = self._mon_ring.pop(frames, pad_zeros=True)
            assert voice is not None
            mon_gain = db_to_linear(self.config.audio.monitor_gain_db)
            mixed = np.clip(voice * mon_gain + sb, -1.0, 1.0)
        else:
            self._mon_ring.clear()
            mixed = np.clip(sb, -1.0, 1.0)
        outdata[:] = mixed[:, None]

    def _trim_ring_backlog(self, ring: AudioRingBuffer, max_samples: int) -> None:
        avail = ring.available
        if avail > max_samples:
            ring.pop(avail - max_samples, pad_zeros=False)

    def _poll_vram(self) -> tuple[float, float]:
        now = time.perf_counter()
        if now - self._last_vram_poll < 1.5:
            with self._telemetry_lock:
                return self._telemetry.vram_used_mb, self._telemetry.vram_total_mb
        self._last_vram_poll = now
        # Never force-import PyTorch during Pure DSP mode (saves ~350MB RAM & 2.8s cold import)
        torch = sys.modules.get("torch")
        if torch is None:
            return 0.0, 0.0
        try:
            if torch.cuda.is_available():
                _, total_b = torch.cuda.mem_get_info()
                # Report Mvoice's actual PyTorch CUDA VRAM footprint rather than whole-PC VRAM
                used_mb = torch.cuda.memory_reserved() / (1024 * 1024)
                total_mb = total_b / (1024 * 1024)
                return used_mb, total_mb
        except Exception:
            pass
        return 0.0, 0.0

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            cfg = self.config
            mode = cfg.ai.mode if self._voice_enabled else "bypass"
            ai_ready = (
                mode == "ai"
                and self.ai_engine is not None
                and self.ai_engine.is_loaded
            )

            # Use 20ms blocks for DSP/Bypass; exact 10ms-aligned 40~256ms blocks for AI
            if ai_ready:
                block_ms = max(40, min(260, int(round(cfg.audio.block_ms / 10.0) * 10)))
            else:
                block_ms = 20
            block_samples = int(self._sr * block_ms / 1000)
            self._wanted_block = block_samples

            # Zero-backlog input cap (allow 2 blocks so transient GPU wake-up never clips a word)
            self._trim_ring_backlog(self._in_ring, max(block_samples * 2, int(self._sr * 0.16)))
            chunk = self._in_ring.pop(block_samples, pad_zeros=False)
            if chunk is None:
                # One-time CUDA TLS + CUDA Graph warmup on the worker thread for the active (engine, model, block, f0, formant)
                formant_q = int(round(cfg.dsp.formant_shift * 20))
                warm_key = (
                    id(self.ai_engine),
                    self.ai_engine.model_name if self.ai_engine is not None else "",
                    block_ms,
                    cfg.ai.f0_method_realtime,
                    formant_q,
                )
                if ai_ready and warm_key != self._warmed_key:
                    self._warmed_key = warm_key
                    try:
                        frame_len = self._sr // 100
                        need_s = block_samples + self._sola.crossfade_samples + self._sola.search_samples
                        ret_f = (need_s + frame_len - 1) // frame_len + 1
                        extra_s = int(self._sr * max(400, min(2200, int(cfg.audio.extra_context_ms))) / 1000)
                        w_len = ((min(self._ai_context_buf.size, extra_s + ret_f * frame_len)) // frame_len) * frame_len
                        t_w = np.arange(w_len, dtype=np.float32) / self._sr
                        dummy = (0.12 * np.sin(2.0 * np.pi * 220.0 * t_w)).astype(np.float32)
                        with self._state_lock:
                            assert self.ai_engine is not None
                            self.ai_engine.convert_chunk(
                                dummy,
                                self._sr,
                                ConversionParams(
                                    formant_shift=cfg.dsp.formant_shift,
                                    index_rate=cfg.ai.index_rate,
                                    f0_method=cfg.ai.f0_method_realtime,
                                    return_frames=ret_f,
                                ),
                            )
                    except Exception:
                        pass
                self._in_ready.clear()
                self._in_ready.wait(timeout=0.015)
                continue

            t0 = time.perf_counter()
            pre = self._pre_dsp.process(chunk, cfg.dsp, cfg.audio.input_gain_db)
            self.soundboard.set_ducking(
                speaking=pre.vad_active,
                enabled=cfg.audio.soundboard_ducking_enabled,
                duck_level=cfg.audio.soundboard_ducking_level,
            )

            # Keep smooth continuous 1.5s+ history + onset pre-roll backfill so initial consonants are NEVER swallowed!
            ctx_chunk = pre.audio if pre.vad_active else (pre.audio * 0.015)
            n = ctx_chunk.size
            if n < self._ai_context_buf.size:
                self._ai_context_buf[:-n] = self._ai_context_buf[n:]
                # On silence -> speech transition, restore the immediately preceding raw block into context
                if (
                    pre.vad_active
                    and not self._prev_vad_active
                    and self._prev_raw_chunk is not None
                    and self._prev_raw_chunk.size == n
                    and self._ai_context_buf.size >= 2 * n
                ):
                    self._ai_context_buf[-2 * n : -n] = self._prev_raw_chunk
                self._ai_context_buf[-n:] = ctx_chunk
            else:
                self._ai_context_buf[:] = ctx_chunk[-self._ai_context_buf.size :]
            self._prev_raw_chunk = pre.raw_hpf_audio if pre.raw_hpf_audio is not None else pre.audio
            self._prev_vad_active = pre.vad_active

            infer_ms = 0.0
            did_ai_infer = False
            if mode == "bypass":
                processed = pre.audio if pre.vad_active else np.zeros_like(pre.audio)
            elif ai_ready:
                if not pre.vad_active:
                    processed = self._sola.fade_to_silence(block_samples)
                    idle_s = int(getattr(cfg.ai, "idle_trim_seconds", 90))
                    if (
                        idle_s > 0
                        and not self._idle_trimmed
                        and (time.perf_counter() - self._last_speech_ts) >= idle_s
                    ):
                        self._idle_trimmed = True
                        trim_fn = getattr(self.ai_engine, "trim_vram_cache", None)
                        if callable(trim_fn):
                            try:
                                trim_fn()
                            except Exception:
                                pass
                else:
                    self._last_speech_ts = time.perf_counter()
                    self._idle_trimmed = False
                    did_ai_infer = True
                    t_inf = time.perf_counter()
                    extra_ms = max(400, min(2200, int(cfg.audio.extra_context_ms)))
                    if cfg.ai.engine == "rvc_onnx":
                        extra_ms = min(extra_ms, 550)
                    extra_samples = int(self._sr * extra_ms / 1000)
                    need_samples = block_samples + self._sola.crossfade_samples + self._sola.search_samples
                    # Align total window & return_frames to exact 10ms RVC frames
                    frame_len = self._sr // 100
                    return_frames = (need_samples + frame_len - 1) // frame_len + 1
                    win_len = min(self._ai_context_buf.size, extra_samples + return_frames * frame_len)
                    win_len = (win_len // frame_len) * frame_len
                    window = self._ai_context_buf[-win_len:].copy()
                    params = ConversionParams(
                        pitch_semitones=cfg.dsp.pitch_semitones,
                        formant_shift=cfg.dsp.formant_shift,
                        index_rate=cfg.ai.index_rate,
                        protect=cfg.ai.protect,
                        rms_mix_rate=cfg.ai.rms_mix_rate,
                        f0_method=cfg.ai.f0_method_realtime,
                        return_frames=return_frames,
                    )
                    try:
                        with self._state_lock:
                            assert self.ai_engine is not None
                            converted = self.ai_engine.convert_chunk(window, self._sr, params)
                        processed = self._sola.process(converted, block_samples)
                    except Exception as exc:
                        logger.error("AI inference error, falling back to DSP for chunk: %s", exc)
                        processed = self._effects.process_pure_dsp(pre.audio, cfg.dsp)
                    infer_ms = (time.perf_counter() - t_inf) * 1000.0
                processed = self._effects.process_post(processed, cfg.dsp, cfg.audio.output_gain_db)
            else:
                if not pre.vad_active:
                    processed = np.zeros_like(pre.audio)
                else:
                    processed = self._effects.process_pure_dsp(pre.audio, cfg.dsp)
                processed = self._effects.process_post(processed, cfg.dsp, cfg.audio.output_gain_db)

            proc_ms = (time.perf_counter() - t0) * 1000.0
            # Strict low-latency output cap + tiny 15ms onset cushion on speech start to absorb GPU jitter
            max_out_q = block_samples + 2 * self._hw_block
            self._trim_ring_backlog(self._out_ring, max_out_q)
            if did_ai_infer and not self._prev_ai_active and infer_ms < block_ms * 0.85:
                cushion = int(self._sr * 0.015)
                if self._out_ring.available < cushion:
                    pad_zero = np.zeros(cushion - self._out_ring.available, dtype=np.float32)
                    self._out_ring.push(pad_zero)
                    if self._mon_stream is not None and cfg.audio.monitor_enabled:
                        self._mon_ring.push(pad_zero)
            self._prev_ai_active = did_ai_infer

            out_q_ms = self._out_ring.available * 1000.0 / self._sr
            self._out_ring.push(processed)
            if self._mon_stream is not None and cfg.audio.monitor_enabled:
                self._trim_ring_backlog(self._mon_ring, max_out_q)
                self._mon_ring.push(processed)

            vram_used, vram_total = self._poll_vram()
            # Honest, true end-to-end latency (including actual output queue!)
            total_lat = block_ms + proc_ms + out_q_ms + (cfg.audio.crossfade_ms if ai_ready else 0.0)
            out_db = rms_db(processed)

            with self._telemetry_lock:
                self._telemetry.running = True
                self._telemetry.mode = mode if (mode != "ai" or ai_ready) else "dsp"
                self._telemetry.input_db = pre.input_db
                self._telemetry.output_db = out_db
                self._telemetry.vad_active = pre.vad_active
                self._telemetry.vad_prob = pre.vad_prob
                self._telemetry.infer_ms = infer_ms
                self._telemetry.total_latency_ms = total_lat
                self._telemetry.vram_used_mb = vram_used
                self._telemetry.vram_total_mb = vram_total
                self._telemetry.xruns = self._in_ring.overruns + self._out_ring.underruns
                self._telemetry.status_text = (
                    "AI 变声运行中"
                    if ai_ready
                    else ("纯 DSP 零显存模式" if mode == "dsp" else "原声直通 (Bypass)")
                )

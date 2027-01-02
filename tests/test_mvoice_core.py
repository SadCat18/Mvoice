"""Core unit and smoke tests for Mvoice audio, DSP, RVC CUDA arch, hotkeys, offline, and UI."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from mvoice.audio.devices import detect_vb_cable, list_audio_devices
from mvoice.audio.sola import SolaStitcher
from mvoice.audio.soundboard import SoundboardEngine
from mvoice.audio.stream_engine import AudioRingBuffer
from mvoice.config import AppConfig
from mvoice.dsp.effects import DspEffectChain
from mvoice.dsp.vad_denoise import PreDspProcessor
from mvoice.engines.rvc_arch import RvcSynthesizer
from mvoice.hotkeys.win_hotkey import parse_hotkey
from mvoice.offline.converter import convert_audio_file


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg = AppConfig()
    cfg.dsp.pitch_semitones = 3.5
    cfg.ai.mode = "ai"
    cfg.save(cfg_file)

    loaded = AppConfig.load(cfg_file)
    assert loaded.dsp.pitch_semitones == 3.5
    assert loaded.ai.mode == "ai"
    assert len(loaded.presets) >= 4


def test_ring_buffer_wraparound() -> None:
    rb = AudioRingBuffer(16)
    a = np.arange(10, dtype=np.float32)
    rb.push(a)
    p1 = rb.pop(6)
    assert p1 is not None and np.allclose(p1, a[:6])
    b = np.arange(10, 20, dtype=np.float32)
    rb.push(b)
    p2 = rb.pop(14)
    assert p2 is not None and np.allclose(p2, np.concatenate([a[6:], b]))


def test_sola_stitcher_continuity() -> None:
    sr = 48000
    block = 7680
    cf = 1680
    search = 720
    sola = SolaStitcher(crossfade_samples=cf, search_samples=search)

    t = np.arange(block * 3, dtype=np.float32) / sr
    sine = (0.5 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    out1 = sola.process(sine[: block + cf + search], block)
    out2 = sola.process(sine[block : block * 2 + cf + search], block)
    fade = sola.fade_to_silence(block)

    assert out1.shape == (block,)
    assert out2.shape == (block,)
    assert fade.shape == (block,)
    assert np.isfinite(out2).all()
    assert float(np.max(np.abs(fade[-100:]))) < 1e-5


def test_soundboard_preload_and_render(tmp_path: Path) -> None:
    wav_path = tmp_path / "ding.wav"
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    sig = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(wav_path), sig, sr)

    sb = SoundboardEngine(sample_rate=sr)
    dur = sb.preload("c1", wav_path)
    assert 0.45 <= dur <= 0.55
    assert sb.play("c1", wav_path, volume=1.0)
    chunk = sb.render(960)
    assert chunk.shape == (960,)
    assert float(np.max(np.abs(chunk))) > 0.1
    sb.stop_all()
    assert float(np.max(np.abs(sb.render(960)))) == 0.0


def test_pre_dsp_and_effects_chain() -> None:
    sr = 48000
    cfg = AppConfig()
    pre = PreDspProcessor(sample_rate=sr)
    fx = DspEffectChain(sample_rate=sr)

    silence = np.zeros(4800, dtype=np.float32)
    res_sil = pre.process(silence, cfg.dsp)
    assert not res_sil.vad_active

    t = np.arange(9600, dtype=np.float32) / sr
    tone = (0.3 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    res_tone = pre.process(tone, cfg.dsp)
    assert res_tone.audio.shape == tone.shape

    cfg.dsp.pitch_semitones = 4.0
    cfg.dsp.formant_shift = 0.3
    cfg.dsp.reverb_wet = 0.15
    y = fx.process_pure_dsp(res_tone.audio, cfg.dsp)
    y = fx.process_post(y, cfg.dsp, output_gain_db=0.0)
    assert y.shape == tone.shape
    assert np.isfinite(y).all()
    assert float(np.max(np.abs(y))) <= 1.0


def test_rvc_v2_synthesizer_cuda_fp16() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_half = device.type == "cuda"

    # Standard RVC v2 40k config
    rvc_cfg = [
        1025, 32, 192, 192, 768, 2, 6, 3, 0, "1",
        [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000,
    ]
    net = RvcSynthesizer(*rvc_cfg, version="v2", use_f0=True).eval().to(device)
    if is_half:
        net = net.half()

    phone = torch.randn(1, 20, 768, device=device, dtype=torch.float16 if is_half else torch.float32)
    p_len = torch.tensor([20], device=device, dtype=torch.long)
    pitch = torch.randint(1, 200, (1, 20), device=device, dtype=torch.long)
    nsff0 = torch.full((1, 20), 220.0, device=device, dtype=torch.float16 if is_half else torch.float32)
    sid = torch.tensor([0], device=device, dtype=torch.long)

    out = net.infer(phone, p_len, pitch, nsff0, sid)
    assert out.shape[0] == 1 and out.shape[1] == 1 and out.shape[2] == 20 * 400
    assert torch.isfinite(out).all()


def test_rvc_synthesizer_skip_head() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_half = device.type == "cuda"
    rvc_cfg = [
        1025, 32, 192, 192, 768, 2, 6, 3, 0, "1",
        [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000,
    ]
    net = RvcSynthesizer(*rvc_cfg, version="v2", use_f0=True).eval().to(device)
    if is_half:
        net = net.half()

    total_frames = 80
    ret_frames = 12
    skip_head = total_frames - ret_frames
    dtype = torch.float16 if is_half else torch.float32
    phone = torch.randn(1, total_frames, 768, device=device, dtype=dtype)
    p_len = torch.tensor([total_frames], device=device, dtype=torch.long)
    pitch = torch.randint(1, 200, (1, total_frames), device=device, dtype=torch.long)
    nsff0 = torch.full((1, total_frames), 220.0, device=device, dtype=dtype)
    sid = torch.tensor([0], device=device, dtype=torch.long)

    out = net.infer(phone, p_len, pitch, nsff0, sid, skip_head=skip_head, return_length=ret_frames)
    assert out.shape == (1, 1, ret_frames * 400)
    assert torch.isfinite(out).all()


def test_rmvpe_pitch_accuracy() -> None:
    from mvoice.config import ASSETS_DIR
    from mvoice.engines.rmvpe import RMVPE

    rmvpe_pt = ASSETS_DIR / "rmvpe.pt"
    if not rmvpe_pt.exists():
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rmvpe = RMVPE(rmvpe_pt, is_half=(device.type == "cuda"), device=device)

    sr = 16000
    t = np.arange(int(sr * 0.5), dtype=np.float32) / sr
    sine = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    f0 = rmvpe.infer_from_audio_tensor(torch.from_numpy(sine).to(device))
    mid = f0[10:-10].cpu().numpy()
    voiced = mid[mid > 1.0]
    assert voiced.size > 10
    assert abs(float(np.median(voiced)) - 220.0) < 4.0


def test_hotkey_parser() -> None:
    parsed = parse_hotkey("Ctrl+Alt+V")
    assert parsed is not None
    assert parsed[1] == ord("V")
    assert parse_hotkey("F9") is not None
    assert parse_hotkey("Shift+Numpad1") is not None
    assert parse_hotkey("") is None


def test_device_enumeration_and_vb_cable_check() -> None:
    ins, outs = list_audio_devices(prefer_wasapi=True)
    vb = detect_vb_cable()
    assert isinstance(ins, list) and isinstance(outs, list)
    assert isinstance(vb.installed, bool)


def test_offline_dsp_conversion(tmp_path: Path) -> None:
    in_wav = tmp_path / "in.wav"
    out_wav = tmp_path / "out.wav"
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    sig = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    sf.write(str(in_wav), sig, sr)

    cfg = AppConfig()
    cfg.dsp.pitch_semitones = 3.0
    saved = convert_audio_file(in_wav, out_wav, cfg, ai_engine=None, use_ai=False)
    assert saved.exists()
    data, out_sr = sf.read(str(saved), dtype="float32")
    assert out_sr == sr and data.size == sr


def test_ui_main_window_smoke() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from mvoice.ui.main_window import MvoiceMainWindow

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.hotkeys.enabled = False
    win = MvoiceMainWindow(cfg)
    assert win.voice_page is not None
    assert win.soundboard_page is not None
    assert win.offline_page is not None
    assert win.settings_page is not None
    win._cleanup()
    win.close()
    app.processEvents()


def test_single_instance_ipc_wake() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtNetwork import QLocalServer
    from PySide6.QtWidgets import QApplication
    import main as mvoice_main

    app = QApplication.instance() or QApplication([])
    test_srv_name = "mvoice-test-ipc-guard"
    QLocalServer.removeServer(test_srv_name)
    srv = QLocalServer()
    assert srv.listen(test_srv_name)

    received: list[str] = []

    def _on_conn() -> None:
        conn = srv.nextPendingConnection()
        if conn is not None:
            conn.waitForReadyRead(200)
            received.append(bytes(conn.readAll()).decode("utf-8"))
            conn.close()

    srv.newConnection.connect(_on_conn)
    assert mvoice_main._signal_existing_instance(test_srv_name)
    app.processEvents()
    srv.close()
    assert len(received) == 1 and received[0] in ("SHOW", "")


def test_rnnoise_cpu_speech_denoiser() -> None:
    from mvoice.dsp.vad_denoise import RnnoiseSpeechDenoiser

    rn = RnnoiseSpeechDenoiser(sample_rate=48000)
    t = np.arange(4800, dtype=np.float32) / 48000.0
    sig = (0.25 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    out = rn.process(sig)
    assert out.shape == sig.shape
    assert np.isfinite(out).all()


def test_soundboard_loop_ducking_and_progress(tmp_path: Path) -> None:
    wav_path = tmp_path / "loop_bgm.wav"
    sr = 48000
    sig = np.full(2400, 0.5, dtype=np.float32)  # 50ms constant signal
    sf.write(str(wav_path), sig, sr)

    sb = SoundboardEngine(sample_rate=sr)
    sb.preload("bgm", wav_path)
    assert sb.play("bgm", wav_path, volume=1.0, loop=True)

    # Render more than 1 full cycle to verify loop wraparound
    chunk1 = sb.render(3000)
    assert chunk1.shape == (3000,)
    assert sb.is_clip_playing("bgm")
    prog = sb.get_playback_progress()
    assert "bgm" in prog and 0.0 <= prog["bgm"] <= 1.0

    # Verify voice-activated ducking reduces output amplitude smoothly
    sb.set_ducking(speaking=True, enabled=True, duck_level=0.3)
    for _ in range(8):
        ducked = sb.render(480)
    assert float(np.mean(np.abs(ducked))) < float(np.mean(np.abs(chunk1))) * 0.6
    sb.stop_all()


def test_osd_toast_and_directml_discovery() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from mvoice.engines.rvc_onnx import list_directml_adapters, pick_intel_igpu_device_id
    from mvoice.ui.widgets.osd_toast import GameOsdToast

    app = QApplication.instance() or QApplication([])
    osd = GameOsdToast()
    osd.show_message("测试提示", "AI 变声", accent="#A855F7", duration_ms=100)
    app.processEvents()
    osd.close()

    adapters = list_directml_adapters()
    did, name = pick_intel_igpu_device_id(-1)
    assert isinstance(adapters, list)
    assert isinstance(did, int) and isinstance(name, str)


def test_hysteresis_vad_and_speech_leveler() -> None:
    sr = 48000
    cfg = AppConfig()
    pre = PreDspProcessor(sample_rate=sr)
    pre.warm_up()

    # 1. Quiet background noise alone must stay inactive and never get amplified
    rng = np.random.default_rng(7)
    noise = (rng.standard_normal(3840) * 0.001).astype(np.float32)  # ~-60 dBFS
    for _ in range(4):
        res_n = pre.process(noise, cfg.dsp, input_gain_db=0.0)
    assert not res_n.vad_active
    assert res_n.raw_hpf_audio is not None and res_n.raw_hpf_audio.shape == noise.shape

    # 2. Loud onset followed by brief soft tail should stay continuous via hysteresis/hangover
    t = np.arange(3840, dtype=np.float32) / sr
    voiced = (0.18 * np.sin(2.0 * np.pi * 220.0 * t) + 0.09 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    res_v = pre.process(voiced, cfg.dsp, input_gain_db=0.0)
    assert res_v.vad_active

    soft_tail = (voiced * 0.15).astype(np.float32)  # -16 dB softer tail
    res_tail = pre.process(soft_tail, cfg.dsp, input_gain_db=0.0)
    assert res_tail.vad_active
    assert np.isfinite(res_tail.audio).all()


def test_rvc_netg_cuda_graph_no_dangling_tensors() -> None:
    if not torch.cuda.is_available():
        return
    import gc
    from mvoice.engines.rvc_torch import RvcTorchEngine

    rvc_cfg = [
        1025, 32, 192, 192, 768, 2, 6, 3, 0, "1",
        [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000,
    ]
    eng = RvcTorchEngine(fp16=True)
    net = RvcSynthesizer(*rvc_cfg, version="v2", use_f0=True).eval().to(eng.device).half()
    eng._net_g = net
    eng._use_f0 = True

    p_len, ret = 80, 12
    skip = p_len - ret
    feats = torch.randn(1, p_len, 768, device=eng.device, dtype=torch.float16)
    pc = torch.randint(1, 200, (1, p_len), device=eng.device, dtype=torch.long)
    pf0 = torch.full((1, p_len), 220.0, device=eng.device, dtype=torch.float16)
    sid = torch.tensor([0], device=eng.device, dtype=torch.long)

    # Capture graph, then churn GPU allocations + GC to detect any dangling graph inputs (e.g. s_plen)
    _ = eng._run_net_g(feats, p_len, pc, pf0, sid, skip, ret, use_cuda_graph=True)
    gc.collect()
    junk = [torch.zeros(1, device=eng.device, dtype=torch.long) for _ in range(128)]
    del junk

    torch.manual_seed(42)
    out_eager = eng._run_net_g(feats, p_len, pc, pf0, sid, skip, ret, use_cuda_graph=False)
    torch.manual_seed(42)
    out_graph = eng._run_net_g(feats, p_len, pc, pf0, sid, skip, ret, use_cuda_graph=True)
    assert out_graph.shape == out_eager.shape
    assert torch.isfinite(out_graph).all()
    assert float((out_graph - out_eager).abs().max().item()) < 5e-3
    eng.unload_model()


def test_gtcrn_onnx_streaming_denoiser() -> None:
    from mvoice.dsp.vad_denoise import GtcrnSpeechDenoiser

    gt = GtcrnSpeechDenoiser(sample_rate=48000)
    if not gt.available:
        return
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    rng = np.random.default_rng(123)
    noise = (rng.standard_normal(t.size) * 0.03).astype(np.float32)
    speech = (0.20 * np.sin(2.0 * np.pi * 220.0 * t) + 0.10 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    # Stream in 80ms blocks (3840 samples)
    blk = 3840
    out_n = np.concatenate([gt.process(noise[i : i + blk]) for i in range(0, noise.size - blk + 1, blk)])
    gt.reset()
    out_s = np.concatenate(
        [gt.process((speech + noise)[i : i + blk]) for i in range(0, speech.size - blk + 1, blk)]
    )
    assert out_n.size > 0 and np.isfinite(out_n).all()
    assert out_s.size > 0 and np.isfinite(out_s).all()
    # Steady noise must be attenuated strongly vs noisy speech
    assert float(np.sqrt(np.mean(out_n[-3840:] ** 2))) < float(np.sqrt(np.mean(noise[-3840:] ** 2))) * 0.6


def test_pitch_calibrate_yin_and_recommender() -> None:
    from mvoice.config import VoicePreset
    from mvoice.dsp.pitch_calibrate import estimate_speaking_f0, recommend_voice_tuning

    sr = 48000
    t = np.arange(int(sr * 1.2), dtype=np.float32) / sr
    # Synthetic male voice harmonics at 130 Hz
    voice = (
        0.25 * np.sin(2.0 * np.pi * 130.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 260.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 390.0 * t)
    ).astype(np.float32)
    hz, ratio = estimate_speaking_f0(voice, sample_rate=sr)
    assert ratio > 0.7
    assert abs(hz - 130.0) < 3.0

    girl = VoicePreset(id="ai-yangyang", name="温柔少女 · 秧秧", mode="ai", pitch_semitones=10.0)
    semi, formant, tgt = recommend_voice_tuning(hz, girl)
    assert 9.5 <= semi <= 12.5
    assert formant >= 0.25
    assert tgt == 255.0


def test_rvc_synthesizer_formant_shift_and_headset_rank() -> None:
    from mvoice.audio.devices import _physical_mic_rank

    assert _physical_mic_rank("耳机麦克风 (HyperX Cloud III)") < _physical_mic_rank("麦克风阵列 (Realtek(R) Audio)")
    assert _physical_mic_rank("麦克风阵列 (Realtek(R) Audio)") < _physical_mic_rank("CABLE Output (VB-Audio Virtual Cable)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_half = device.type == "cuda"
    rvc_cfg = [
        1025, 32, 192, 192, 768, 2, 6, 3, 0, "1",
        [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000,
    ]
    net = RvcSynthesizer(*rvc_cfg, version="v2", use_f0=True).eval().to(device)
    if is_half:
        net = net.half()
    dtype = torch.float16 if is_half else torch.float32
    phone = torch.randn(1, 60, 768, device=device, dtype=dtype)
    p_len = torch.tensor([60], device=device, dtype=torch.long)
    pitch = torch.randint(1, 200, (1, 60), device=device, dtype=torch.long)
    nsff0 = torch.full((1, 60), 220.0, device=device, dtype=dtype)
    sid = torch.tensor([0], device=device, dtype=torch.long)

    factor = 1.15
    ret = 12
    out = net.infer(phone, p_len, pitch, nsff0, sid, skip_head=48, return_length=ret, formant_factor=factor)
    expected_frames = int(round(ret * factor))
    assert out.shape == (1, 1, expected_frames * 400)
    assert torch.isfinite(out).all()

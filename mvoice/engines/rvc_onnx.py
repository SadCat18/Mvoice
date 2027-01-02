"""Phase 2 RVC v1/v2 ONNX Runtime + DirectML engine (offloads AI voice to Intel UHD iGPU, 0 RTX VRAM)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import gc
import logging
import math
import sys
from ctypes import POINTER, byref, c_uint, c_void_p
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from mvoice.config import ASSETS_DIR
from mvoice.engines.base import BaseVoiceEngine, ConversionParams, EngineCapabilities

logger = logging.getLogger(__name__)


def list_directml_adapters() -> list[tuple[int, str]]:
    """Enumerate Windows DXGI hardware GPU adapters as `(device_id, description)` for DirectML."""
    if sys.platform != "win32":
        return []
    try:
        import uuid

        class GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wt.DWORD),
                ("Data2", wt.WORD),
                ("Data3", wt.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", wt.WCHAR * 128),
                ("VendorId", c_uint),
                ("DeviceId", c_uint),
                ("SubSysId", c_uint),
                ("Revision", c_uint),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID),
                ("Flags", c_uint),
            ]

        u = uuid.UUID("{770AAE78-F26F-4DBA-A829-253C83D1B387}")  # IID_IDXGIFactory1
        iid = GUID(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:]))

        dxgi = ctypes.windll.dxgi
        factory = c_void_p()
        if dxgi.CreateDXGIFactory1(byref(iid), byref(factory)) != 0 or not factory.value:
            return []

        def vfn(ptr, idx, restype, *argtypes):
            vt = ctypes.cast(ptr, POINTER(POINTER(c_void_p)))[0]
            return ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)(vt[idx])

        adapters: list[tuple[int, str]] = []
        i = 0
        try:
            while True:
                adp = c_void_p()
                # IDXGIFactory1::EnumAdapters1 -> vtable[12]
                hr = vfn(factory, 12, ctypes.c_long, c_uint, POINTER(c_void_p))(factory, i, byref(adp))
                if hr != 0 or not adp.value:
                    break
                try:
                    desc = DXGI_ADAPTER_DESC1()
                    # IDXGIAdapter1::GetDesc1 -> vtable[10]
                    if vfn(adp, 10, ctypes.c_long, POINTER(DXGI_ADAPTER_DESC1))(adp, byref(desc)) == 0:
                        # Skip software Microsoft Basic Render Driver (DXGI_ADAPTER_FLAG_SOFTWARE = 2)
                        if not (desc.Flags & 2):
                            adapters.append((i, desc.Description.strip()))
                finally:
                    vfn(adp, 2, ctypes.c_ulong)(adp)
                i += 1
        finally:
            vfn(factory, 2, ctypes.c_ulong)(factory)
        return adapters
    except Exception as exc:
        logger.debug("DXGI adapter enumeration failed: %s", exc)
        return []


def pick_intel_igpu_device_id(preferred_id: int = -1) -> tuple[int, str]:
    """Select the Intel integrated GPU adapter index for 0-RTX-VRAM 3A gaming offload."""
    adapters = list_directml_adapters()
    if preferred_id >= 0:
        for idx, name in adapters:
            if idx == preferred_id:
                return idx, name
    for idx, name in adapters:
        if "intel" in name.lower() or "radeon(tm) graphics" in name.lower():
            return idx, name
    if adapters:
        return adapters[0]
    return 0, "DirectML Default GPU"


def _export_contentvec_onnx(assets_dir: Path, version: str = "v2") -> Path:
    """Export ContentVec (transformers HubertModel) to ONNX on CPU once and cache it."""
    local_dir = assets_dir / "contentvec"
    out_onnx = local_dir / f"contentvec_{version}.onnx"
    if out_onnx.exists() and out_onnx.stat().st_size > 10_000_000:
        return out_onnx
    if not (local_dir / "config.json").exists():
        raise FileNotFoundError(
            "尚未下载 ContentVec 基础权重，请先在「路由与设置」点击下载 ContentVec。"
        )

    import torch
    from torch import nn
    from transformers import HubertModel

    logger.info("Exporting ContentVec (%s) to ONNX on CPU (one-time)...", version)
    hubert = HubertModel.from_pretrained(str(local_dir)).eval().cpu()

    class _CvWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hubert = hubert
            self.proj: nn.Linear | None = None
            if version == "v1":
                bin_p = local_dir / "pytorch_model.bin"
                if bin_p.exists():
                    sd = torch.load(str(bin_p), map_location="cpu", weights_only=True)
                    if "final_proj.weight" in sd and "final_proj.bias" in sd:
                        self.proj = nn.Linear(768, 256)
                        self.proj.weight.data.copy_(sd["final_proj.weight"])
                        self.proj.bias.data.copy_(sd["final_proj.bias"])

        def forward(self, wav: torch.Tensor) -> torch.Tensor:
            if version == "v2":
                return self.hubert(wav).last_hidden_state
            h = self.hubert(wav, output_hidden_states=True).hidden_states[9]
            return self.proj(h) if self.proj is not None else h[..., :256]

    wrapper = _CvWrapper().eval()
    dummy = torch.randn(1, 16000, dtype=torch.float32)
    tmp_path = out_onnx.with_suffix(".onnx.tmp")
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(tmp_path),
        input_names=["audio"],
        output_names=["feats"],
        dynamic_axes={"audio": {1: "samples"}, "feats": {1: "frames"}},
        opset_version=17,
        dynamo=False,
    )
    tmp_path.replace(out_onnx)
    del wrapper, hubert
    gc.collect()
    logger.info("ContentVec ONNX exported: %s", out_onnx)
    return out_onnx


def _export_rvc_pth_to_onnx(pth_path: Path) -> tuple[Path, str, bool, int]:
    """Export an RVC v1/v2 `.pth` checkpoint to cached `.onnx` on CPU (zero RTX VRAM)."""
    import torch
    from torch import nn

    from mvoice.engines.rvc_arch import RvcSynthesizer

    cpt = torch.load(str(pth_path), map_location="cpu", weights_only=False)
    if "config" not in cpt or "weight" not in cpt:
        raise ValueError("无效的 RVC .pth 模型文件。")
    cfg = list(cpt["config"])
    tgt_sr = int(cfg[-1])
    if "emb_g.weight" in cpt["weight"]:
        cfg[-3] = int(cpt["weight"]["emb_g.weight"].shape[0])
    use_f0 = bool(cpt.get("f0", 1))
    version = "v2" if cpt["weight"]["enc_p.emb_phone.weight"].shape[1] == 768 else "v1"

    onnx_path = pth_path.with_name(pth_path.stem + "_sh.onnx")
    if onnx_path.exists() and onnx_path.stat().st_size > 5_000_000:
        return onnx_path, version, use_f0, tgt_sr

    logger.info("Exporting RVC model %s -> sliced ONNX (skip_head, one-time)...", pth_path.name)
    net_g = RvcSynthesizer(*cfg, version=version, use_f0=use_f0)
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval()
    try:
        net_g.remove_weight_norm()
    except Exception:
        pass

    class _RvcF0Onnx(nn.Module):
        def __init__(self, syn: RvcSynthesizer) -> None:
            super().__init__()
            self.syn = syn

        def forward(
            self,
            phone: torch.Tensor,
            phone_lengths: torch.Tensor,
            pitch: torch.Tensor,
            nsff0: torch.Tensor,
            sid: torch.Tensor,
            rnd: torch.Tensor,
            skip_head: torch.Tensor,
            return_length: torch.Tensor,
        ) -> torch.Tensor:
            g = self.syn.emb_g(sid).unsqueeze(-1)
            m_p, logs_p, x_mask = self.syn.enc_p(phone, pitch, phone_lengths)
            z_p = (m_p + torch.exp(logs_p) * rnd * 0.66666) * x_mask
            sh = skip_head[0]
            rl = return_length[0]
            flow_start = torch.clamp(sh - 16, min=0)
            flow_end = sh + rl
            margin = sh - flow_start
            z_sub = self.syn.flow(
                z_p[:, :, flow_start:flow_end],
                x_mask[:, :, flow_start:flow_end],
                g=g,
                reverse=True,
            )
            z = z_sub[:, :, margin:]
            m_sub = x_mask[:, :, sh:flow_end]
            f0_sub = nsff0[:, sh:flow_end]
            return self.syn.dec(z * m_sub, f0_sub, g=g)

    class _RvcNoF0Onnx(nn.Module):
        def __init__(self, syn: RvcSynthesizer) -> None:
            super().__init__()
            self.syn = syn

        def forward(
            self,
            phone: torch.Tensor,
            phone_lengths: torch.Tensor,
            sid: torch.Tensor,
            rnd: torch.Tensor,
            skip_head: torch.Tensor,
            return_length: torch.Tensor,
        ) -> torch.Tensor:
            g = self.syn.emb_g(sid).unsqueeze(-1)
            m_p, logs_p, x_mask = self.syn.enc_p(phone, None, phone_lengths)
            z_p = (m_p + torch.exp(logs_p) * rnd * 0.66666) * x_mask
            sh = skip_head[0]
            rl = return_length[0]
            flow_start = torch.clamp(sh - 16, min=0)
            flow_end = sh + rl
            margin = sh - flow_start
            z_sub = self.syn.flow(
                z_p[:, :, flow_start:flow_end],
                x_mask[:, :, flow_start:flow_end],
                g=g,
                reverse=True,
            )
            z = z_sub[:, :, margin:]
            m_sub = x_mask[:, :, sh:flow_end]
            return self.syn.dec(z * m_sub, g=g)

    in_dim = 768 if version == "v2" else 256
    inter_ch = int(cfg[2])
    t_len = 80
    dummy_phone = torch.randn(1, t_len, in_dim)
    dummy_len = torch.tensor([t_len], dtype=torch.long)
    dummy_sid = torch.tensor([0], dtype=torch.long)
    dummy_rnd = torch.randn(1, inter_ch, t_len)
    dummy_sh = torch.tensor([60], dtype=torch.long)
    dummy_rl = torch.tensor([20], dtype=torch.long)

    tmp_onnx = onnx_path.with_suffix(".onnx.tmp")
    if use_f0:
        wrapper = _RvcF0Onnx(net_g).eval()
        dummy_pitch = torch.randint(1, 200, (1, t_len), dtype=torch.long)
        dummy_f0 = torch.full((1, t_len), 220.0, dtype=torch.float32)
        torch.onnx.export(
            wrapper,
            (dummy_phone, dummy_len, dummy_pitch, dummy_f0, dummy_sid, dummy_rnd, dummy_sh, dummy_rl),
            str(tmp_onnx),
            input_names=["phone", "phone_lengths", "pitch", "nsff0", "sid", "rnd", "skip_head", "return_length"],
            output_names=["audio"],
            dynamic_axes={
                "phone": {1: "frames"},
                "pitch": {1: "frames"},
                "nsff0": {1: "frames"},
                "rnd": {2: "frames"},
                "audio": {2: "samples"},
            },
            opset_version=17,
            dynamo=False,
        )
    else:
        wrapper = _RvcNoF0Onnx(net_g).eval()
        torch.onnx.export(
            wrapper,
            (dummy_phone, dummy_len, dummy_sid, dummy_rnd, dummy_sh, dummy_rl),
            str(tmp_onnx),
            input_names=["phone", "phone_lengths", "sid", "rnd", "skip_head", "return_length"],
            output_names=["audio"],
            dynamic_axes={
                "phone": {1: "frames"},
                "rnd": {2: "frames"},
                "audio": {2: "samples"},
            },
            opset_version=17,
            dynamo=False,
        )

    tmp_onnx.replace(onnx_path)
    del wrapper, net_g, cpt
    gc.collect()
    logger.info("Exported RVC ONNX: %s", onnx_path)
    return onnx_path, version, use_f0, tgt_sr


class RvcOnnxDirectMlEngine(BaseVoiceEngine):
    """ONNX Runtime + DirectML engine targeting Intel UHD iGPU for 0-RTX-VRAM 3A gaming."""

    def __init__(self, device_id: int = -1, assets_dir: Path = ASSETS_DIR) -> None:
        self.assets_dir = Path(assets_dir)
        self._dev_id, self._dev_name = pick_intel_igpu_device_id(device_id)
        self._cv_sess = None
        self._rvc_sess = None
        self._fcpe = None
        self._index = None
        self._big_npy: np.ndarray | None = None

        self._model_name = ""
        self._version = "v2"
        self._use_f0 = True
        self._tgt_sr = 40000
        self._inter_ch = 192
        self._rng = np.random.default_rng(1234)

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            name="RVC v2 (ONNX / DirectML 核显分流)",
            supports_realtime=True,
            supports_offline=True,
            supports_index=True,
            device_label=f"DirectML #{self._dev_id}: {self._dev_name}",
        )

    @property
    def is_loaded(self) -> bool:
        return self._rvc_sess is not None and self._cv_sess is not None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _create_ort_session(self, onnx_path: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        avail = ort.get_available_providers()
        if "DmlExecutionProvider" in avail:
            providers = [
                ("DmlExecutionProvider", {"device_id": int(self._dev_id)}),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]
        return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)

    def _ensure_fcpe_cpu(self) -> None:
        if self._fcpe is not None:
            return
        import torchfcpe

        # Run FCPE on CPU to keep RTX 4060 at literally 0 MB VRAM!
        self._fcpe = torchfcpe.spawn_bundled_infer_model(device="cpu")

    def load_model(self, model_path: str, index_path: str = "") -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"RVC 模型文件不存在: {path}")

        onnx_path, version, use_f0, tgt_sr = _export_rvc_pth_to_onnx(path)
        cv_onnx = _export_contentvec_onnx(self.assets_dir, version=version)

        cv_sess = self._create_ort_session(cv_onnx)
        rvc_sess = self._create_ort_session(onnx_path)

        # Read expected inter_channels from rnd input shape if present
        inter_ch = 192
        for inp in rvc_sess.get_inputs():
            if inp.name == "rnd" and len(inp.shape) >= 2 and isinstance(inp.shape[1], int):
                inter_ch = int(inp.shape[1])

        if use_f0:
            self._ensure_fcpe_cpu()

        index = None
        big_npy = None
        expected_dim = 768 if version == "v2" else 256
        if index_path and Path(index_path).exists():
            try:
                import faiss

                faiss.omp_set_num_threads(2)
                raw = Path(index_path).read_bytes()
                cand = faiss.deserialize_index(np.frombuffer(raw, dtype=np.uint8))
                if int(cand.d) == expected_dim:
                    index = cand
                    big_npy = index.reconstruct_n(0, index.ntotal).astype(np.float16, copy=False)
            except Exception as exc:
                logger.warning("DirectML engine skipped FAISS index: %s", exc)

        self._cv_sess = cv_sess
        self._rvc_sess = rvc_sess
        self._index = index
        self._big_npy = big_npy
        self._version = version
        self._use_f0 = use_f0
        self._tgt_sr = tgt_sr
        self._inter_ch = inter_ch
        self._model_name = f"{path.stem} [核显]"
        logger.info(
            "ONNX/DirectML RVC ready on #%d (%s): %s",
            self._dev_id,
            self._dev_name,
            path.stem,
        )

    def unload_model(self, keep_base_assets: bool = False) -> None:
        self._rvc_sess = None
        self._index = None
        self._big_npy = None
        self._model_name = ""
        if not keep_base_assets:
            self._cv_sess = None
            self._fcpe = None
        gc.collect()

    def _extract_f0_cpu(
        self, wav_16k: np.ndarray, target_len: int, pitch_semitones: float
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch

        self._ensure_fcpe_cpu()
        assert self._fcpe is not None
        audio_t = torch.from_numpy(wav_16k).float().unsqueeze(0).unsqueeze(-1)
        with torch.inference_mode():
            f0 = self._fcpe.infer(
                audio_t,
                sr=16000,
                decoder_mode="local_argmax",
                threshold=0.045,
                f0_min=50.0,
                f0_max=1100.0,
                interp_uv=False,
                output_interp_target_length=target_len,
            )
        f0_np = f0.squeeze(0).squeeze(-1).numpy().astype(np.float32)
        if f0_np.size >= 3:
            # 3-tap median smoothing on voiced F0
            voiced_m = f0_np > 1.0
            pad = np.pad(f0_np, (1, 1), mode="edge")
            med = np.median(np.stack([pad[:-2], pad[1:-1], pad[2:]], axis=0), axis=0)
            f0_np = np.where(voiced_m, med, f0_np).astype(np.float32)
        if abs(pitch_semitones) > 1e-3:
            f0_np = f0_np * float(2.0 ** (pitch_semitones / 12.0))

        f0_mel_min = 1127.0 * math.log(1.0 + 50.0 / 700.0)
        f0_mel_max = 1127.0 * math.log(1.0 + 1100.0 / 700.0)
        f0_mel = 1127.0 * np.log(1.0 + np.maximum(f0_np, 0.0) / 700.0)
        voiced = f0_mel > 0
        f0_coarse = np.ones_like(f0_np, dtype=np.int64)
        if np.any(voiced):
            scaled = (f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
            f0_coarse[voiced] = np.clip(np.round(scaled), 1.0, 255.0).astype(np.int64)
        return f0_coarse[None, :], f0_np[None, :]

    def convert_chunk(
        self,
        audio: np.ndarray,
        sample_rate: int,
        params: ConversionParams,
    ) -> np.ndarray:
        if not self.is_loaded or self._cv_sess is None or self._rvc_sess is None:
            raise RuntimeError("ONNX/DirectML RVC 模型尚未加载。")

        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x

        if sample_rate == 48000:
            wav_16k = resample_poly(x, 1, 3).astype(np.float32)
        elif sample_rate != 16000:
            wav_16k = resample_poly(x, 16000, sample_rate).astype(np.float32)
        else:
            wav_16k = x

        # 1. ContentVec on DirectML (Intel iGPU)
        feats = self._cv_sess.run(None, {"audio": wav_16k[None, :]})[0].astype(np.float32)
        feats0 = feats.copy() if (self._use_f0 and params.protect < 0.5) else None

        # 2. Optional tail-only FAISS index retrieval
        if self._index is not None and self._big_npy is not None and params.index_rate > 0.01:
            t50 = feats.shape[1]
            start_50 = t50 - min(t50, (params.return_frames // 2) + 12) if params.return_frames > 0 else 0
            npy = feats[0, start_50:]
            k = min(8, int(self._index.ntotal))
            score, ix = self._index.search(npy, k=k)
            w = np.square(1.0 / np.maximum(score, 1e-6))
            w /= np.sum(w, axis=1, keepdims=True)
            vecs = self._big_npy[ix].astype(np.float32, copy=False)
            retrieved = np.sum(vecs * np.expand_dims(w, axis=2), axis=1)
            blended = retrieved[None, :] * params.index_rate + feats[:, start_50:] * (1.0 - params.index_rate)
            feats = blended if start_50 == 0 else np.concatenate([feats[:, :start_50], blended], axis=1)

        # 3. 2x nearest upsample (50Hz -> 100Hz)
        feats = np.repeat(feats, 2, axis=1)
        if feats0 is not None:
            feats0 = np.repeat(feats0, 2, axis=1)

        p_len = feats.shape[1]
        formant_val = float(np.clip(params.formant_shift, -1.0, 1.0))
        formant_semi = formant_val * 2.5 if abs(formant_val) >= 0.03 else 0.0
        formant_factor = float(2.0 ** (formant_semi / 12.0)) if abs(formant_semi) > 1e-3 else 1.0

        feed: dict[str, np.ndarray] = {}
        if self._use_f0:
            pitch_c, pitch_f0 = self._extract_f0_cpu(
                wav_16k, p_len, params.pitch_semitones - formant_semi
            )
            p_len = min(p_len, pitch_c.shape[1])
            feats = feats[:, :p_len, :]
            pitch_c = pitch_c[:, :p_len]
            pitch_f0 = pitch_f0[:, :p_len]
            if feats0 is not None:
                feats0 = feats0[:, :p_len, :]
                unv = (pitch_f0[:, :, None] < 1.0).astype(np.float32)
                feats = feats * (1.0 - unv * (1.0 - params.protect)) + feats0 * (
                    unv * (1.0 - params.protect)
                )
            feed["pitch"] = pitch_c
            feed["nsff0"] = pitch_f0

        if params.return_frames > 0 and p_len > params.return_frames:
            ret_len = int(params.return_frames)
            sh = p_len - ret_len
        else:
            ret_len = p_len
            sh = 0

        feed["phone"] = feats.astype(np.float32)
        feed["phone_lengths"] = np.array([p_len], dtype=np.int64)
        feed["sid"] = np.array([params.speaker_id], dtype=np.int64)
        feed["rnd"] = self._rng.standard_normal((1, self._inter_ch, p_len)).astype(np.float32)
        feed["skip_head"] = np.array([sh], dtype=np.int64)
        feed["return_length"] = np.array([ret_len], dtype=np.int64)

        # 4. Sliced RVC Synthesizer on DirectML (Intel iGPU, 3~4x faster via skip_head!)
        wav_out = self._rvc_sess.run(None, feed)[0][0, 0].astype(np.float32)

        eff_sr = max(16000, int(round(self._tgt_sr * formant_factor / 200.0) * 200))
        if eff_sr != sample_rate:
            wav_out = resample_poly(wav_out, sample_rate, eff_sr).astype(np.float32)

        target_samples = (
            int(round(ret_len * sample_rate / 100.0)) if params.return_frames > 0 else x.size
        )
        if wav_out.size > target_samples:
            wav_out = wav_out[-target_samples:]
        elif wav_out.size < target_samples:
            wav_out = np.pad(wav_out, (target_samples - wav_out.size, 0), mode="constant")

        return np.clip(wav_out, -0.98, 0.98).astype(np.float32)

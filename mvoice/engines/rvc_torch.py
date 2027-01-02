"""Flagship RVC v1/v2 PyTorch CUDA FP16 engine (1.5s context + skip_head + RMVPE/FCPE + tail FAISS)."""

from __future__ import annotations

import gc
import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from mvoice.config import ASSETS_DIR
from mvoice.engines.base import BaseVoiceEngine, ConversionParams, EngineCapabilities
from mvoice.engines.rvc_arch import RvcSynthesizer

logger = logging.getLogger(__name__)


class RvcTorchEngine(BaseVoiceEngine):
    """Official-grade low-latency RVC v1/v2 PyTorch CUDA FP16 engine.

    Key quality & latency optimizations matching official RVC gui_v1 / W-Okada:
    - Full 1.5s acoustic context fed to ContentVec (12-layer Transformer) & RMVPE/TextEncoder.
    - `skip_head + return_length` slicing before Flow & HiFiGAN GeneratorNSF (~3x faster decode!).
    - Official RMVPE GPU FP16 pitch extractor (~6-9ms on RTX 4060) with FCPE (th=0.045) fallback.
    - Tail-only FAISS index retrieval (<0.5ms even on 175k-vector indexes).
    """

    def __init__(self, fp16: bool = True, assets_dir: Path = ASSETS_DIR) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_half = bool(fp16 and self.device.type == "cuda")
        self.assets_dir = Path(assets_dir)
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

        self._hubert = None
        self._final_proj: torch.nn.Linear | None = None
        self._rmvpe = None
        self._fcpe = None
        self._net_g: RvcSynthesizer | None = None
        self._index = None
        self._big_npy: np.ndarray | None = None
        self._big_gpu: torch.Tensor | None = None
        self._big_gpu_norm2: torch.Tensor | None = None
        self._resamplers: dict[tuple[int, int], torchaudio.transforms.Resample] = {}
        self._graph_pool = None
        self._hubert_graphs: dict[tuple[int, str], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}
        self._netg_graphs: dict[tuple[int, int, int, bool, int], tuple] = {}

        self._model_path: str = ""
        self._model_name: str = ""
        self._tgt_sr: int = 40000
        self._version: str = "v2"
        self._use_f0: bool = True

    def _clear_cuda_graphs(self, keep_base: bool = False) -> None:
        self._netg_graphs.clear()
        if not keep_base:
            self._hubert_graphs.clear()
            if self._rmvpe is not None:
                self._rmvpe.clear_graphs()
            self._graph_pool = None

    def _ensure_graph_pool(self):
        if self._graph_pool is None and self.device.type == "cuda":
            self._graph_pool = torch.cuda.graph_pool_handle()
        return self._graph_pool

    @property
    def capabilities(self) -> EngineCapabilities:
        dev = (
            f"CUDA ({torch.cuda.get_device_name(0)})"
            if self.device.type == "cuda"
            else "CPU"
        )
        return EngineCapabilities(
            name="RVC v2 旗舰 (CUDA FP16 + RMVPE)" if self.is_half else "RVC v2 (FP32)",
            supports_realtime=True,
            supports_offline=True,
            supports_index=True,
            device_label=dev,
        )

    @property
    def is_loaded(self) -> bool:
        return self._net_g is not None and self._hubert is not None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_hubert(self) -> None:
        if self._hubert is not None:
            return
        local_dir = self.assets_dir / "contentvec"
        if not (local_dir / "config.json").exists():
            raise FileNotFoundError(
                "尚未下载 ContentVec 基础权重。请在「路由与设置 -> AI 基础模型权重」中点击一键下载，"
                "或运行 `python scripts/download_assets.py`。"
            )
        from transformers import HubertModel

        logger.info("Loading ContentVec from %s ...", local_dir)
        model = HubertModel.from_pretrained(str(local_dir))
        model.eval()
        model = model.to(self.device)
        if self.is_half:
            model = model.half()
        self._hubert = model
        logger.info("ContentVec loaded on %s (fp16=%s).", self.device, self.is_half)

    def _ensure_v1_final_proj(self) -> None:
        """Load ContentVec v1 768->256 projection ONLY when an RVC v1 model is actually loaded."""
        if self._final_proj is not None:
            return
        bin_path = self.assets_dir / "contentvec" / "pytorch_model.bin"
        if not bin_path.exists():
            return
        try:
            sd_raw = torch.load(str(bin_path), map_location="cpu", weights_only=True)
            if "final_proj.weight" in sd_raw and "final_proj.bias" in sd_raw:
                proj = torch.nn.Linear(768, 256)
                proj.weight.data.copy_(sd_raw["final_proj.weight"])
                proj.bias.data.copy_(sd_raw["final_proj.bias"])
                proj.eval()
                proj = proj.to(self.device)
                if self.is_half:
                    proj = proj.half()
                self._final_proj = proj
            del sd_raw
        except Exception as exc:
            logger.debug("Optional final_proj load skipped: %s", exc)

    def _ensure_rmvpe(self) -> bool:
        if self._rmvpe is not None:
            return True
        rmvpe_path = self.assets_dir / "rmvpe.pt"
        if not rmvpe_path.exists() or rmvpe_path.stat().st_size < 10_000_000:
            return False
        from mvoice.engines.rmvpe import RMVPE

        logger.info("Loading RMVPE pitch extractor from %s ...", rmvpe_path)
        self._rmvpe = RMVPE(rmvpe_path, is_half=self.is_half, device=self.device)
        return True

    def _ensure_fcpe(self) -> None:
        if self._fcpe is not None:
            return
        import torchfcpe

        logger.info("Loading bundled FCPE F0 model on %s ...", self.device)
        self._fcpe = torchfcpe.spawn_bundled_infer_model(device=str(self.device))

    def load_model(self, model_path: str, index_path: str = "") -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"RVC 模型文件不存在: {path}")

        self._ensure_hubert()

        logger.info("Loading RVC checkpoint: %s", path)
        cpt = torch.load(str(path), map_location="cpu", weights_only=False)
        if "config" not in cpt or "weight" not in cpt:
            raise ValueError("无效的 RVC .pth 模型文件（缺少 config 或 weight 字段）。")

        cfg = list(cpt["config"])
        tgt_sr = int(cfg[-1])
        if "emb_g.weight" in cpt["weight"]:
            cfg[-3] = int(cpt["weight"]["emb_g.weight"].shape[0])

        use_f0 = bool(cpt.get("f0", 1))
        version = str(cpt.get("version", "v1"))
        if "enc_p.emb_phone.weight" in cpt["weight"]:
            in_dim = int(cpt["weight"]["enc_p.emb_phone.weight"].shape[1])
            version = "v2" if in_dim == 768 else "v1"

        net_g = RvcSynthesizer(*cfg, version=version, use_f0=use_f0)
        net_g.load_state_dict(cpt["weight"], strict=False)
        net_g.eval()
        try:
            net_g.remove_weight_norm()
        except Exception:
            pass
        net_g = net_g.to(self.device)
        if self.is_half:
            net_g = net_g.half()

        if version == "v1":
            self._ensure_v1_final_proj()

        if use_f0:
            if not self._ensure_rmvpe():
                self._ensure_fcpe()

        index = None
        big_npy = None
        big_gpu = None
        big_gpu_norm2 = None
        expected_dim = 768 if version == "v2" else 256
        if index_path and Path(index_path).exists():
            try:
                import faiss

                # Cap OpenMP threads to 2 to prevent 32-thread CPU spikes & laptop GPU Dynamic Boost throttling
                faiss.omp_set_num_threads(2)
                raw_bytes = Path(index_path).read_bytes()
                cand_idx = faiss.deserialize_index(np.frombuffer(raw_bytes, dtype=np.uint8))
                if int(cand_idx.d) != expected_dim:
                    logger.warning(
                        "Skipping mismatched FAISS index (%d-dim vs model %d-dim): %s",
                        cand_idx.d,
                        expected_dim,
                        index_path,
                    )
                else:
                    index = cand_idx
                    # Store vectors in float16 to cut system RAM usage in half on large indexes
                    big_npy = index.reconstruct_n(0, index.ntotal).astype(np.float16, copy=False)
                    # For compact indexes (<= 60k vectors, <= ~90MB VRAM), run exact top-8 retrieval
                    # 100% on GPU FP16 -> eliminates mid-pipeline CPU sync & OpenMP usage!
                    if self.device.type == "cuda" and int(index.ntotal) <= 60_000:
                        big_gpu = torch.from_numpy(big_npy).to(self.device, dtype=torch.float16)
                        big_gpu_norm2 = big_gpu.float().pow(2).sum(dim=1)
                        logger.info(
                            "Loaded GPU-FP16 FAISS index (%d vectors, %.1fMB VRAM): %s",
                            index.ntotal,
                            big_gpu.numel() * 2 / 1e6,
                            index_path,
                        )
                    else:
                        logger.info("Loaded CPU-FAISS index (%d vectors, fp16 RAM): %s", index.ntotal, index_path)
            except Exception as exc:
                logger.warning("Failed to load FAISS index %s: %s", index_path, exc)

        self._clear_cuda_graphs(keep_base=True)
        self._net_g = net_g
        self._index = index
        self._big_npy = big_npy
        self._big_gpu = big_gpu
        self._big_gpu_norm2 = big_gpu_norm2
        self._tgt_sr = tgt_sr
        self._version = version
        self._use_f0 = use_f0
        self._model_path = str(path)
        self._model_name = path.stem

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        # Eager warmup (graph capture happens cleanly on the audio worker thread for active block_ms)
        try:
            t_w = np.arange(int(48000 * 1.62), dtype=np.float32) / 48000.0
            dummy = (0.15 * np.sin(2.0 * np.pi * 220.0 * t_w)).astype(np.float32)
            f0_m = "rmvpe" if self._rmvpe is not None else "fcpe"
            warm_idx = 0.30 if self._index is not None else 0.0
            self.convert_chunk(
                dummy,
                48000,
                ConversionParams(index_rate=warm_idx, f0_method=f0_m, return_frames=0),
            )
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            logger.debug("RVC warmup skipped: %s", exc)

        logger.info(
            "RVC model ready: %s (version=%s, f0=%s, sr=%d, rmvpe=%s)",
            self._model_name,
            version,
            use_f0,
            tgt_sr,
            self._rmvpe is not None,
        )

    def _gpu_resample(self, wav_t: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
        if orig_sr == target_sr:
            return wav_t
        key = (orig_sr, target_sr)
        resampler = self._resamplers.get(key)
        if resampler is None:
            if len(self._resamplers) >= 10:
                self._resamplers.clear()
            resampler = torchaudio.transforms.Resample(orig_sr, target_sr).to(self.device)
            self._resamplers[key] = resampler
        return resampler(wav_t.float())

    def trim_vram_cache(self) -> None:
        """Release unused PyTorch allocator cache safely while keeping loaded weights & graphs intact."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def unload_model(self, keep_base_assets: bool = False) -> None:
        self._clear_cuda_graphs(keep_base=keep_base_assets)
        self._net_g = None
        self._index = None
        self._big_npy = None
        self._big_gpu = None
        self._big_gpu_norm2 = None
        self._model_path = ""
        self._model_name = ""
        if not keep_base_assets:
            self._hubert = None
            self._final_proj = None
            self._rmvpe = None
            self._fcpe = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        logger.info("RVC model unloaded and VRAM cache cleared.")

    def _run_hubert(self, feats_in: torch.Tensor, use_cuda_graph: bool = False) -> torch.Tensor:
        assert self._hubert is not None

        def _forward(x_in: torch.Tensor) -> torch.Tensor:
            if self._version == "v2":
                return self._hubert(x_in).last_hidden_state
            out_h = self._hubert(x_in, output_hidden_states=True)
            h = out_h.hidden_states[9]
            if self._final_proj is not None:
                return self._final_proj(h)
            return h[..., :256] if h.shape[-1] > 256 else h

        if not use_cuda_graph or self.device.type != "cuda":
            return _forward(feats_in)

        key = (int(feats_in.shape[1]), self._version)
        entry = self._hubert_graphs.get(key)
        if entry is None:
            try:
                if len(self._hubert_graphs) >= 2:
                    self._hubert_graphs.clear()
                pool = self._ensure_graph_pool()
                static_in = feats_in.clone()
                s = torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream(device=self.device))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _ = _forward(static_in)
                torch.cuda.current_stream(device=self.device).wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    static_out = _forward(static_in)
                entry = (g, static_in, static_out)
                self._hubert_graphs[key] = entry
            except Exception as exc:
                logger.debug("ContentVec CUDA Graph capture skipped: %s", exc)
                return _forward(feats_in)

        g, static_in, static_out = entry
        static_in.copy_(feats_in)
        g.replay()
        return static_out.clone()

    def _run_net_g(
        self,
        feats: torch.Tensor,
        p_len: int,
        pitch_coarse: torch.Tensor | None,
        pitch_f0: torch.Tensor | None,
        sid_t: torch.Tensor,
        skip_head: int | None,
        return_length: int | None,
        formant_factor: float = 1.0,
        use_cuda_graph: bool = False,
    ) -> torch.Tensor:
        assert self._net_g is not None
        p_len_t = torch.tensor([p_len], device=self.device, dtype=torch.long)
        if (
            not use_cuda_graph
            or self.device.type != "cuda"
            or skip_head is None
            or return_length is None
        ):
            return self._net_g.infer(
                feats,
                p_len_t,
                pitch_coarse,
                pitch_f0,
                sid_t,
                skip_head=skip_head,
                return_length=return_length,
                formant_factor=formant_factor,
            )

        scaled_ret = max(1, int(round(return_length * formant_factor)))
        eff_factor = scaled_ret / float(return_length) if abs(formant_factor - 1.0) > 1e-3 else 1.0
        key = (p_len, int(skip_head), int(return_length), self._use_f0, scaled_ret)
        entry = self._netg_graphs.get(key)
        if entry is None:
            try:
                if len(self._netg_graphs) >= 2:
                    self._netg_graphs.clear()
                pool = self._ensure_graph_pool()
                s_feats = feats.clone()
                s_plen = p_len_t.clone()
                s_pc = pitch_coarse.clone() if pitch_coarse is not None else None
                s_f0 = pitch_f0.clone() if pitch_f0 is not None else None
                s_sid = sid_t.clone()
                s = torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream(device=self.device))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _ = self._net_g.infer(
                            s_feats, s_plen, s_pc, s_f0, s_sid,
                            skip_head=skip_head, return_length=return_length,
                            formant_factor=eff_factor,
                        )
                torch.cuda.current_stream(device=self.device).wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    s_out = self._net_g.infer(
                        s_feats, s_plen, s_pc, s_f0, s_sid,
                        skip_head=skip_head, return_length=return_length,
                        formant_factor=eff_factor,
                    )
                entry = (g, s_feats, s_plen, s_pc, s_f0, s_sid, s_out)
                self._netg_graphs[key] = entry
            except Exception as exc:
                logger.debug("RvcSynthesizer CUDA Graph capture skipped: %s", exc)
                return self._net_g.infer(
                    feats, p_len_t, pitch_coarse, pitch_f0, sid_t,
                    skip_head=skip_head, return_length=return_length,
                    formant_factor=eff_factor,
                )

        g, s_feats, _s_plen, s_pc, s_f0, s_sid, s_out = entry
        s_feats.copy_(feats)
        if s_pc is not None and pitch_coarse is not None:
            s_pc.copy_(pitch_coarse)
        if s_f0 is not None and pitch_f0 is not None:
            s_f0.copy_(pitch_f0)
        s_sid.copy_(sid_t)
        g.replay()
        return s_out.clone()

    def _extract_f0(
        self,
        wav_16k_t: torch.Tensor,
        target_len: int,
        pitch_semitones: float,
        f0_method: str = "rmvpe",
        use_cuda_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_rmvpe = (f0_method == "rmvpe") and self._ensure_rmvpe()
        if use_rmvpe and self._rmvpe is not None:
            pool = self._ensure_graph_pool() if use_cuda_graph else None
            f0 = self._rmvpe.infer_from_audio_tensor(
                wav_16k_t,
                thred=0.03,
                use_cuda_graph=use_cuda_graph,
                graph_pool=pool,
            )
            if f0.numel() != target_len:
                f0 = F.interpolate(
                    f0.view(1, 1, -1), size=target_len, mode="nearest"
                ).view(-1)
        else:
            self._ensure_fcpe()
            assert self._fcpe is not None
            audio_t = wav_16k_t.float().unsqueeze(-1)  # (1, T, 1)
            with torch.inference_mode():
                f0 = self._fcpe.infer(
                    audio_t,
                    sr=16000,
                    decoder_mode="local_argmax",
                    threshold=0.045,  # Calibrated threshold avoids buzzing on unvoiced consonants
                    f0_min=50.0,
                    f0_max=1100.0,
                    interp_uv=False,
                    output_interp_target_length=target_len,
                )
            f0 = f0.squeeze(0).squeeze(-1)

        # Bridge 1~2 frame (10~20ms) unvoiced F0 dropouts inside soft/mumbled vowels to eliminate vocal cracks
        n_f = f0.numel()
        if n_f >= 4:
            f0 = f0.clone()
            # 1-frame micro-gap: [V, 0, V] -> linear average when within +-7 semitones
            left1, mid1, right1 = f0[:-2], f0[1:-1], f0[2:]
            ratio1 = left1 / torch.clamp(right1, min=1.0)
            gap1 = (mid1 <= 1.0) & (left1 > 1.0) & (right1 > 1.0) & (ratio1 >= 0.67) & (ratio1 <= 1.50)
            f0[1:-1] = torch.where(gap1, 0.5 * (left1 + right1), mid1)

            # 2-frame micro-gap: [V, 0, 0, V] -> smooth linear bridge
            l2, m2a, m2b, r2 = f0[:-3], f0[1:-2], f0[2:-1], f0[3:]
            ratio2 = l2 / torch.clamp(r2, min=1.0)
            gap2 = (m2a <= 1.0) & (m2b <= 1.0) & (l2 > 1.0) & (r2 > 1.0) & (ratio2 >= 0.67) & (ratio2 <= 1.50)
            f0[1:-2] = torch.where(gap2, (2.0 * l2 + r2) / 3.0, m2a)
            f0[2:-1] = torch.where(gap2, (l2 + 2.0 * r2) / 3.0, m2b)

        # Edge-preserving 3-tap median ONLY when all 3 neighbors are voiced (never erodes soft syllable onsets!)
        if n_f >= 3:
            f0_pad = F.pad(f0.view(1, 1, -1), (1, 1), mode="replicate").view(-1)
            a, b, c = f0_pad[:-2], f0_pad[1:-1], f0_pad[2:]
            all_voiced = (a > 1.0) & (b > 1.0) & (c > 1.0)
            f0_med = torch.median(torch.stack([a, b, c], dim=0), dim=0).values
            f0 = torch.where(all_voiced, f0_med, f0)

        if abs(pitch_semitones) > 1e-3:
            f0 = f0 * (2.0 ** (pitch_semitones / 12.0))

        # Quantize F0 to RVC 1..255 mel bins
        f0_mel_min = 1127.0 * math.log(1.0 + 50.0 / 700.0)
        f0_mel_max = 1127.0 * math.log(1.0 + 1100.0 / 700.0)
        f0_mel = 1127.0 * torch.log(1.0 + torch.clamp(f0, min=0.0) / 700.0)
        voiced = f0_mel > 0
        f0_coarse = torch.ones_like(f0, dtype=torch.long)
        if torch.any(voiced):
            scaled = (f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
            f0_coarse[voiced] = torch.clamp(torch.round(scaled), 1.0, 255.0).long()

        return f0_coarse.unsqueeze(0), f0.unsqueeze(0)

    def _match_rms(self, src: np.ndarray, out: np.ndarray, mix_rate: float) -> np.ndarray:
        mix_rate = float(np.clip(mix_rate, 0.0, 1.0))
        if mix_rate >= 0.99 or src.size == 0 or out.size == 0:
            return out
        n = min(src.size, out.size)
        src_seg = src[-n:]
        out_seg = out[-n:]
        win = min(1024, max(64, n // 4))
        hop = max(32, win // 4)

        def _env(arr: np.ndarray) -> np.ndarray:
            pad = win // 2
            xp = np.pad(arr * arr, (pad, pad), mode="reflect")
            cs = np.concatenate([[0.0], np.cumsum(xp, dtype=np.float64)])
            frames = np.arange(0, arr.size, hop)
            end_idx = np.minimum(frames + win, cs.size - 1)
            means = (cs[end_idx] - cs[frames]) / np.maximum(end_idx - frames, 1)
            rms = np.sqrt(np.maximum(means, 1e-10)).astype(np.float32)
            return np.interp(np.arange(arr.size), frames, rms).astype(np.float32)

        rms_src = _env(src_seg)
        rms_out = _env(out_seg)
        ratio = np.power(np.maximum(rms_src, 1e-4), 1.0 - mix_rate) * np.power(
            np.maximum(rms_out, 1e-4), mix_rate - 1.0
        )
        matched = np.clip(out_seg * np.clip(ratio, 0.35, 3.0), -0.98, 0.98).astype(np.float32)
        return matched

    @torch.inference_mode()
    def convert_chunk(
        self,
        audio: np.ndarray,
        sample_rate: int,
        params: ConversionParams,
    ) -> np.ndarray:
        if not self.is_loaded or self._net_g is None or self._hubert is None:
            raise RuntimeError("RVC 模型尚未加载。")

        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x

        # 1. GPU resample to 16kHz (<0.3ms)
        wav_src_t = torch.from_numpy(x).unsqueeze(0).to(self.device)
        wav_16k_t = self._gpu_resample(wav_src_t, sample_rate, 16000)

        # Center-align padding for Hubert 7-layer CNN (stride 320, kernel receptive field 400)
        pad_r = 320
        # Gently lift quiet speech RMS in FP32 before FP16 cast so ContentVec GroupNorm stays crisp without lifting pause hiss
        hub_src = wav_16k_t
        hub_rms = torch.sqrt(torch.mean(hub_src * hub_src) + 1e-10)
        hub_scale = torch.where(
            hub_rms > 0.006,
            torch.clamp(0.12 / hub_rms, min=0.5, max=6.0),
            torch.ones_like(hub_rms),
        )
        wav_hub_t = F.pad(hub_src * hub_scale, (80, pad_r), mode="reflect")
        feats_in = wav_hub_t.half() if self.is_half else wav_hub_t.float()

        # 2. ContentVec feature extraction over full 1.5s+ context (CUDA Graph accelerated in streaming)
        use_graph = self.device.type == "cuda" and params.return_frames > 0
        feats = self._run_hubert(feats_in, use_cuda_graph=use_graph)

        feats0 = feats.clone() if (self._use_f0 and params.protect < 0.5) else None

        # 3. Tail-only FAISS retrieval (100% GPU FP16 when <=60k vectors -> zero CPU sync!)
        if (
            self._index is not None
            and self._big_npy is not None
            and params.index_rate > 0.01
        ):
            t50 = feats.shape[1]
            if params.return_frames > 0:
                tail_50 = min(t50, (params.return_frames // 2) + 12)
                start_50 = t50 - tail_50
            else:
                start_50 = 0
            k = min(8, int(self._index.ntotal))
            if self._big_gpu is not None and self._big_gpu_norm2 is not None:
                q = feats[0, start_50:].to(dtype=torch.float16)
                dots = torch.matmul(q, self._big_gpu.t())
                d2 = (
                    q.float().pow(2).sum(dim=1, keepdim=True)
                    + self._big_gpu_norm2.unsqueeze(0)
                    - 2.0 * dots.float()
                ).clamp(min=1e-6)
                vals, idxs = torch.topk(d2, k=k, dim=1, largest=False)
                w = 1.0 / (vals * vals)
                w = w / torch.clamp(w.sum(dim=1, keepdim=True), min=1e-9)
                retrieved_t = (
                    (self._big_gpu[idxs].float() * w.unsqueeze(-1)).sum(dim=1).unsqueeze(0).to(feats.dtype)
                )
            else:
                npy = feats[0, start_50:].float().cpu().numpy()
                score, ix = self._index.search(npy, k=k)
                weight = np.square(1.0 / np.maximum(score, 1e-6))
                weight /= np.sum(weight, axis=1, keepdims=True)
                vecs = self._big_npy[ix].astype(np.float32, copy=False)
                retrieved = np.sum(vecs * np.expand_dims(weight, axis=2), axis=1)
                retrieved_t = torch.from_numpy(retrieved).unsqueeze(0).to(
                    device=self.device, dtype=feats.dtype
                )
            blended = retrieved_t * params.index_rate + feats[:, start_50:] * (1.0 - params.index_rate)
            if start_50 == 0:
                feats = blended
            else:
                feats = torch.cat([feats[:, :start_50], blended], dim=1)

        # 4. Upsample 2x (50Hz -> 100Hz = 10ms per frame)
        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2.0, mode="nearest").permute(
            0, 2, 1
        )
        if feats0 is not None:
            feats0 = F.interpolate(
                feats0.permute(0, 2, 1), scale_factor=2.0, mode="nearest"
            ).permute(0, 2, 1)

        expected_frames = max(1, wav_16k_t.shape[1] // 160)
        p_len = min(feats.shape[1], expected_frames)
        feats = feats[:, :p_len, :]
        if feats0 is not None:
            feats0 = feats0[:, :p_len, :]

        # Real-time AI formant shift (vocal tract scaling): shift F0 by -qf and speed-resample output by 2^(qf/12)
        formant_val = float(np.clip(params.formant_shift, -1.0, 1.0))
        formant_semi = formant_val * 2.5 if abs(formant_val) >= 0.03 else 0.0
        formant_factor = float(2.0 ** (formant_semi / 12.0)) if abs(formant_semi) > 1e-3 else 1.0

        pitch_coarse = None
        pitch_f0 = None
        if self._use_f0:
            pitch_coarse, pitch_f0 = self._extract_f0(
                wav_16k_t,
                p_len,
                params.pitch_semitones - formant_semi,
                f0_method=params.f0_method,
                use_cuda_graph=use_graph,
            )
            if feats0 is not None:
                unvoiced = (pitch_f0.unsqueeze(-1) < 1.0).to(feats.dtype)
                feats = feats * (1.0 - unvoiced * (1.0 - params.protect)) + feats0 * (
                    unvoiced * (1.0 - params.protect)
                )
            if self.is_half:
                pitch_f0 = pitch_f0.half()

        # 5. Synthesize ONLY the final `return_frames` via skip_head + CUDA Graph (~4ms on RTX 4060!)
        skip_head = None
        return_length = None
        if params.return_frames > 0 and p_len > params.return_frames:
            return_length = int(params.return_frames)
            skip_head = p_len - return_length

        sid_t = torch.tensor([params.speaker_id], device=self.device, dtype=torch.long)
        audio_out = self._run_net_g(
            feats,
            p_len,
            pitch_coarse,
            pitch_f0,
            sid_t,
            skip_head=skip_head,
            return_length=return_length,
            formant_factor=formant_factor,
            use_cuda_graph=use_graph,
        )
        if abs(formant_factor - 1.0) > 1e-3:
            # Quantize effective sr to 200Hz steps so GPU resampler cache stays tiny & fast
            actual_factor = (
                max(1, int(round(return_length * formant_factor))) / float(return_length)
                if return_length is not None
                else formant_factor
            )
            eff_src_sr = max(16000, int(round(self._tgt_sr * actual_factor / 200.0) * 200))
        else:
            eff_src_sr = self._tgt_sr
        wav_out_t = self._gpu_resample(audio_out[0], eff_src_sr, sample_rate)
        wav_out = wav_out_t[0].float().cpu().numpy()

        # Match length & natural RMS dynamics against the exact corresponding tail of `x`
        target_samples = (
            int(round(return_length * sample_rate / 100.0))
            if return_length is not None
            else x.size
        )
        if wav_out.size > target_samples:
            wav_out = wav_out[-target_samples:]
        elif wav_out.size < target_samples:
            wav_out = np.pad(wav_out, (target_samples - wav_out.size, 0), mode="constant")

        wav_out = self._match_rms(x[-target_samples:], wav_out, params.rms_mix_rate)
        return np.clip(wav_out, -0.98, 0.98).astype(np.float32)

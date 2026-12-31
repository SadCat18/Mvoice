"""Phase 1 RVC v1/v2 PyTorch CUDA FP16 voice conversion engine (ContentVec + FCPE + FAISS)."""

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
    """Game-friendly RVC v2 PyTorch CUDA FP16 inference engine.

    - Uses `transformers.HubertModel` (ContentVec) so zero `fairseq` compilation is needed.
    - Uses `torchfcpe` bundled model for ultra-low-latency GPU F0 extraction (~3-6ms on RTX 4060).
    - Supports optional FAISS `.index` feature retrieval and clean VRAM release on unload.
    """

    def __init__(self, fp16: bool = True, assets_dir: Path = ASSETS_DIR) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_half = bool(fp16 and self.device.type == "cuda")
        self.assets_dir = Path(assets_dir)
        if self.device.type == "cuda":
            # Keep cudnn.benchmark=False to prevent costly kernel re-tuning spikes on audio chunks
            torch.backends.cudnn.benchmark = False
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

        self._hubert = None
        self._final_proj: torch.nn.Linear | None = None
        self._fcpe = None
        self._net_g: RvcSynthesizer | None = None
        self._index = None
        self._big_npy: np.ndarray | None = None
        self._resamplers: dict[tuple[int, int], torchaudio.transforms.Resample] = {}

        self._model_path: str = ""
        self._model_name: str = ""
        self._tgt_sr: int = 40000
        self._version: str = "v2"
        self._use_f0: bool = True

    @property
    def capabilities(self) -> EngineCapabilities:
        dev = (
            f"CUDA ({torch.cuda.get_device_name(0)})"
            if self.device.type == "cuda"
            else "CPU"
        )
        return EngineCapabilities(
            name="RVC v2 (PyTorch FP16)" if self.is_half else "RVC v2 (PyTorch FP32)",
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
                "尚未下载 ContentVec 基础权重。请在「设置 -> 基础模型权重」中点击一键下载，"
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

        # Load optional 768->256 final_proj for authentic RVC v1 model compatibility
        bin_path = local_dir / "pytorch_model.bin"
        if bin_path.exists():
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
            except Exception as exc:
                logger.debug("Optional final_proj load skipped: %s", exc)
        logger.info("ContentVec loaded on %s (fp16=%s).", self.device, self.is_half)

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
        # Infer spk_embed_dim from checkpoint weight so mismatched headers never crash
        if "emb_g.weight" in cpt["weight"]:
            cfg[-3] = int(cpt["weight"]["emb_g.weight"].shape[0])

        use_f0 = bool(cpt.get("f0", 1))
        version = str(cpt.get("version", "v1"))
        # Auto-detect v2 from enc_p.emb_phone.weight shape if version field missing
        if "enc_p.emb_phone.weight" in cpt["weight"]:
            in_dim = int(cpt["weight"]["enc_p.emb_phone.weight"].shape[1])
            version = "v2" if in_dim == 768 else "v1"

        net_g = RvcSynthesizer(*cfg, version=version, use_f0=use_f0)
        missing, unexpected = net_g.load_state_dict(cpt["weight"], strict=False)
        if missing:
            logger.debug("RVC state_dict missing keys: %s", missing[:5])
        if unexpected:
            logger.debug("RVC state_dict unexpected keys: %s", unexpected[:5])

        net_g.eval()
        try:
            net_g.remove_weight_norm()
        except Exception:
            pass
        net_g = net_g.to(self.device)
        if self.is_half:
            net_g = net_g.half()

        if use_f0:
            self._ensure_fcpe()

        # Optional FAISS index (deserialize from bytes so Unicode/Chinese Windows paths always work)
        index = None
        big_npy = None
        expected_dim = 768 if version == "v2" else 256
        if index_path and Path(index_path).exists():
            try:
                import faiss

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
                    big_npy = index.reconstruct_n(0, index.ntotal)
                    logger.info("Loaded FAISS index (%d vectors): %s", index.ntotal, index_path)
            except Exception as exc:
                logger.warning("Failed to load FAISS index %s: %s", index_path, exc)

        # Swap atomically and free old weights
        self._net_g = net_g
        self._index = index
        self._big_npy = big_npy
        self._tgt_sr = tgt_sr
        self._version = version
        self._use_f0 = use_f0
        self._model_path = str(path)
        self._model_name = path.stem

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        # Run 1-shot GPU kernel warmup so the very first spoken word has zero cold-start spike
        try:
            dummy = np.zeros(int(48000 * 0.25), dtype=np.float32)
            self.convert_chunk(dummy, 48000, ConversionParams(index_rate=0.0))
        except Exception as exc:
            logger.debug("RVC warmup skipped: %s", exc)
        logger.info(
            "RVC model ready: %s (version=%s, f0=%s, sr=%d)",
            self._model_name,
            version,
            use_f0,
            tgt_sr,
        )

    def _gpu_resample(self, wav_t: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
        if orig_sr == target_sr:
            return wav_t
        key = (orig_sr, target_sr)
        resampler = self._resamplers.get(key)
        if resampler is None:
            resampler = torchaudio.transforms.Resample(orig_sr, target_sr).to(self.device)
            self._resamplers[key] = resampler
        return resampler(wav_t.float())

    def unload_model(self, keep_base_assets: bool = False) -> None:
        """Unload model weights (and optionally base models) to free VRAM for 3A gaming."""
        self._net_g = None
        self._index = None
        self._big_npy = None
        self._model_path = ""
        self._model_name = ""
        if not keep_base_assets:
            self._hubert = None
            self._final_proj = None
            self._fcpe = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        logger.info("RVC model unloaded and VRAM cache cleared.")

    def _extract_f0(
        self,
        wav_16k_t: torch.Tensor,
        target_len: int,
        pitch_semitones: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_fcpe()
        assert self._fcpe is not None
        audio_t = wav_16k_t.float().unsqueeze(-1)  # (1, T, 1) already on GPU
        with torch.inference_mode():
            f0 = self._fcpe.infer(
                audio_t,
                sr=16000,
                decoder_mode="local_argmax",
                threshold=0.006,
                f0_min=50.0,
                f0_max=1100.0,
                interp_uv=False,
                output_interp_target_length=target_len,
            )
        f0 = f0.squeeze(0).squeeze(-1)  # (T,)
        # 3-tap median smoothing on voiced F0 frames removes single-frame octave glitches ("电音")
        if f0.numel() >= 3:
            voiced_mask = f0 > 1.0
            f0_pad = F.pad(f0.unsqueeze(0).unsqueeze(0), (1, 1), mode="replicate").squeeze(0).squeeze(0)
            stacked = torch.stack([f0_pad[:-2], f0_pad[1:-1], f0_pad[2:]], dim=0)
            f0_med = torch.median(stacked, dim=0).values
            f0 = torch.where(voiced_mask, f0_med, f0)
        if abs(pitch_semitones) > 1e-3:
            f0 = f0 * (2.0 ** (pitch_semitones / 12.0))

        # Quantize F0 to RVC 1..255 mel bins
        f0_mel_min = 1127.0 * math.log(1.0 + 50.0 / 700.0)
        f0_mel_max = 1127.0 * math.log(1.0 + 1100.0 / 700.0)
        f0_mel = 1127.0 * torch.log(1.0 + f0 / 700.0)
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
        win = 1024
        hop = 256

        def _env(x: np.ndarray) -> np.ndarray:
            pad = win // 2
            xp = np.pad(x * x, (pad, pad), mode="reflect")
            cs = np.concatenate([[0.0], np.cumsum(xp, dtype=np.float64)])
            frames = np.arange(0, x.size, hop)
            means = (cs[frames + win] - cs[frames]) / float(win)
            rms = np.sqrt(np.maximum(means, 1e-10)).astype(np.float32)
            return np.interp(np.arange(x.size), frames, rms).astype(np.float32)

        rms_src = _env(src)
        rms_out = _env(out)
        # Never crush clear RVC speech down to whisper volume when mic input is quiet
        ratio = np.power(np.maximum(rms_src, 1e-4), 1.0 - mix_rate) * np.power(
            np.maximum(rms_out, 1e-4), mix_rate - 1.0
        )
        return np.clip(out * np.clip(ratio, 0.55, 3.0), -0.98, 0.98).astype(np.float32)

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

        # 1. GPU-accelerated resample input to 16kHz for ContentVec & FCPE (<0.3ms on CUDA)
        wav_src_t = torch.from_numpy(x).unsqueeze(0).to(self.device)
        wav_16k_t = self._gpu_resample(wav_src_t, sample_rate, 16000)
        feats_in = wav_16k_t.half() if self.is_half else wav_16k_t.float()

        # 2. ContentVec feature extraction
        if self._version == "v2":
            feats = self._hubert(feats_in).last_hidden_state  # (1, T, 768)
        else:
            out_h = self._hubert(feats_in, output_hidden_states=True)
            feats = out_h.hidden_states[9]
            if self._final_proj is not None:
                feats = self._final_proj(feats)
            elif feats.shape[-1] > 256:
                feats = feats[..., :256]

        feats0 = feats.clone() if (self._use_f0 and params.protect < 0.5) else None

        # 3. Optional FAISS index retrieval
        if (
            self._index is not None
            and self._big_npy is not None
            and params.index_rate > 0.01
        ):
            npy = feats[0].float().cpu().numpy()
            k = min(8, int(self._index.ntotal))
            score, ix = self._index.search(npy, k=k)
            weight = np.square(1.0 / np.maximum(score, 1e-6))
            weight /= np.sum(weight, axis=1, keepdims=True)
            retrieved = np.sum(self._big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)
            retrieved_t = torch.from_numpy(retrieved).unsqueeze(0).to(
                device=self.device, dtype=feats.dtype
            )
            feats = retrieved_t * params.index_rate + feats * (1.0 - params.index_rate)

        # 4. Upsample features 2x (50Hz -> 100Hz frame rate expected by RVC synthesizer)
        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2.0, mode="nearest").permute(
            0, 2, 1
        )
        if feats0 is not None:
            feats0 = F.interpolate(
                feats0.permute(0, 2, 1), scale_factor=2.0, mode="nearest"
            ).permute(0, 2, 1)

        p_len = feats.shape[1]
        pitch_coarse = None
        pitch_f0 = None

        if self._use_f0:
            pitch_coarse, pitch_f0 = self._extract_f0(wav_16k_t, p_len, params.pitch_semitones)
            p_len = min(p_len, pitch_coarse.shape[1])
            feats = feats[:, :p_len, :]
            pitch_coarse = pitch_coarse[:, :p_len]
            pitch_f0 = pitch_f0[:, :p_len]
            if feats0 is not None:
                feats0 = feats0[:, :p_len, :]
                # Protect voiceless consonants using original features where F0 == 0
                unvoiced = (pitch_f0.unsqueeze(-1) < 1.0).to(feats.dtype)
                feats = feats * (1.0 - unvoiced * (1.0 - params.protect)) + feats0 * (
                    unvoiced * (1.0 - params.protect)
                )
            if self.is_half:
                pitch_f0 = pitch_f0.half()

        # 5. Synthesize waveform and resample back on GPU
        p_len_t = torch.tensor([p_len], device=self.device, dtype=torch.long)
        sid_t = torch.tensor([params.speaker_id], device=self.device, dtype=torch.long)
        audio_out = self._net_g.infer(feats, p_len_t, pitch_coarse, pitch_f0, sid_t)
        wav_out_t = self._gpu_resample(audio_out[0], self._tgt_sr, sample_rate)
        wav_out = wav_out_t[0].float().cpu().numpy()

        # Match output length & RMS dynamics smoothly
        if wav_out.size > x.size:
            wav_out = wav_out[-x.size :]
        elif wav_out.size < x.size:
            wav_out = np.pad(wav_out, (x.size - wav_out.size, 0), mode="constant")

        wav_out = self._match_rms(x, wav_out, params.rms_mix_rate)
        return np.clip(wav_out, -1.0, 1.0).astype(np.float32)

"""Self-contained PyTorch FP16/FP32 RMVPE pitch extractor (compatible with official rmvpe.pt)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

N_MELS = 128
N_CLASS = 360


class BiGRU(nn.Module):
    def __init__(self, input_features: int, hidden_features: int, num_layers: int) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_features,
            hidden_features,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(x)[0]


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, (1, 1))
            self.is_shortcut = True
        else:
            self.is_shortcut = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.shortcut(x) if self.is_shortcut else self.conv(x) + x


class ResEncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int] | None,
        n_blocks: int = 1,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_blocks = n_blocks
        self.conv = nn.ModuleList()
        self.conv.append(ConvBlockRes(in_channels, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv.append(ConvBlockRes(out_channels, out_channels, momentum))
        self.kernel_size = kernel_size
        if kernel_size is not None:
            self.pool = nn.AvgPool2d(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for block in self.conv:
            x = block(x)
        if self.kernel_size is not None:
            return x, self.pool(x)
        return x, x


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        in_size: int,
        n_encoders: int,
        kernel_size: tuple[int, int],
        n_blocks: int,
        out_channels: int = 16,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        self.latent_channels = []
        for _ in range(n_encoders):
            self.layers.append(
                ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum)
            )
            self.latent_channels.append([out_channels, in_size])
            in_channels = out_channels
            out_channels *= 2
            in_size //= 2
        self.out_size = in_size
        self.out_channel = out_channels

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        concat_tensors: list[torch.Tensor] = []
        x = self.bn(x)
        for layer in self.layers:
            t, x = layer(x)
            concat_tensors.append(t)
        return x, concat_tensors


class Intermediate(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_inters: int,
        n_blocks: int,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum))
        for _ in range(n_inters - 1):
            self.layers.append(
                ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x, _ = layer(x)
        return x


class ResDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int],
        n_blocks: int = 1,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels, out_channels, (3, 3), stride, (1, 1), out_padding, bias=False
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList()
        self.conv2.append(ConvBlockRes(out_channels * 2, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv2.append(ConvBlockRes(out_channels, out_channels, momentum))

    def forward(self, x: torch.Tensor, concat_tensor: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.cat((x, concat_tensor), dim=1)
        for block in self.conv2:
            x = block(x)
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_decoders: int,
        stride: tuple[int, int],
        n_blocks: int,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_decoders):
            out_channels = in_channels // 2
            self.layers.append(ResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum))
            in_channels = out_channels

    def forward(self, x: torch.Tensor, concat_tensors: list[torch.Tensor]) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, concat_tensors[-1 - i])
        return x


class DeepUnet(nn.Module):
    def __init__(
        self,
        kernel_size: tuple[int, int],
        n_blocks: int,
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(
            in_channels, N_MELS, en_de_layers, kernel_size, n_blocks, en_out_channels
        )
        self.intermediate = Intermediate(
            self.encoder.out_channel // 2,
            self.encoder.out_channel,
            inter_layers,
            n_blocks,
        )
        self.decoder = Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, concat_tensors = self.encoder(x)
        x = self.intermediate(x)
        x = self.decoder(x, concat_tensors)
        return x


class E2E(nn.Module):
    def __init__(
        self,
        n_blocks: int,
        n_gru: int,
        kernel_size: tuple[int, int],
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.unet = DeepUnet(
            kernel_size, n_blocks, en_de_layers, inter_layers, in_channels, en_out_channels
        )
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        if n_gru:
            self.fc = nn.Sequential(
                BiGRU(3 * N_MELS, 256, n_gru),
                nn.Linear(512, N_CLASS),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(3 * N_MELS, N_CLASS),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        mel = mel.transpose(-1, -2).unsqueeze(1)
        x = self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2)
        return self.fc(x)


def _hz_to_mel_htk(freqs: np.ndarray) -> np.ndarray:
    """HTK mel scale matching official RMVPE `librosa.filters.mel(..., htk=True)`."""
    return 2595.0 * np.log10(1.0 + freqs / 700.0)


def _mel_to_hz_htk(mels: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)


def _build_rmvpe_mel_basis(
    sr: int = 16000, n_fft: int = 1024, n_mels: int = 128, fmin: float = 30.0, fmax: float = 8000.0
) -> np.ndarray:
    """Exact librosa HTK + Slaney-area-normalized mel filterbank matching official RMVPE."""
    n_freqs = 1 + n_fft // 2
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs)
    min_mel = _hz_to_mel_htk(np.array([fmin]))[0]
    max_mel = _hz_to_mel_htk(np.array([fmax]))[0]
    mels = np.linspace(min_mel, max_mel, n_mels + 2)
    mel_f = _mel_to_hz_htk(mels)
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights


class MelSpectrogram(nn.Module):
    def __init__(
        self,
        is_half: bool,
        n_mel_channels: int = 128,
        sampling_rate: int = 16000,
        win_length: int = 1024,
        hop_length: int = 160,
        mel_fmin: float = 30.0,
        mel_fmax: float = 8000.0,
    ) -> None:
        super().__init__()
        self.is_half = is_half
        self.n_fft = win_length
        self.win_length = win_length
        self.hop_length = hop_length
        mel_basis = _build_rmvpe_mel_basis(
            sr=sampling_rate, n_fft=win_length, n_mels=n_mel_channels, fmin=mel_fmin, fmax=mel_fmax
        )
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis).float())
        self.register_buffer("hann_window", torch.hann_window(win_length).float())

    def forward(self, audio: torch.Tensor, center: bool = True) -> torch.Tensor:
        fft = torch.stft(
            audio.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.hann_window,
            center=center,
            return_complex=True,
        )
        magnitude = torch.sqrt(fft.real.pow(2) + fft.imag.pow(2) + 1e-9)
        mel = torch.matmul(self.mel_basis, magnitude)
        log_mel = torch.log(torch.clamp(mel, min=1e-5))
        return log_mel.half() if self.is_half else log_mel


def _fuse_conv_bn_inplace(module: nn.Module) -> None:
    """Fold every eval Conv2d+BatchNorm2d pair inside Sequential blocks (112 layers removed, 0 quality loss)."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    for name, child in list(module.named_children()):
        if isinstance(child, nn.Sequential):
            layers = list(child.children())
            fused_layers: list[nn.Module] = []
            i = 0
            while i < len(layers):
                if (
                    i + 1 < len(layers)
                    and isinstance(layers[i], nn.Conv2d)
                    and isinstance(layers[i + 1], nn.BatchNorm2d)
                ):
                    fused_layers.append(fuse_conv_bn_eval(layers[i], layers[i + 1]))
                    i += 2
                else:
                    fused_layers.append(layers[i])
                    i += 1
            setattr(module, name, nn.Sequential(*fused_layers))
        else:
            _fuse_conv_bn_inplace(child)


class RMVPE:
    """Fast GPU/CPU RMVPE pitch extractor with Conv+BN fusion and optional CUDA Graph acceleration."""

    def __init__(self, model_path: str | Path, is_half: bool = True, device: torch.device | str = "cuda") -> None:
        self.device = torch.device(device)
        self.is_half = bool(is_half and self.device.type == "cuda")

        model = E2E(4, 1, (2, 2))
        ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt)
        model.eval()
        _fuse_conv_bn_inplace(model)
        if self.is_half:
            model = model.half()
        self.model = model.to(self.device)
        self.mel_extractor = MelSpectrogram(self.is_half).to(self.device)

        cents_mapping = 20.0 * np.arange(N_CLASS, dtype=np.float32) + 1997.3794084376191
        cents_mapping = np.pad(cents_mapping, (4, 4))  # 368
        self.cents_mapping = torch.from_numpy(cents_mapping).to(self.device)
        self._graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}

    def clear_graphs(self) -> None:
        self._graphs.clear()

    def _run_model(
        self,
        mel: torch.Tensor,
        use_cuda_graph: bool = False,
        graph_pool=None,
    ) -> torch.Tensor:
        if not use_cuda_graph or self.device.type != "cuda":
            return self.model(mel)

        padded_t = int(mel.shape[-1])
        entry = self._graphs.get(padded_t)
        if entry is None:
            try:
                if len(self._graphs) >= 2:
                    self._graphs.clear()
                static_in = mel.clone()
                s = torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream(device=self.device))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _ = self.model(static_in)
                torch.cuda.current_stream(device=self.device).wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=graph_pool):
                    static_out = self.model(static_in)
                entry = (g, static_in, static_out)
                self._graphs[padded_t] = entry
            except Exception as exc:
                logger.debug("RMVPE CUDA Graph capture skipped: %s", exc)
                return self.model(mel)

        g, static_in, static_out = entry
        static_in.copy_(mel)
        g.replay()
        return static_out.clone()

    @torch.inference_mode()
    def infer_from_audio_tensor(
        self,
        audio_16k: torch.Tensor,
        thred: float = 0.03,
        use_cuda_graph: bool = False,
        graph_pool=None,
    ) -> torch.Tensor:
        """Extract F0 in Hz directly on GPU from 1D or (1, T) 16kHz tensor -> returns 1D float32 Hz tensor."""
        if audio_16k.dim() == 1:
            audio_16k = audio_16k.unsqueeze(0)
        mel = self.mel_extractor(audio_16k, center=True)  # (1, 128, T_frames)
        n_frames = mel.shape[-1]
        n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
        if n_pad > 0:
            mel = F.pad(mel, (0, n_pad), mode="constant")
        hidden = self._run_model(
            mel, use_cuda_graph=use_cuda_graph, graph_pool=graph_pool
        )[:, :n_frames, :].float().squeeze(0)  # (T, 360)

        # Vectorized local-average cent decoding on GPU (zero CPU transfer overhead!)
        max_idx = torch.argmax(hidden, dim=-1)  # (T,)
        salience_pad = F.pad(hidden, (4, 4))  # (T, 368)
        offsets = torch.arange(9, device=self.device).unsqueeze(0)  # (1, 9)
        gather_idx = max_idx.unsqueeze(1) + offsets  # (T, 9)
        local_salience = torch.gather(salience_pad, 1, gather_idx)
        local_cents = self.cents_mapping[gather_idx]
        cents = torch.sum(local_salience * local_cents, dim=-1) / torch.clamp(
            torch.sum(local_salience, dim=-1), min=1e-9
        )
        max_val = torch.max(hidden, dim=-1).values
        cents = torch.where(max_val > thred, cents, torch.zeros_like(cents))
        f0 = 10.0 * torch.pow(2.0, cents / 1200.0)
        f0 = torch.where(f0 == 10.0, torch.zeros_like(f0), f0)
        return f0

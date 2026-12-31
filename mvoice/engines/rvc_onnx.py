"""Phase 2 placeholder: ONNX Runtime + DirectML Intel iGPU offload engine."""

from __future__ import annotations

import numpy as np

from mvoice.engines.base import BaseVoiceEngine, ConversionParams, EngineCapabilities


class RvcOnnxDirectMlEngine(BaseVoiceEngine):
    """Reserved backend for Phase 2 ONNX/DirectML (Intel UHD iGPU) low-VRAM offload."""

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            name="RVC v2 (ONNX / DirectML 核显分流 - 二期预留)",
            supports_realtime=True,
            supports_offline=True,
            supports_index=True,
            device_label="DirectML (Planned)",
        )

    @property
    def is_loaded(self) -> bool:
        return False

    @property
    def model_name(self) -> str:
        return ""

    def load_model(self, model_path: str, index_path: str = "") -> None:
        raise NotImplementedError("ONNX / DirectML 核显分流引擎将在二期接入，当前请使用 RVC PyTorch FP16 引擎。")

    def unload_model(self) -> None:
        return None

    def convert_chunk(
        self,
        audio: np.ndarray,
        sample_rate: int,
        params: ConversionParams,
    ) -> np.ndarray:
        raise NotImplementedError("ONNX / DirectML 引擎尚未启用。")

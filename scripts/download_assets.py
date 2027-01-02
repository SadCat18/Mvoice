"""One-click base asset downloader for Mvoice (ContentVec weights, with China mirror support)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Callable

import requests
from tqdm import tqdm

from mvoice.config import ASSETS_DIR

CONTENTVEC_REPO = "lengyue233/content-vec-best"
CONTENTVEC_FILES = (
    "config.json",
    "pytorch_model.bin",
)
RMVPE_REPO = "lj1995/VoiceConversionWebUI"
RMVPE_FILE = "rmvpe.pt"
GTCRN_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx"
GTCRN_FILE = "gtcrn_simple.onnx"


def is_contentvec_ready(assets_dir: Path = ASSETS_DIR) -> bool:
    target = Path(assets_dir) / "contentvec"
    return (target / "config.json").exists() and (
        (target / "pytorch_model.bin").exists() or (target / "model.safetensors").exists()
    )


def is_rmvpe_ready(assets_dir: Path = ASSETS_DIR) -> bool:
    p = Path(assets_dir) / RMVPE_FILE
    return p.exists() and p.stat().st_size > 10_000_000


def is_gtcrn_ready(assets_dir: Path = ASSETS_DIR) -> bool:
    p = Path(assets_dir) / GTCRN_FILE
    return p.exists() and p.stat().st_size > 100_000


def _download_file(
    url: str,
    dest: Path,
    progress_cb: Callable[[str, float], None] | None = None,
    label: str = "",
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        bar = tqdm(total=total, unit="B", unit_scale=True, desc=label or dest.name) if progress_cb is None else None
        try:
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    if bar is not None:
                        bar.update(len(chunk))
                    if progress_cb is not None and total > 0:
                        progress_cb(label or dest.name, min(1.0, downloaded / total))
        finally:
            if bar is not None:
                bar.close()
    os.replace(tmp, dest)


def download_contentvec(
    mirror: str = "https://hf-mirror.com",
    assets_dir: Path = ASSETS_DIR,
    progress_cb: Callable[[str, float], None] | None = None,
) -> Path:
    """Download ContentVec (transformers HubertModel format) to `models/assets/contentvec`."""
    base = mirror.rstrip("/")
    target_dir = Path(assets_dir) / "contentvec"
    target_dir.mkdir(parents=True, exist_ok=True)

    for fname in CONTENTVEC_FILES:
        dest = target_dir / fname
        if dest.exists() and dest.stat().st_size > 100:
            if progress_cb:
                progress_cb(f"{fname} (已存在)", 1.0)
            continue
        url = f"{base}/{CONTENTVEC_REPO}/resolve/main/{fname}"
        _download_file(url, dest, progress_cb=progress_cb, label=f"ContentVec/{fname}")

    rmvpe_dest = Path(assets_dir) / RMVPE_FILE
    if not (rmvpe_dest.exists() and rmvpe_dest.stat().st_size > 10_000_000):
        url = f"{base}/{RMVPE_REPO}/resolve/main/{RMVPE_FILE}"
        _download_file(url, rmvpe_dest, progress_cb=progress_cb, label="RMVPE/rmvpe.pt")
    elif progress_cb:
        progress_cb("rmvpe.pt (已存在)", 1.0)

    gtcrn_dest = Path(assets_dir) / GTCRN_FILE
    if not (gtcrn_dest.exists() and gtcrn_dest.stat().st_size > 100_000):
        try:
            _download_file(GTCRN_URL, gtcrn_dest, progress_cb=progress_cb, label="GTCRN/gtcrn_simple.onnx")
        except Exception:
            pass
    elif progress_cb:
        progress_cb("gtcrn_simple.onnx (已存在)", 1.0)
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 Mvoice 所需的 ContentVec 基础模型权重")
    parser.add_argument(
        "--mirror",
        default="https://hf-mirror.com",
        help="HuggingFace 镜像地址（默认国内镜像 https://hf-mirror.com）",
    )
    args = parser.parse_args()
    print(f"正在从 {args.mirror} 下载 ContentVec 基础模型权重...")
    out = download_contentvec(mirror=args.mirror)
    print(f"下载完成：{out}")


if __name__ == "__main__":
    main()

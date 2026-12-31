"""Synchronized Overlap-Add (SOLA) crossfader for artifact-free chunk stitching."""

from __future__ import annotations

import numpy as np


class SolaStitcher:
    """Phase-aligned overlap-add stitcher for streaming neural voice conversion.

    Given each newly converted block containing `block_size + crossfade_size + search_size`
    samples (aligned at the tail of the sliding window), finds the best correlation lag
    against the previous block's fade-out tail and smoothly crossfades the transition.
    """

    def __init__(self, crossfade_samples: int, search_samples: int | None = None) -> None:
        self.crossfade_samples = max(64, int(crossfade_samples))
        self.search_samples = (
            max(32, int(search_samples))
            if search_samples is not None
            else max(64, self.crossfade_samples // 2)
        )
        t = np.linspace(0.0, np.pi * 0.5, self.crossfade_samples, dtype=np.float32)
        self.fade_in = np.sin(t) ** 2
        self.fade_out = np.cos(t) ** 2
        self._prev_tail = np.zeros(self.crossfade_samples, dtype=np.float32)

    def reset(self) -> None:
        self._prev_tail.fill(0.0)

    def process(self, infer_chunk: np.ndarray, block_samples: int) -> np.ndarray:
        """Stitch `infer_chunk` with the stored previous tail and return `block_samples`.

        Expected `len(infer_chunk) >= block_samples + crossfade_samples + search_samples`.
        If shorter, gracefully pads or falls back to direct crossfade.
        """
        x = np.asarray(infer_chunk, dtype=np.float32).reshape(-1)
        cf = self.crossfade_samples
        sr = self.search_samples
        needed = block_samples + cf + sr

        if x.size < block_samples + cf:
            pad = np.zeros(block_samples + cf - x.size, dtype=np.float32)
            x = np.concatenate([x, pad])
            best_offset = 0
        elif x.size < needed:
            avail_sr = x.size - (block_samples + cf)
            best_offset = self._find_best_offset(x[: cf + avail_sr])
        else:
            # Take the final `needed` samples of the inference window
            x = x[-needed:]
            best_offset = self._find_best_offset(x[: cf + sr])

        aligned = x[best_offset : best_offset + block_samples + cf]
        out = aligned[:block_samples].copy()

        # Crossfade head with previous tail
        overlap = min(cf, block_samples)
        out[:overlap] = (
            self._prev_tail[:overlap] * self.fade_out[:overlap]
            + aligned[:overlap] * self.fade_in[:overlap]
        )

        # Save tail for next block
        if aligned.size >= block_samples + cf:
            self._prev_tail = aligned[block_samples : block_samples + cf].copy()
        else:
            self._prev_tail.fill(0.0)
        return out

    def fade_to_silence(self, block_samples: int) -> np.ndarray:
        """Gracefully decay the previous tail to silence when VAD skips inference."""
        out = np.zeros(block_samples, dtype=np.float32)
        overlap = min(self.crossfade_samples, block_samples)
        out[:overlap] = self._prev_tail[:overlap] * self.fade_out[:overlap]
        self._prev_tail.fill(0.0)
        return out

    def _find_best_offset(self, candidate: np.ndarray) -> int:
        cf = self.crossfade_samples
        prev = self._prev_tail
        prev_energy = float(np.dot(prev, prev))
        if prev_energy < 1e-8 or candidate.size <= cf:
            return 0

        # Valid cross-correlation: length = candidate.size - cf + 1
        corr = np.correlate(candidate, prev, mode="valid")
        # Normalize by local energy to avoid bias toward louder regions
        sq = candidate * candidate
        csum = np.concatenate([[0.0], np.cumsum(sq, dtype=np.float64)])
        win_energy = csum[cf:] - csum[:-cf]
        denom = np.sqrt(np.maximum(win_energy, 1e-10) * prev_energy)
        score = corr / denom
        return int(np.argmax(score))

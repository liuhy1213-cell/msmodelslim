"""Fit IQuest SWA static V scales to the BF16 values seen by the FA3 observer."""

from functools import lru_cache

import numpy as np
import torch


# Positive E4M3FN payloads. Payload 126 is the largest finite value (448).
_PAYLOAD = np.arange(127)
_MANTISSA = _PAYLOAD % 8
_GRID = np.where(_PAYLOAD < 8, _MANTISSA / 512, np.ldexp(1 + _MANTISSA / 8, _PAYLOAD // 8 - 7))
_MIDPOINTS = np.append((_GRID[1:] + _GRID[:-1]) / 2, np.inf)


class IQuestVScaleFitter:
    """Count BF16 magnitudes per (KV head, dimension), independent of token count."""

    def __init__(self):
        self._pages = np.full(256, -1, dtype=np.int32)
        self._counts = None
        self._rows = 0

    def update(self, samples: torch.Tensor):
        """Accumulate [tokens, channels] values in bounded host transfers."""
        if samples.dtype != torch.bfloat16:
            raise TypeError("IQuest SWA V-scale fitting requires BF16 pre-cache V")
        if samples.ndim != 2 or not samples.shape[1]:
            raise ValueError("Expected V calibration samples shaped [tokens, channels]")
        channels = samples.shape[1]
        if self._counts is None:
            self._counts = np.zeros((0, channels), dtype=np.uint32)
        if channels != self._counts.shape[1]:
            raise ValueError("IQuest V channel count changed during calibration")
        self._rows += samples.shape[0]
        if self._rows > np.iinfo(np.uint32).max and self._counts.dtype == np.uint32:
            self._counts = self._counts.astype(np.uint64)

        columns = np.arange(channels)
        # Each BF16 exponent present needs 128 mantissa bins. Unseen exponents
        # take no histogram storage, even if a single value is subnormal.
        for start in range(0, samples.shape[0], 512):
            chunk = samples[start:start + 512].detach().to("cpu").contiguous()
            bits = chunk.view(torch.int16).numpy().view(np.uint16) & 0x7fff
            exponents = bits >> 7
            present = np.flatnonzero(np.bincount(exponents.ravel(), minlength=256))
            if present[-1] == 255:
                raise ValueError("Nonfinite pre-cache V cannot be fitted")
            new = present[self._pages[present] < 0]
            if new.size:
                first = len(self._counts)
                self._pages[new] = first + np.arange(new.size) * 128
                counts = np.zeros((first + new.size * 128, channels), dtype=self._counts.dtype)
                counts[:first] = self._counts
                self._counts = counts
            bins = self._pages[exponents] + (bits & 127)
            np.add.at(self._counts, (bins, columns), 1)

    def fit(self, shared_exp: torch.Tensor, audit=None) -> torch.Tensor:
        """Minimize paired SSE differences; an exact tie preserves the original code."""
        if self._counts is None or not self._rows:
            raise ValueError("No IQuest V calibration samples were collected")
        base = shared_exp.detach().float().cpu().numpy()
        if base.shape != (self._counts.shape[1],) or not np.isfinite(base).all():
            raise ValueError("Expected a finite minmax E8M0 exponent per V channel")
        if (base != np.floor(base)).any() or (np.abs(base) > 127).any():
            raise ValueError("Invalid minmax E8M0 exponent")
        base = base.astype(np.int32) + 127
        candidates = np.stack((base, base + 1, base + 2, base - 1, np.full_like(base, 127))).clip(0, 254)
        exponents = np.flatnonzero(self._pages >= 0)
        mantissas = np.arange(128)
        bits = (exponents[:, None] * 128 + mantissas).ravel().astype(np.uint32)
        values = (bits << 16).view(np.float32).astype(np.float64)
        rows = (self._pages[exponents, None] + mantissas).ravel()

        @lru_cache(maxsize=16)
        def squared_error(code):
            step = 2.0 ** (int(code) - 127)
            normalized = values / step
            lower = np.searchsorted(_MIDPOINTS, normalized, side="left")
            rounded = lower + ((normalized == _MIDPOINTS[lower]) & ((lower & 1) == 1))
            return (_GRID[rounded] * step - values) ** 2

        delta = np.zeros(candidates.shape, dtype=np.float64)
        for original in np.unique(base):
            channels = np.flatnonzero(base == original)
            # Limit scratch space independently of number of KV heads.
            for start in range(0, len(channels), 16):
                cols = channels[start:start + 16]
                freq = self._counts[np.ix_(rows, cols)]
                for i in range(1, len(candidates)):
                    code = candidates[i, cols[0]]
                    delta[i, cols] = np.einsum("bc,b->c", freq, squared_error(code) - squared_error(original))
        selected = candidates[np.argmin(delta, axis=0), np.arange(len(base))]
        if audit is not None:
            audit["baseline_codes"] = base.tolist()
            audit["candidate_delta_sse"] = delta.tolist()
        return torch.from_numpy(selected - 127).to(device=shared_exp.device, dtype=shared_exp.dtype)

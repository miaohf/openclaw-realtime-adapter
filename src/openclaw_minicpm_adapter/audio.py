from __future__ import annotations

import base64
from dataclasses import dataclass, field

import numpy as np


def pcm16_b64_to_float32(audio_b64: str) -> np.ndarray:
    raw = base64.b64decode(audio_b64)
    if not raw:
        return np.array([], dtype=np.float32)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    if audio.size == 0:
        return b""
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2", copy=False).tobytes()


def float32_to_pcm16_b64(audio: np.ndarray) -> str:
    pcm = float32_to_pcm16(audio)
    if not pcm:
        return ""
    return base64.b64encode(pcm).decode("ascii")


def float32_b64_to_array(audio_b64: str) -> np.ndarray:
    raw = base64.b64decode(audio_b64)
    if not raw:
        return np.array([], dtype=np.float32)
    return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)


def array_to_float32_b64(audio: np.ndarray) -> str:
    if audio.size == 0:
        return ""
    return base64.b64encode(audio.astype("<f4", copy=False).tobytes()).decode("ascii")


def resample_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Small dependency-free mono resampler for realtime chunks."""
    if source_rate == target_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)

    target_len = max(1, int(round(audio.size * target_rate / source_rate)))
    if audio.size == 1:
        return np.full(target_len, float(audio[0]), dtype=np.float32)

    source_positions = np.arange(audio.size, dtype=np.float32)
    target_positions = np.linspace(0, audio.size - 1, target_len, dtype=np.float32)
    return np.interp(target_positions, source_positions, audio).astype(np.float32)


@dataclass
class StreamingResampler:
    """Drift-free streaming linear resampler.

    Resamples successive chunks of a continuous stream without duplicating or
    dropping samples at chunk boundaries. Carries one sample plus a fractional
    read position across calls so the global sample timeline stays exact.
    """

    source_rate: int
    target_rate: int
    _prev: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    _pos: float = 0.0  # next output read position, in source samples, within (prev + chunk)

    def process(self, audio: np.ndarray) -> np.ndarray:
        if self.source_rate == self.target_rate:
            return audio.astype(np.float32, copy=False)
        if audio.size == 0:
            return np.array([], dtype=np.float32)

        buf = np.concatenate([self._prev, audio]) if self._prev.size else audio
        step = self.source_rate / self.target_rate  # source samples per output sample
        last = buf.size - 1

        if last < self._pos:
            # Not enough new data to emit an output sample yet; keep accumulating.
            self._pos -= audio.size
            self._prev = buf[-1:].copy()
            return np.array([], dtype=np.float32)

        n_out = int(np.floor((last - self._pos) / step)) + 1
        out_idx = self._pos + step * np.arange(n_out, dtype=np.float64)
        output = np.interp(out_idx, np.arange(buf.size, dtype=np.float64), buf).astype(np.float32)

        # Carry: next buffer prepends buf[-1], so shift positions into its frame.
        self._pos = float(out_idx[-1] + step - last)
        self._prev = buf[-1:].copy()
        return output


@dataclass
class Pcm16Chunker:
    sample_rate: int
    chunk_ms: int
    _buffer: bytearray = field(default_factory=bytearray)

    @property
    def chunk_bytes(self) -> int:
        return max(1, int(self.sample_rate * self.chunk_ms / 1000)) * 2

    def push(self, pcm: bytes) -> list[bytes]:
        if pcm:
            self._buffer.extend(pcm)
        chunks: list[bytes] = []
        size = self.chunk_bytes
        while len(self._buffer) >= size:
            chunks.append(bytes(self._buffer[:size]))
            del self._buffer[:size]
        return chunks

    def flush(self) -> bytes:
        if not self._buffer:
            return b""
        remaining = bytes(self._buffer)
        self._buffer.clear()
        return remaining


def pcm16_b64_to_minicpm_float32_b64(
    audio_b64: str,
    *,
    source_rate: int,
    minicpm_rate: int,
    resampler: StreamingResampler | None = None,
) -> str:
    audio = pcm16_b64_to_float32(audio_b64)
    if resampler is not None:
        audio = resampler.process(audio)
    else:
        audio = resample_linear(audio, source_rate, minicpm_rate)
    return array_to_float32_b64(audio)


def minicpm_float32_b64_to_pcm16(
    audio_b64: str,
    *,
    source_rate: int,
    target_rate: int,
) -> bytes:
    audio = float32_b64_to_array(audio_b64)
    if source_rate != target_rate:
        audio = resample_linear(audio, source_rate, target_rate)
    return float32_to_pcm16(audio)

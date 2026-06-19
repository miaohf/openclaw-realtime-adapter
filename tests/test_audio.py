from openclaw_minicpm_adapter.audio import Pcm16Chunker, float32_to_pcm16
import numpy as np


def test_pcm16_chunker_emits_fixed_size_chunks():
    chunker = Pcm16Chunker(sample_rate=24000, chunk_ms=100)
    pcm = float32_to_pcm16(np.zeros(24000, dtype=np.float32))
    chunks = chunker.push(pcm)
    assert len(chunks) == 10
    assert all(len(chunk) == chunker.chunk_bytes for chunk in chunks)
    assert chunker.flush() == b""


def test_pcm16_chunker_flush_tail():
    chunker = Pcm16Chunker(sample_rate=24000, chunk_ms=100)
    pcm = b"\x00\x01" * 100
    chunks = chunker.push(pcm)
    assert chunks == []
    tail = chunker.flush()
    assert tail == pcm

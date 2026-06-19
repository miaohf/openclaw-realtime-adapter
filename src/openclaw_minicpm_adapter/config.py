from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


@dataclass(frozen=True)
class AdapterConfig:
    host: str = "0.0.0.0"
    port: int = 8099
    model_name: str = "openbmb/MiniCPM-o-4_5"
    backend_variant: str = "bf16"  # bf16 | awq — informational only for clients/logs
    api_key: str | None = None
    minicpm_gateway_url: str = "https://127.0.0.1:8006"
    minicpm_tls_verify: bool = False
    system_prompt: str = "你是 OpenClaw Discord 语音频道里的实时语音助手。请用自然、清楚的中文口语回答。默认简洁直接，复杂问题可以适当展开，但避免长篇大论。"
    input_sample_rate: int = 24_000
    minicpm_input_sample_rate: int = 16_000
    minicpm_output_sample_rate: int = 24_000
    output_sample_rate: int = 24_000
    # Output: MiniCPM already streams in ~realtime bursts. Forward immediately and
    # let OpenClaw/Discord buffer playback. Re-pacing here starves the client.
    output_audio_chunk_ms: int = 100
    output_audio_pace: bool = False
    output_prebuffer_ms: int = 240
    response_finish_delay_ms: int = 3000
    # Input pacing: MiniCPM-o full-duplex is input-clocked. Feed real audio at a
    # steady realtime cadence and add a short silence tail after speech. Do not
    # stream endless silence, or MiniCPM's limited audio context is exhausted.
    input_pacing: bool = True
    input_frame_ms: int = 40
    input_max_buffer_ms: int = 2000
    input_silence_tail_ms: int = 10000
    # Keep feeding silence while OpenClaw sends input sporadically (Discord VAD gaps).
    input_session_idle_ms: int = 180_000
    max_response_audio_ms: int = 0
    log_audio_deltas: bool = False
    log_events: bool = False
    log_input_every: int = 50  # log an input-audio summary every N appends (~1s at 20ms)
    max_ws_message_mb: int = 64

    @property
    def minicpm_ws_url(self) -> str:
        return normalize_minicpm_realtime_url(self.minicpm_gateway_url)


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_config() -> AdapterConfig:
    return AdapterConfig(
        host=os.getenv("ADAPTER_HOST", "0.0.0.0"),
        port=int(os.getenv("ADAPTER_PORT", "8099")),
        model_name=os.getenv("REALTIME_MODEL", "openbmb/MiniCPM-o-4_5"),
        backend_variant=os.getenv("MINICPM_BACKEND", "bf16").strip().lower() or "bf16",
        api_key=os.getenv("API_KEY") or None,
        minicpm_gateway_url=os.getenv("MINICPM_GATEWAY_URL", "https://127.0.0.1:8006"),
        minicpm_tls_verify=_bool_env("MINICPM_TLS_VERIFY", False),
        system_prompt=os.getenv(
            "MINICPM_SYSTEM_PROMPT",
            "你是 OpenClaw Discord 语音频道里的实时语音助手。请用自然、清楚的中文口语回答。默认简洁直接，复杂问题可以适当展开，但避免长篇大论。",
        ),
        input_sample_rate=int(os.getenv("OPENCLAW_INPUT_SAMPLE_RATE", "24000")),
        minicpm_input_sample_rate=int(os.getenv("MINICPM_INPUT_SAMPLE_RATE", "16000")),
        minicpm_output_sample_rate=int(os.getenv("MINICPM_OUTPUT_SAMPLE_RATE", "24000")),
        output_sample_rate=int(os.getenv("OPENCLAW_OUTPUT_SAMPLE_RATE", "24000")),
        output_audio_chunk_ms=int(os.getenv("OUTPUT_AUDIO_CHUNK_MS", "100")),
        output_audio_pace=_bool_env("OUTPUT_AUDIO_PACE", False),
        output_prebuffer_ms=int(os.getenv("OUTPUT_PREBUFFER_MS", "240")),
        response_finish_delay_ms=int(os.getenv("RESPONSE_FINISH_DELAY_MS", "3000")),
        input_pacing=_bool_env("INPUT_PACING", True),
        input_frame_ms=int(os.getenv("INPUT_FRAME_MS", "40")),
        input_max_buffer_ms=int(os.getenv("INPUT_MAX_BUFFER_MS", "2000")),
        input_silence_tail_ms=int(os.getenv("INPUT_SILENCE_TAIL_MS", "10000")),
        input_session_idle_ms=int(os.getenv("INPUT_SESSION_IDLE_MS", "180000")),
        max_response_audio_ms=int(os.getenv("MAX_RESPONSE_AUDIO_MS", "0")),
        log_audio_deltas=_bool_env("LOG_AUDIO_DELTAS", False),
        log_events=_bool_env("LOG_EVENTS", False),
        log_input_every=int(os.getenv("LOG_INPUT_EVERY", "50")),
        max_ws_message_mb=int(os.getenv("MAX_WS_MESSAGE_MB", "64")),
    )


def normalize_minicpm_realtime_url(base_url: str) -> str:
    """Return MiniCPM-o-Demo's audio realtime websocket URL."""
    raw = base_url.strip().rstrip("/")
    if not raw:
        raw = "https://127.0.0.1:8006"

    if raw.startswith("http://"):
        raw = "ws://" + raw[len("http://") :]
    elif raw.startswith("https://"):
        raw = "wss://" + raw[len("https://") :]
    elif not raw.startswith(("ws://", "wss://")):
        raw = "wss://" + raw

    parts = urlsplit(raw)
    path = parts.path or ""
    if not path or path == "/":
        path = "/v1/realtime"
    elif not path.endswith("/v1/realtime") and "/v1/realtime" not in path:
        path = path.rstrip("/") + "/v1/realtime"

    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query.setdefault("mode", "audio")
    return urlunsplit((parts.scheme, parts.netloc, path, urlencode(query), parts.fragment))

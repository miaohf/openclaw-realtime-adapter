# OpenClaw MiniCPM-o Realtime Adapter

OpenAI Realtime-compatible WebSocket adapter for:

```text
OpenClaw Discord voice channel
  -> /v1/realtime  (OpenAI Realtime-style PCM16 events)
  -> MiniCPM-o-Demo /v1/realtime?mode=audio
```

It targets the official [OpenBMB/MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo) audio duplex protocol. MiniCPM-o-Demo accepts 16 kHz mono float32 PCM base64 in `input.append`, and returns 24 kHz mono float32 PCM base64 in `response.output.delta(kind=audio)`. This adapter exposes the event names and PCM16 audio deltas expected by OpenClaw.

## What It Converts

- OpenClaw `input_audio_buffer.append` PCM16 24 kHz -> MiniCPM `input.append` float32 16 kHz.
- MiniCPM `response.output.delta(kind=audio)` float32 24 kHz -> OpenAI-style `response.output_audio.delta` PCM16 24 kHz.
- MiniCPM `response.output.delta(kind=text)` -> `response.output_audio_transcript.delta`.
- MiniCPM `response.output.delta(kind=listen)` -> completes the current OpenAI response.
- OpenClaw `response.cancel` / `conversation.item.truncate` -> suppresses stale upstream output until MiniCPM returns to `listen`.

MiniCPM-o-Demo audio mode does not emit `response.done` per turn, so the adapter uses `kind=listen` as the response boundary, matching the demo documentation.

## Quick Start

From this directory:

```bash
uv sync
cp .env.example .env
uv run openclaw-minicpm-adapter --port 8099
```

### 开发热加载

本地改代码后自动重启（监听 `src/openclaw_minicpm_adapter/`）：

```bash
uv run openclaw-minicpm-adapter --port 8099 --reload
```

Docker 开发模式（挂载源码 + `--reload`）：

```bash
docker compose -f docker-compose.dev.yml up --build
```

热加载会重启 HTTP 服务；**已连接的 WebSocket 会话会断开**，OpenClaw/Discord 需要重新连一次。`.env` 变更后也需要手动重启进程。

With your current MiniCPM-o-Demo deployment, the default upstream is:

```text
https://127.0.0.1:8006/v1/realtime?mode=audio
```

The default disables TLS verification because the demo usually uses a self-signed certificate. Set `MINICPM_TLS_VERIFY=true` if you use a trusted certificate.

Health check:

```bash
curl http://127.0.0.1:8099/health
```

## OpenClaw Config

Point OpenClaw at the adapter:

```json
{
  "voice": {
    "enabled": true,
    "mode": "bidi",
    "realtime": {
      "provider": "openai",
      "model": "openbmb/MiniCPM-o-4_5",
      "providers": {
        "openai": {
          "apiKey": "local",
          "azureEndpoint": "http://ai-6gpu:8099",
          "model": "openbmb/MiniCPM-o-4_5",
          "interruptResponseOnInputAudio": false,
          "prefixPaddingMs": 4000,
          "silenceDurationMs": 2600,
          "vadThreshold": 0.58
        }
      }
    }
  }
}
```

Leave `API_KEY` empty in the adapter if OpenClaw sends `apiKey: "local"`. If you set `API_KEY`, OpenClaw must send the same key as a Bearer token or `api_key` query parameter.

### Model name / `-awq` in the WebSocket URL

The adapter does **not** switch MiniCPM workers from `?model=` — that is determined by your MiniCPM-o-Demo `docker-compose` (currently **bf16**). OpenClaw may still connect with `?model=openbmb/MiniCPM-o-4_5-awq`; the adapter maps known aliases to `REALTIME_MODEL` and returns the canonical id in `session.created`.

Set in `.env`:

```bash
REALTIME_MODEL=openbmb/MiniCPM-o-4_5
MINICPM_BACKEND=bf16
```

Optional: change OpenClaw `model` to `openbmb/MiniCPM-o-4_5` so the URL matches the running backend (either works).

## Docker

```bash
docker compose up -d --build
```

If the adapter runs in Docker and MiniCPM-o-Demo runs on the host, set:

```bash
MINICPM_GATEWAY_URL=https://host.docker.internal:8006 docker compose up -d --build
```

On Linux Docker, the included compose file maps `host.docker.internal` to the host gateway.

## Choppy / 断断续续 audio

MiniCPM-o audio duplex already streams output in realtime, so the adapter
forwards audio deltas immediately and lets OpenClaw/Discord buffer them.

- `OUTPUT_AUDIO_PACE=false` (default): forward audio immediately. Do not slow,
  re-time, or stretch audio in the adapter; let OpenClaw/Discord handle playback buffering.
- `RESPONSE_FINISH_DELAY_MS=3000`: idle time after the last audio chunk before
  `response.done`. Finish is **not** triggered by MiniCPM `listen` events.

`.env` is loaded automatically on startup (override with `--env-file`).

## Notes

- This does not solve MiniCPM-o's long-memory/context limit. When the MiniCPM upstream closes because the audio duplex session exceeded its runtime/context window, the adapter forwards `session.closed` to OpenClaw; reconnecting creates a new MiniCPM session.
- The adapter is intentionally audio-only. Video frames from OpenClaw are ignored because Discord voice channel input is audio.
- Current resampling is lightweight numpy linear interpolation for low latency and minimal dependencies. For production audio quality, replace it with `soxr` or another streaming resampler.

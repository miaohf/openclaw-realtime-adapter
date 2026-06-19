from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse

from openclaw_minicpm_adapter import __version__
from openclaw_minicpm_adapter.config import AdapterConfig, load_config
from openclaw_minicpm_adapter.models import advertised_model_ids, resolve_client_model
from openclaw_minicpm_adapter.realtime import OpenClawMiniCpmSession

logger = logging.getLogger(__name__)


def _configure_logging(level: str = "info") -> None:
    """Ensure our package logs are emitted.

    Under ``uvicorn --reload`` the app runs in a worker subprocess that never
    executes ``main()``; without this, our ``logger.info`` calls are dropped
    because uvicorn only configures its own ``uvicorn.*`` loggers.
    """
    log_level = getattr(logging, level.upper(), logging.INFO)
    pkg_logger = logging.getLogger("openclaw_minicpm_adapter")
    pkg_logger.setLevel(log_level)
    if not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s.%(msecs)03d %(levelname)s:%(name)s:%(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        pkg_logger.addHandler(handler)
        pkg_logger.propagate = False


def create_app(config: AdapterConfig | None = None) -> FastAPI:
    cfg = config or load_config()
    _configure_logging(os.getenv("LOG_LEVEL", "info"))
    app = FastAPI(
        title="OpenClaw MiniCPM Realtime Adapter",
        version=__version__,
    )
    app.state.config = cfg
    app.state.started_at = time.time()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "healthy",
            "version": __version__,
            "model": cfg.model_name,
            "backend_variant": cfg.backend_variant,
            "minicpm_ws_url": cfg.minicpm_ws_url,
            "uptime_s": round(time.time() - app.state.started_at, 3),
        }

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "openbmb",
                }
                for model_id in advertised_model_ids(cfg.model_name)
            ],
        }

    @app.websocket("/v1/realtime")
    async def realtime(ws: WebSocket) -> None:
        if not _authorized(ws, cfg):
            await ws.close(code=1008, reason="Unauthorized")
            return
        client_model = ws.query_params.get("model")
        session_model = resolve_client_model(client_model, cfg.model_name)
        if client_model and client_model != session_model:
            logger.info(
                "WebSocket ?model=%r -> %r (backend=%s; query does not select MiniCPM worker)",
                client_model,
                session_model,
                cfg.backend_variant,
            )
        elif client_model:
            logger.info(
                "WebSocket ?model=%r (backend=%s)",
                client_model,
                cfg.backend_variant,
            )
        await ws.accept()
        session = OpenClawMiniCpmSession(
            cfg,
            ws,
            session_model=session_model,
            client_model=client_model,
        )
        await session.run()

    @app.get("/")
    async def root() -> JSONResponse:
        return JSONResponse({
            "name": "openclaw-minicpm-realtime-adapter",
            "version": __version__,
            "realtime": "/v1/realtime",
            "health": "/health",
        })

    return app


def _load_env_file(path: str) -> None:
    """Load KEY=VALUE pairs from a .env file without overriding real env vars."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    import os

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _authorized(ws: WebSocket, config: AdapterConfig) -> bool:
    if not config.api_key:
        return True
    auth = ws.headers.get("authorization", "")
    if auth == f"Bearer {config.api_key}":
        return True
    if ws.query_params.get("api_key") == config.api_key:
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenClaw MiniCPM-o realtime adapter")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--minicpm-gateway-url", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--log-level", default="info")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable hot reload for local development (watches src/)",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to a .env file to load before reading config (default: .env)",
    )
    args = parser.parse_args()

    _load_env_file(args.env_file)
    env_cfg = load_config()
    cfg = AdapterConfig(
        host=args.host or env_cfg.host,
        port=args.port or env_cfg.port,
        model_name=args.model_name or env_cfg.model_name,
        backend_variant=env_cfg.backend_variant,
        api_key=args.api_key if args.api_key is not None else env_cfg.api_key,
        minicpm_gateway_url=args.minicpm_gateway_url or env_cfg.minicpm_gateway_url,
        minicpm_tls_verify=env_cfg.minicpm_tls_verify,
        system_prompt=env_cfg.system_prompt,
        input_sample_rate=env_cfg.input_sample_rate,
        minicpm_input_sample_rate=env_cfg.minicpm_input_sample_rate,
        minicpm_output_sample_rate=env_cfg.minicpm_output_sample_rate,
        output_sample_rate=env_cfg.output_sample_rate,
        output_audio_chunk_ms=env_cfg.output_audio_chunk_ms,
        output_audio_pace=env_cfg.output_audio_pace,
        output_prebuffer_ms=env_cfg.output_prebuffer_ms,
        response_finish_delay_ms=env_cfg.response_finish_delay_ms,
        input_pacing=env_cfg.input_pacing,
        input_frame_ms=env_cfg.input_frame_ms,
        input_max_buffer_ms=env_cfg.input_max_buffer_ms,
        input_silence_tail_ms=env_cfg.input_silence_tail_ms,
        input_session_idle_ms=env_cfg.input_session_idle_ms,
        max_response_audio_ms=env_cfg.max_response_audio_ms,
        log_audio_deltas=env_cfg.log_audio_deltas,
        log_events=env_cfg.log_events,
        log_input_every=env_cfg.log_input_every,
        max_ws_message_mb=env_cfg.max_ws_message_mb,
    )

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s.%(msecs)03d %(levelname)s:%(name)s:%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.info("Adapter listening on %s:%s", cfg.host, cfg.port)
    logger.info("MiniCPM upstream: %s", cfg.minicpm_ws_url)

    uvicorn_kwargs = {
        "host": cfg.host,
        "port": cfg.port,
        "log_level": args.log_level,
        "ws_ping_interval": None,
        "ws_max_size": cfg.max_ws_message_mb * 1024 * 1024,
    }

    if args.reload:
        src_dir = Path(__file__).resolve().parent
        logger.info("Hot reload enabled; watching %s", src_dir)
        uvicorn.run(
            "openclaw_minicpm_adapter.server:create_app",
            factory=True,
            reload=True,
            reload_dirs=[str(src_dir)],
            reload_includes=["*.py"],
            **uvicorn_kwargs,
        )
        return

    uvicorn.run(create_app(cfg), **uvicorn_kwargs)


if __name__ == "__main__":
    main()

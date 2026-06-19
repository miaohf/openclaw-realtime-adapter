from __future__ import annotations

import asyncio
import json
import logging
import ssl
from typing import Any
from urllib.parse import urlparse

import websockets

from openclaw_minicpm_adapter.config import AdapterConfig

logger = logging.getLogger(__name__)


class MiniCpmRealtimeClient:
    def __init__(self, config: AdapterConfig):
        self.config = config
        self._ws: Any | None = None
        self._send_lock = asyncio.Lock()
        self.session_id: str | None = None

    @property
    def connected(self) -> bool:
        return self._ws is not None

    def mark_disconnected(self) -> None:
        self._ws = None
        self.session_id = None

    async def connect(self, *, system_prompt: str, init_payload: dict[str, Any] | None = None) -> None:
        if self._ws is not None:
            return

        url = self.config.minicpm_ws_url
        logger.info("Connecting MiniCPM realtime: %s", url)
        self._ws = await websockets.connect(
            url,
            ssl=self._ssl_context(url),
            open_timeout=30,
            max_size=self.config.max_ws_message_mb * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        )

        try:
            await self._handshake(system_prompt=system_prompt, init_payload=init_payload or {})
        except Exception:
            await self.close("handshake_failed")
            raise

    async def _handshake(self, *, system_prompt: str, init_payload: dict[str, Any]) -> None:
        assert self._ws is not None
        init_sent = False
        while True:
            raw = await asyncio.wait_for(self._ws.recv(), timeout=120)
            msg = json.loads(raw)
            msg_type = msg.get("type")

            if msg_type in {"session.queue_done", "queue_done"} and not init_sent:
                payload = {
                    "system_prompt": system_prompt,
                    **init_payload,
                }
                await self.send({"type": "session.init", "payload": payload})
                init_sent = True
                continue

            if msg_type == "session.created":
                self.session_id = msg.get("session_id")
                logger.info("MiniCPM session created: %s", self.session_id)
                return

            if msg_type == "error":
                raise RuntimeError(f"MiniCPM handshake error: {msg.get('error')}")

            if not init_sent:
                payload = {
                    "system_prompt": system_prompt,
                    **init_payload,
                }
                await self.send({"type": "session.init", "payload": payload})
                init_sent = True

    async def send_audio(self, audio_float32_b64: str, *, force_listen: bool = False) -> None:
        if not audio_float32_b64:
            return
        await self.send({
            "type": "input.append",
            "input": {
                "audio": audio_float32_b64,
                "force_listen": force_listen,
            },
        })

    async def send(self, payload: dict[str, Any]) -> None:
        if self._ws is None:
            raise RuntimeError("MiniCPM websocket is not connected")
        async with self._send_lock:
            await self._ws.send(json.dumps(payload, ensure_ascii=False))

    async def recv(self) -> dict[str, Any]:
        if self._ws is None:
            raise RuntimeError("MiniCPM websocket is not connected")
        raw = await self._ws.recv()
        return json.loads(raw)

    async def close(self, reason: str = "client_closed") -> None:
        ws = self._ws
        self._ws = None
        if ws is None:
            return
        try:
            await ws.send(json.dumps({"type": "session.close", "reason": reason}))
        except Exception:
            pass
        try:
            await ws.close(code=1000, reason=reason)
        except Exception:
            pass

    def _ssl_context(self, url: str) -> ssl.SSLContext | None:
        if not url.startswith("wss://"):
            return None
        if self.config.minicpm_tls_verify:
            return ssl.create_default_context()

        host = urlparse(url).hostname or ""
        logger.info("MiniCPM TLS verification disabled for %s", host)
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context

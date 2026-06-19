from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState
from websockets.exceptions import ConnectionClosed

from openclaw_minicpm_adapter.audio import (
    StreamingResampler,
    array_to_float32_b64,
    minicpm_float32_b64_to_pcm16,
    pcm16_b64_to_float32,
)
from openclaw_minicpm_adapter.config import AdapterConfig
from openclaw_minicpm_adapter.ids import gen_id
from openclaw_minicpm_adapter.minicpm import MiniCpmRealtimeClient
from openclaw_minicpm_adapter.models import resolve_client_model

logger = logging.getLogger(__name__)

_IGNORED_CLIENT_EVENTS = {
    "conversation.item.delete",
    "conversation.item.retrieve",
    "input_audio_buffer.speech_started",
    "input_audio_buffer.speech_stopped",
}


@dataclass
class ResponseState:
    response_id: str
    item_id: str
    output_index: int = 0
    content_index: int = 0
    transcript_parts: list[str] = field(default_factory=list)
    audio_sent: bool = False
    status: str = "in_progress"


class OpenClawMiniCpmSession:
    def __init__(
        self,
        config: AdapterConfig,
        websocket: WebSocket,
        *,
        session_model: str | None = None,
        client_model: str | None = None,
    ):
        self.config = config
        self.websocket = websocket
        self.session_model = session_model or config.model_name
        self.client_model = client_model
        self.session_id = gen_id("sess")
        self.session_config = self._default_session_config()
        self.minicpm = MiniCpmRealtimeClient(config)
        self._send_lock = asyncio.Lock()
        self._upstream_lock = asyncio.Lock()
        self._upstream_reader_task: asyncio.Task | None = None
        self._active_response: ResponseState | None = None
        self._suppress_output = False
        self._closed = asyncio.Event()
        self._last_client_input_rate = config.input_sample_rate
        self._input_resampler = StreamingResampler(
            source_rate=config.input_sample_rate,
            target_rate=config.minicpm_input_sample_rate,
        )
        # Input pacing: realtime-clock MiniCPM-o by streaming a continuous 16 kHz
        # float32 feed while the user is speaking, followed by a short silence tail.
        # _input_queue holds raw float32 little-endian bytes pending delivery.
        self._input_queue = bytearray()
        self._input_data_event = asyncio.Event()
        self._input_feeder_task: asyncio.Task | None = None
        self._last_real_input_at = 0.0
        self._input_paused_logged = False
        # Output jitter buffer (PCM16 bytes at output_sample_rate).
        self._output_buffer = bytearray()
        self._output_data_event = asyncio.Event()
        self._output_idle = asyncio.Event()
        self._output_idle.set()
        self._audio_sender_task: asyncio.Task | None = None
        self._finish_response_task: asyncio.Task | None = None
        self._output_burst_started = False
        self._last_upstream_audio_at = 0.0
        # Per-turn diagnostics (helps decide jitter-buffer vs upstream bottleneck).
        self._turn_first_audio_at = 0.0
        self._turn_audio_ms = 0.0
        self._turn_deltas = 0
        self._turn_max_gap_ms = 0.0
        self._spoke_since_listen = False
        # Input diagnostics.
        self._in_appends = 0
        self._in_samples_client = 0
        self._in_samples_minicpm = 0
        self._in_force_listen = 0

    def _reset_turn_stats(self) -> None:
        self._turn_first_audio_at = 0.0
        self._turn_audio_ms = 0.0
        self._turn_deltas = 0
        self._turn_max_gap_ms = 0.0
        self._last_upstream_audio_at = 0.0

    async def _emit_audio_delta(self, pcm_b64: str) -> None:
        state = self._active_response
        if state is None:
            return
        await self.send_event({
            "type": "response.output_audio.delta",
            "event_id": gen_id("evt"),
            "response_id": state.response_id,
            "item_id": state.item_id,
            "output_index": state.output_index,
            "content_index": state.content_index,
            "delta": pcm_b64,
        })

    def _start_audio_sender(self) -> None:
        if self._audio_sender_task is None or self._audio_sender_task.done():
            self._audio_sender_task = asyncio.create_task(self._audio_sender_loop())

    def _append_output_pcm(self, pcm: bytes) -> None:
        if not pcm:
            return
        self._start_audio_sender()
        self._output_buffer.extend(pcm)
        self._output_idle.clear()
        self._output_data_event.set()

    def _clear_output_buffer(self) -> None:
        self._output_buffer.clear()
        self._output_burst_started = False
        self._output_idle.set()

    async def _wait_for_output_drain(self) -> None:
        # Wait until the jitter buffer is fully flushed to the client.
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._output_idle.wait(), timeout=30.0)

    async def _audio_sender_loop(self) -> None:
        rate = self.config.output_sample_rate
        chunk_ms = max(10, self.config.output_audio_chunk_ms)
        chunk_bytes = max(2, int(rate * chunk_ms / 1000) * 2)
        prebuffer_bytes = max(
            chunk_bytes, int(rate * self.config.output_prebuffer_ms / 1000) * 2
        )
        paced = self.config.output_audio_pace
        loop = asyncio.get_running_loop()

        try:
            while not self._closed.is_set():
                if not self._output_buffer:
                    self._output_idle.set()
                    self._output_burst_started = False
                    self._output_data_event.clear()
                    await self._output_data_event.wait()
                    continue

                # Optional prebuffer: wait once at the start of a burst, with a
                # short timeout so we never block playback for multiple seconds.
                if paced and not self._output_burst_started:
                    deadline = loop.time() + self.config.output_prebuffer_ms / 1000.0
                    while (
                        len(self._output_buffer) < prebuffer_bytes
                        and loop.time() < deadline
                        and not self._closed.is_set()
                    ):
                        remaining = deadline - loop.time()
                        if remaining <= 0:
                            break
                        self._output_data_event.clear()
                        with contextlib.suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(
                                self._output_data_event.wait(),
                                timeout=min(0.05, remaining),
                            )
                    self._output_burst_started = True

                next_t = loop.time()
                while self._output_buffer and not self._closed.is_set():
                    take = min(chunk_bytes, len(self._output_buffer))
                    chunk = bytes(self._output_buffer[:take])
                    del self._output_buffer[:take]
                    await self._emit_audio_delta(base64.b64encode(chunk).decode("ascii"))
                    if paced:
                        next_t += (take / 2) / rate
                        delay = next_t - loop.time()
                        if delay > 0:
                            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            raise
        finally:
            self._output_idle.set()

    def _cancel_finish_response(self) -> None:
        if self._finish_response_task is not None and not self._finish_response_task.done():
            self._finish_response_task.cancel()
        self._finish_response_task = None

    def _schedule_finish_response(self) -> None:
        self._cancel_finish_response()
        delay_s = max(0.05, self.config.response_finish_delay_ms / 1000.0)
        self._finish_response_task = asyncio.create_task(self._finish_response_after(delay_s))

    async def _finish_response_after(self, delay_s: float) -> None:
        try:
            await asyncio.sleep(delay_s)
            if self._active_response is None:
                return
            loop = asyncio.get_running_loop()
            if self._last_upstream_audio_at:
                since_audio = loop.time() - self._last_upstream_audio_at
                if since_audio < delay_s * 0.85:
                    return
            await self._wait_for_output_drain()
            await self._finish_active_response()
        except asyncio.CancelledError:
            raise

    def _default_session_config(self) -> dict[str, Any]:
        return {
            "id": self.session_id,
            "object": "realtime.session",
            "type": "realtime",
            "model": self.session_model,
            "instructions": self.config.system_prompt,
            "modalities": ["audio", "text"],
            "output_modalities": ["audio"],
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "turn_detection": {
                "type": "server_vad",
                "threshold": 0.58,
                "prefix_padding_ms": 4000,
                "silence_duration_ms": 2600,
                "create_response": True,
            },
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": self.config.input_sample_rate},
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.58,
                        "prefix_padding_ms": 4000,
                        "silence_duration_ms": 2600,
                        "create_response": True,
                    },
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": self.config.output_sample_rate},
                },
            },
        }

    def _ws_connected(self) -> bool:
        return self.websocket.client_state == WebSocketState.CONNECTED

    async def run(self) -> None:
        await self.send_event({
            "type": "session.created",
            "event_id": gen_id("evt"),
            "session": self.session_config,
        })

        try:
            while self._ws_connected():
                raw = await self.websocket.receive_text()
                event = json.loads(raw)
                await self.handle_client_event(event)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.warning("Client session error: %s", exc, exc_info=True)
            with contextlib.suppress(Exception):
                await self.send_error(str(exc), code="server_error")
        finally:
            await self.close("client_disconnected")

    async def send_event(self, event: dict[str, Any]) -> bool:
        if not self._ws_connected():
            return False
        try:
            async with self._send_lock:
                if not self._ws_connected():
                    return False
                await self.websocket.send_text(json.dumps(event, ensure_ascii=False))
            return True
        except Exception:
            return False

    async def send_error(self, message: str, *, code: str = "invalid_request", event_id: str | None = None) -> None:
        payload: dict[str, Any] = {
            "type": "error",
            "event_id": gen_id("evt"),
            "error": {
                "type": code,
                "code": code,
                "message": message,
            },
        }
        if event_id:
            payload["error"]["event_id"] = event_id
        await self.send_event(payload)

    async def handle_client_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("type", "")
        event_id = event.get("event_id")

        # input_audio_buffer.append is high-frequency; logged via the input summary instead.
        if self.config.log_events and event_type != "input_audio_buffer.append":
            logger.info("client event: %s", event_type)

        if event_type == "session.update":
            await self._handle_session_update(event)
        elif event_type == "input_audio_buffer.append":
            await self._handle_input_audio_buffer_append(event)
        elif event_type == "input_audio_buffer.clear":
            await self.send_event({"type": "input_audio_buffer.cleared", "event_id": gen_id("evt")})
        elif event_type == "input_audio_buffer.commit":
            await self._handle_input_audio_buffer_commit(event)
        elif event_type == "response.create":
            await self._handle_response_create(event)
        elif event_type == "response.cancel":
            await self._handle_response_cancel(event)
        elif event_type == "conversation.item.truncate":
            await self._handle_response_cancel(event)
        elif event_type == "conversation.item.create":
            await self._handle_conversation_item_create(event)
        elif event_type in _IGNORED_CLIENT_EVENTS:
            return
        else:
            logger.debug("Unsupported client event: %s", event_type)
            await self.send_error(f"Unsupported event type: {event_type}", event_id=event_id)

    async def _handle_session_update(self, event: dict[str, Any]) -> None:
        update = event.get("session") or {}
        if not isinstance(update, dict):
            await self.send_error("session.update requires a session object", event_id=event.get("event_id"))
            return

        self._merge_session(update)
        self._sync_input_rate()
        await self.send_event({
            "type": "session.updated",
            "event_id": gen_id("evt"),
            "session": self.session_config,
        })

        # Do not eagerly allocate/clock MiniCPM here. The official audio session is
        # short-context; connect only once real input audio arrives.

    def _merge_session(self, update: dict[str, Any]) -> None:
        if "model" in update:
            requested = update.get("model")
            if isinstance(requested, str):
                resolved = resolve_client_model(requested, self.config.model_name)
                if resolved != requested:
                    logger.info(
                        "session.update model %r -> %r (backend=%s)",
                        requested,
                        resolved,
                        self.config.backend_variant,
                    )
                update = {**update, "model": resolved}
                self.session_model = resolved

        for key, value in update.items():
            if key == "audio" and isinstance(value, dict):
                audio = self.session_config.setdefault("audio", {})
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, dict) and isinstance(audio.get(sub_key), dict):
                        audio[sub_key].update(sub_value)
                    else:
                        audio[sub_key] = sub_value
            elif key == "turn_detection" and isinstance(value, dict):
                self.session_config["turn_detection"] = {
                    **self.session_config.get("turn_detection", {}),
                    **value,
                }
                audio_input = self.session_config.setdefault("audio", {}).setdefault("input", {})
                audio_input["turn_detection"] = {
                    **audio_input.get("turn_detection", {}),
                    **value,
                }
            else:
                self.session_config[key] = value

    def _sync_input_rate(self) -> None:
        audio_input = self.session_config.get("audio", {}).get("input", {})
        fmt = audio_input.get("format") if isinstance(audio_input, dict) else None
        if isinstance(fmt, dict) and fmt.get("rate"):
            with contextlib.suppress(TypeError, ValueError):
                new_rate = int(fmt["rate"])
                if new_rate != self._last_client_input_rate:
                    self._last_client_input_rate = new_rate
                    self._input_resampler = StreamingResampler(
                        source_rate=new_rate,
                        target_rate=self.config.minicpm_input_sample_rate,
                    )

    async def _ensure_upstream(self) -> None:
        async with self._upstream_lock:
            if self.minicpm.connected:
                return
            instructions = str(self.session_config.get("instructions") or self.config.system_prompt)
            logger.info(
                "Connecting upstream MiniCPM (model=%s, client_input_rate=%d -> %d)",
                self.session_model,
                self._last_client_input_rate,
                self.config.minicpm_input_sample_rate,
            )
            await self.minicpm.connect(system_prompt=instructions, init_payload={})
            logger.info("Upstream MiniCPM session ready: %s", self.minicpm.session_id)
            self._upstream_reader_task = asyncio.create_task(self._read_upstream_loop())
            self._start_input_feeder()

    async def _handle_input_audio_buffer_append(self, event: dict[str, Any]) -> None:
        audio = event.get("audio")
        if not isinstance(audio, str) or not audio:
            return

        await self._ensure_upstream()
        try:
            in_audio = pcm16_b64_to_float32(audio)
            out_audio = self._input_resampler.process(in_audio)
        except Exception as exc:
            await self.send_error(f"Invalid input audio: {exc}", event_id=event.get("event_id"))
            return

        self._in_appends += 1
        self._in_samples_client += int(in_audio.size)
        self._in_samples_minicpm += int(out_audio.size)

        every = max(1, self.config.log_input_every)
        if self._in_appends % every == 0:
            client_ms = self._in_samples_client / self._last_client_input_rate * 1000.0
            mini_ms = self._in_samples_minicpm / self.config.minicpm_input_sample_rate * 1000.0
            logger.info(
                "input: appends=%d client=%.0fms(%dHz) -> minicpm=%.0fms(%dHz) queued=%dms suppress=%s",
                self._in_appends,
                client_ms,
                self._last_client_input_rate,
                mini_ms,
                self.config.minicpm_input_sample_rate,
                self._queued_input_ms(),
                self._suppress_output,
            )

        if self.config.input_pacing:
            self._enqueue_input(out_audio)
        else:
            await self.minicpm.send_audio(array_to_float32_b64(out_audio), force_listen=self._suppress_output)

    def _queued_input_ms(self) -> float:
        samples = len(self._input_queue) / 4
        return samples / self.config.minicpm_input_sample_rate * 1000.0

    def _enqueue_input(self, audio: np.ndarray) -> None:
        if audio.size == 0:
            return
        self._input_queue.extend(audio.astype("<f4", copy=False).tobytes())
        self._last_real_input_at = asyncio.get_running_loop().time()
        self._input_data_event.set()
        # Bound latency: if the client floods input faster than realtime, drop the
        # oldest samples so the model never falls behind on its realtime clock.
        max_bytes = int(self.config.minicpm_input_sample_rate * self.config.input_max_buffer_ms / 1000) * 4
        if max_bytes and len(self._input_queue) > max_bytes:
            del self._input_queue[: len(self._input_queue) - max_bytes]

    def _start_input_feeder(self) -> None:
        if not self.config.input_pacing:
            return
        if self._input_feeder_task is None or self._input_feeder_task.done():
            self._input_feeder_task = asyncio.create_task(self._input_feeder_loop())

    def _should_keep_input_clock(self, now: float, tail_s: float) -> bool:
        session_idle_s = max(0.0, self.config.input_session_idle_ms / 1000.0)
        in_session = (
            self._last_real_input_at > 0
            and session_idle_s > 0
            and (now - self._last_real_input_at) <= session_idle_s
        )
        in_tail = self._last_real_input_at > 0 and (now - self._last_real_input_at) <= tail_s
        finish_pending = self._finish_response_task is not None and not self._finish_response_task.done()
        return (
            in_tail
            or in_session
            or self._active_response is not None
            or bool(self._output_buffer)
            or finish_pending
        )

    def _mark_upstream_disconnected(self) -> None:
        self.minicpm.mark_disconnected()
        self._input_queue.clear()
        self._input_data_event.set()

    async def _input_feeder_loop(self) -> None:
        """Stream paced 16 kHz input to MiniCPM while useful.

        MiniCPM-o full-duplex is input-clocked, so we feed a realtime stream while
        real input is pending and for a short silence tail after speech. The tail
        helps generation continue smoothly, but pausing afterward avoids burning
        MiniCPM's limited audio context with endless silence.
        """
        rate = self.config.minicpm_input_sample_rate
        frame_ms = max(10, self.config.input_frame_ms)
        frame_bytes = max(4, int(rate * frame_ms / 1000) * 4)
        silence = b"\x00" * frame_bytes
        loop = asyncio.get_running_loop()
        next_t = loop.time()
        tail_s = max(0.0, self.config.input_silence_tail_ms / 1000.0)
        try:
            while not self._closed.is_set() and self.minicpm.connected:
                if len(self._input_queue) >= frame_bytes:
                    frame = bytes(self._input_queue[:frame_bytes])
                    del self._input_queue[:frame_bytes]
                else:
                    now = loop.time()
                    if not self._should_keep_input_clock(now, tail_s):
                        if self.config.log_events and not self._input_paused_logged:
                            logger.info("input feeder paused (queued=%dms)", self._queued_input_ms())
                            self._input_paused_logged = True
                        self._input_data_event.clear()
                        next_t = loop.time()
                        with contextlib.suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(self._input_data_event.wait(), timeout=0.5)
                        continue
                    self._input_paused_logged = False
                    frame = silence
                try:
                    await self.minicpm.send_audio(
                        base64.b64encode(frame).decode("ascii"),
                        force_listen=self._suppress_output,
                    )
                except (ConnectionClosed, RuntimeError):
                    break
                next_t += frame_ms / 1000.0
                delay = next_t - loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                else:
                    # Fell behind (e.g. slow send); resync the clock.
                    next_t = loop.time()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("input feeder stopped: %s", exc)

    async def _handle_input_audio_buffer_commit(self, event: dict[str, Any]) -> None:
        item_id = gen_id("item")
        await self.send_event({
            "type": "input_audio_buffer.committed",
            "event_id": gen_id("evt"),
            "previous_item_id": None,
            "item_id": item_id,
        })
        await self.send_event({
            "type": "conversation.item.created",
            "event_id": gen_id("evt"),
            "previous_item_id": None,
            "item": {
                "id": item_id,
                "type": "message",
                "role": "user",
                "status": "completed",
                "content": [{"type": "input_audio", "transcript": None}],
            },
        })

    async def _handle_response_create(self, event: dict[str, Any]) -> None:
        # MiniCPM-o audio duplex generates responses from live audio directly.
        # Acknowledging keeps OpenAI clients that send response.create satisfied.
        return

    async def _handle_conversation_item_create(self, event: dict[str, Any]) -> None:
        item = event.get("item") or {}
        if isinstance(item, dict):
            item = {**item, "id": item.get("id") or gen_id("item"), "status": item.get("status", "completed")}
            await self.send_event({
                "type": "conversation.item.created",
                "event_id": gen_id("evt"),
                "previous_item_id": event.get("previous_item_id"),
                "item": item,
            })

    async def _handle_response_cancel(self, event: dict[str, Any]) -> None:
        logger.info(
            "client %s -> suppress output until next listen (had_active=%s)",
            event.get("type", "response.cancel"),
            self._active_response is not None,
        )
        self._suppress_output = True
        self._cancel_finish_response()
        # Drop any buffered/stale audio immediately on barge-in.
        self._clear_output_buffer()
        if self._active_response is not None:
            self._active_response.status = "cancelled"
            await self._finish_active_response()

    async def _read_upstream_loop(self) -> None:
        try:
            while not self._closed.is_set():
                msg = await self.minicpm.recv()
                await self._handle_minicpm_event(msg)
                if not self.minicpm.connected:
                    break
        except ConnectionClosed:
            logger.info("MiniCPM websocket closed")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("MiniCPM reader failed: %s", exc, exc_info=True)
            await self.send_error(f"MiniCPM upstream failed: {exc}", code="upstream_error")
        finally:
            if not self._closed.is_set():
                self._mark_upstream_disconnected()

    async def _handle_minicpm_event(self, msg: dict[str, Any]) -> None:
        msg_type = msg.get("type")
        if msg_type == "response.output.delta":
            kind = msg.get("kind")
            if kind == "listen":
                if self.config.log_events and self._spoke_since_listen:
                    logger.info(
                        "upstream listen: buffered=%dms",
                        int(len(self._output_buffer) / 2 / self.config.output_sample_rate * 1000),
                    )
                    self._spoke_since_listen = False
                self._suppress_output = False
                # Do NOT finish on listen — MiniCPM emits it between audio chunks.
            elif kind == "text":
                if self._suppress_output:
                    return
                text = msg.get("text") or ""
                if text:
                    await self._send_text_delta(text)
            elif kind == "audio":
                if self._suppress_output:
                    return
                audio = msg.get("audio")
                if audio:
                    await self._send_audio_delta(audio)
        elif msg_type == "session.closed":
            logger.info("upstream session.closed: reason=%s", msg.get("reason", "upstream_closed"))
            if self._active_response is not None:
                await self._finish_active_response()
            self._mark_upstream_disconnected()
        elif msg_type == "error":
            logger.warning("upstream error: %s", msg.get("error") or msg)
            await self.send_error(str(msg.get("error") or msg), code="upstream_error")

    async def _ensure_active_response(self) -> ResponseState:
        if self._active_response is not None:
            return self._active_response

        state = ResponseState(response_id=gen_id("resp"), item_id=gen_id("item"))
        self._active_response = state
        response_obj = {
            "id": state.response_id,
            "object": "realtime.response",
            "status": "in_progress",
            "output": [],
            "usage": None,
            "conversation_id": self.session_id,
        }
        assistant_item = {
            "id": state.item_id,
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [],
        }
        await self.send_event({
            "type": "response.created",
            "event_id": gen_id("evt"),
            "response": response_obj,
        })
        await self.send_event({
            "type": "response.output_item.added",
            "event_id": gen_id("evt"),
            "response_id": state.response_id,
            "output_index": state.output_index,
            "item": assistant_item,
        })
        await self.send_event({
            "type": "response.content_part.added",
            "event_id": gen_id("evt"),
            "response_id": state.response_id,
            "item_id": state.item_id,
            "output_index": state.output_index,
            "content_index": state.content_index,
            "part": {"type": "audio", "audio": "", "transcript": ""},
        })
        return state

    async def _send_text_delta(self, text: str) -> None:
        state = await self._ensure_active_response()
        state.transcript_parts.append(text)
        await self.send_event({
            "type": "response.output_audio_transcript.delta",
            "event_id": gen_id("evt"),
            "response_id": state.response_id,
            "item_id": state.item_id,
            "output_index": state.output_index,
            "content_index": state.content_index,
            "delta": text,
        })

    async def _send_audio_delta(self, minicpm_audio_b64: str) -> None:
        self._cancel_finish_response()
        state = await self._ensure_active_response()
        try:
            pcm = minicpm_float32_b64_to_pcm16(
                minicpm_audio_b64,
                source_rate=self.config.minicpm_output_sample_rate,
                target_rate=self.config.output_sample_rate,
            )
        except Exception as exc:
            await self.send_error(f"Invalid upstream audio: {exc}", code="upstream_audio_error")
            return
        if not pcm:
            return

        now = asyncio.get_running_loop().time()
        audio_ms = len(pcm) / 2 / self.config.output_sample_rate * 1000.0
        max_ms = self.config.max_response_audio_ms
        if max_ms > 0 and self._turn_audio_ms >= max_ms:
            if not self._suppress_output:
                logger.info("response audio limit hit at %.0fms; finishing turn", self._turn_audio_ms)
                self._suppress_output = True
                self._schedule_finish_response()
            return
        if max_ms > 0 and self._turn_audio_ms + audio_ms > max_ms:
            keep_ms = max_ms - self._turn_audio_ms
            keep_bytes = max(0, int(self.config.output_sample_rate * keep_ms / 1000.0) * 2)
            keep_bytes -= keep_bytes % 2
            pcm = pcm[:keep_bytes]
            audio_ms = len(pcm) / 2 / self.config.output_sample_rate * 1000.0
            logger.info("response audio limit hit; trimming final delta to %.0fms", audio_ms)
            self._suppress_output = True
            if not pcm:
                self._schedule_finish_response()
                return

        state.audio_sent = True
        self._spoke_since_listen = True

        if self._turn_first_audio_at == 0.0:
            self._turn_first_audio_at = now
        if self._last_upstream_audio_at:
            gap_ms = (now - self._last_upstream_audio_at) * 1000.0
            self._turn_max_gap_ms = max(self._turn_max_gap_ms, gap_ms)
            if self.config.log_audio_deltas:
                logger.info(
                    "audio delta: gap=%.0fms audio=%.0fms bytes=%d",
                    gap_ms,
                    audio_ms,
                    len(pcm),
                )
        self._last_upstream_audio_at = now
        self._turn_audio_ms += audio_ms
        self._turn_deltas += 1

        self._append_output_pcm(pcm)
        self._schedule_finish_response()
        if max_ms > 0 and self._turn_audio_ms >= max_ms:
            return

    async def _finish_active_response(self) -> None:
        state = self._active_response
        if state is None:
            return
        self._active_response = None

        if state.audio_sent and self._turn_first_audio_at:
            wall_ms = (asyncio.get_running_loop().time() - self._turn_first_audio_at) * 1000.0
            ratio = (self._turn_audio_ms / wall_ms) if wall_ms > 0 else 0.0
            logger.info(
                "turn audio: produced=%.0fms wall=%.0fms ratio=%.2f deltas=%d max_gap=%.0fms",
                self._turn_audio_ms,
                wall_ms,
                ratio,
                self._turn_deltas,
                self._turn_max_gap_ms,
            )
        self._reset_turn_stats()

        transcript = "".join(state.transcript_parts)
        if transcript:
            await self.send_event({
                "type": "response.output_audio_transcript.done",
                "event_id": gen_id("evt"),
                "response_id": state.response_id,
                "item_id": state.item_id,
                "output_index": state.output_index,
                "content_index": state.content_index,
                "transcript": transcript,
            })
        if state.audio_sent:
            await self.send_event({
                "type": "response.output_audio.done",
                "event_id": gen_id("evt"),
                "response_id": state.response_id,
                "item_id": state.item_id,
                "output_index": state.output_index,
                "content_index": state.content_index,
            })

        part = {"type": "audio", "audio": "", "transcript": transcript}
        await self.send_event({
            "type": "response.content_part.done",
            "event_id": gen_id("evt"),
            "response_id": state.response_id,
            "item_id": state.item_id,
            "output_index": state.output_index,
            "content_index": state.content_index,
            "part": part,
        })

        assistant_item = {
            "id": state.item_id,
            "type": "message",
            "role": "assistant",
            "status": "completed" if state.status == "in_progress" else state.status,
            "content": [part],
        }
        await self.send_event({
            "type": "response.output_item.done",
            "event_id": gen_id("evt"),
            "response_id": state.response_id,
            "output_index": state.output_index,
            "item": assistant_item,
        })

        response_obj = {
            "id": state.response_id,
            "object": "realtime.response",
            "status": "completed" if state.status == "in_progress" else state.status,
            "output": [assistant_item],
            "usage": None,
            "conversation_id": self.session_id,
        }
        await self.send_event({
            "type": "response.done",
            "event_id": gen_id("evt"),
            "response": response_obj,
        })

    async def close(self, reason: str) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._cancel_finish_response()
        if self._active_response is not None:
            await self._wait_for_output_drain()
            await self._finish_active_response()
        if self._input_feeder_task is not None:
            self._input_feeder_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._input_feeder_task
        if self._audio_sender_task is not None:
            self._output_data_event.set()
            self._audio_sender_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._audio_sender_task
        if self._upstream_reader_task is not None:
            self._upstream_reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._upstream_reader_task
        await self.minicpm.close(reason)
